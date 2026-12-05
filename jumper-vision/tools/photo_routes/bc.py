"""Photo route adapter for BC policy inference and trace diagnostics."""

from __future__ import annotations

import math
from importlib.util import find_spec

import cv2
import numpy as np

from bc.checkpoint import validate_bc_mask_input
from .contracts import round_value as _round_value
from vision.mask_pairing import assign_endpoints, exit_directions

ROUTE = "bc"
USES_POSE_ENDPOINTS = True
USES_SEG_UPRIGHT = True
SEGMENTATION_MODEL_KEY = "identity_seg_model"
IDENTITY_ASSIGNMENTS = ("greedy", "global", "exit-ray-global")

# BC policies were trained at a median synthetic hole pitch of about 15.8 px.
BC_TARGET_PITCH = 15.8
TRACE_DETAIL_LIMIT = 240
STOP_LABELS = {
    "arrival": "几何到达端点",
    "terminate_at_exit": "在端点附近判定终止",
    "terminate": "提前终止，未到达端点",
    "out_of_frame": "追出画面",
    "step_limit": "达到步数上限",
}

# 开发预设固定一组用于诊断的推理参数；页面只发送预设名，由后端展开。
_ADDITIVE_12 = {
    "threshold": -1000.0,
    "single_threshold": -0.4,
    "path_head": True,
    "path_steps": 3,
    "jump": True,
    "terminate": False,
    "probe_terminate": True,
    "mask_share": True,
    "mask_share_path_px": 12.0,
    "mask_share_additive": True,
    "arrival_angle": 0.0,
    "identity_assignment": "greedy",
    "terminate_guard": True,
    "jump_guard": True,
    "probe_rescue": True,
    "hypotheses": 2,
    "arrival": 8.0,
    "max_steps": 400,
    "pair_mode": "evidence",
    "imgsz": 1280,
    "conf": 0.25,
    "seg_conf": 0.25,
    "seg_iou": 0.7,
    "radius": 25.0,
}
BC_PRESETS = {"path-mask-recovery": _ADDITIVE_12}
if find_spec(f"{__package__}.bc_development") is not None:
    from .bc_development import LEGACY_PRESET_NAMES

    BC_PRESETS.update(dict.fromkeys(LEGACY_PRESET_NAMES, _ADDITIVE_12))


def resolve_request(request: dict) -> dict:
    """Expand a controller preset before the shared photo pipeline runs."""
    name = request.get("bc_preset")
    if not name:
        return request
    preset = BC_PRESETS.get(str(name))
    if preset is None:
        raise ValueError(f"未知 BC 开发预设：{name}")
    return {**request, **preset, "bc_preset": str(name)}


def options(request: dict, crop_size: int) -> dict:
    """Return effective controller settings, including defaults and clamps."""
    probe_count = int(min(max(int(request.get("probe_count", 16)), 1), 64))
    probe_step = float(min(max(float(request.get("probe_step", 4.0)), 0.5), 32.0))
    default_steps = max(6, int(round(48.0 / probe_step)))
    jump_refinement = str(request.get("jump_refinement", "off"))
    path_head = bool(request.get("path_head", False))
    hybrid_steps = int(min(max(int(request.get("hybrid_steps", 0)), 0), 4))
    if hybrid_steps:
        path_head = True
    threshold = request.get("threshold")
    if threshold is None:
        threshold = -1000.0 if path_head else -0.8
    return {
        "crop_size": int(min(max(request.get("bc_size", crop_size), 64), 512)),
        "arrival": float(min(max(request.get("arrival", 8.0), 1.0), 64.0)),
        "arrival_angle": float(min(max(request.get("arrival_angle", 60.0), 0.0), 180.0)),
        "max_steps": int(min(max(request.get("max_steps", 400), 8), 2000)),
        "threshold": float(min(max(float(threshold), -1001.0), 0.0)),
        "hypotheses": int(min(max(request.get("hypotheses", 2), 1), probe_count)),
        "probe_rescue": bool(request.get("probe_rescue", True)),
        "single_threshold": float(min(max(request.get("single_threshold", -0.6), -20.0), 0.0)),
        "heading_smooth": float(min(max(request.get("heading_smooth", 0.3), 0.0), 1.0)),
        "terminate_guard": bool(request.get("terminate_guard", False)),
        "probe_count": probe_count,
        "probe_step": probe_step,
        "probe_steps": int(min(max(request.get("probe_steps", default_steps), 1), 64)),
        "start_color": bool(request.get("start_color", True)),
        "color_weight": float(min(max(request.get("color_weight", 2.0), 0.0), 10.0)),
        "branch_lookahead": bool(request.get("branch_lookahead", False)),
        "jump_refinement": (jump_refinement if jump_refinement in ("off", "landing", "reverse")
                            else "off"),
        "jump_guard": bool(request.get("jump_guard", False)),
        "jump": request.get("jump"),
        "terminate": request.get("terminate"),
        "path_head": path_head,
        "path_steps": int(min(max(int(request.get("path_steps", 1)), 1), 4)),
        "arrival_check_all_waypoints": bool(request.get("arrival_check_all_waypoints", False)),
        "hybrid_steps": hybrid_steps,
        **({"hybrid_heading_once": bool(request.get(
            "hybrid_heading_once", not request.get("hybrid_heading_per_step", False)))}
           if hybrid_steps else {}),
        "hybrid_arrival_final_only": bool(request.get("hybrid_arrival_final_only", False)),
        "arrival_gate_single": bool(request.get("arrival_gate_single", False)),
        **({"mask_share": True} if request.get("mask_share") else {}),
        **({"mask_share_path_px": float(request["mask_share_path_px"])}
           if request.get("mask_share_path_px") else {}),
        **({"bc_preset": str(request["bc_preset"])} if request.get("bc_preset") else {}),
        **({"mask_share_additive": True} if request.get("mask_share_additive") else {}),
        **({"mask_top_k": int(request["mask_top_k"])} if request.get("mask_top_k") else {}),
        **({"trace_batch_jobs": int(request["trace_batch_jobs"])}
           if "trace_batch_jobs" in request else {}),
        **({"probe_terminate": bool(request["probe_terminate"])}
           if request.get("probe_terminate") is not None else {}),
        "pair_path_check": bool(request.get("pair_path_check", False)),
    }


def validate_request(request: dict, policy_mask_input=None) -> None:
    """Reject known checkpoint mask contracts the photo route cannot provide."""
    if not 1 <= int(request.get("trace_batch_jobs", 1)) <= 16:
        raise ValueError("trace_batch_jobs 须为 1–16")
    top_k = int(request.get("mask_top_k", 0))
    if not 0 <= top_k <= 8 or (top_k and not request.get("mask_share")):
        raise ValueError("mask_top_k 须为 0–8，非零时需要 mask_share")
    if float(request.get("mask_share_path_px", 12.0)) <= 0:
        raise ValueError("mask_share_path_px 须为正数")
    if request.get("mask_share_additive") and not request.get("mask_share"):
        raise ValueError("mask_share_additive 需要 mask_share")
    if policy_mask_input is not None and policy_mask_input not in ("none", "instance"):
        raise ValueError(f"照片 BC 路线不支持掩膜契约 {policy_mask_input}")
    if policy_mask_input == "instance" and not request.get("identity_seg_model"):
        raise ValueError("该 BC 策略需要实例身份，请选择线身份分割模型")


def trace_export(detail: dict | None, path: list) -> dict:
    """Serialize one trace with aligned geometry, scores, actions and stop reason."""
    detail = detail or {}
    scores = detail.get("step_scores") or []
    headings = detail.get("headings") or []
    actions = detail.get("actions") or []
    steps = len(scores)
    geometry = [[round(float(u), 1), round(float(v), 1)] for u, v in (path or [])]
    stop = detail.get("stop")
    count = steps or len(geometry)
    entry = {
        "recorded": bool(steps),
        "steps": int(detail.get("steps", count)),
        "stride": 1,
        "endpoint": geometry[-1] if geometry else None,
        "stop": stop,
        "stop_label": STOP_LABELS.get(stop) or (
            "补配轨迹，未记录逐步明细" if not steps else None
        ),
        "gate_rejected_steps": int(detail.get("rejected_steps", 0)),
        "jump_blocks": int(detail.get("jump_blocks", 0)),
    }
    indices = list(range(count))
    if count > TRACE_DETAIL_LIMIT:
        entry["stride"] = stride = -(-count // TRACE_DETAIL_LIMIT)
        indices = list(range(0, count, stride))
        if indices[-1] != count - 1:
            indices.append(count - 1)
    entry["points"] = [geometry[i] if i < len(geometry) else None for i in indices]
    if steps:
        entry["mean_step_score"] = round(sum(float(value) for value in scores) / steps, 4)
        entry["step_scores"] = [round(float(scores[i]), 4) for i in indices]
        entry["headings_deg"] = [
            round(math.degrees(math.atan2(float(headings[i][1]), float(headings[i][0]))), 1)
            if i < len(headings) else None for i in indices
        ]
        entry["actions"] = [int(actions[i]) if i < len(actions) else None for i in indices]
    return entry


def result(selected: list[dict], endpoints: list[dict], attempts=()):
    """Convert BC tracking output into paired endpoints, traces and failures."""
    pairs, traces, used = [], [], set()
    for item in selected:
        start, end = int(item["start"]), int(item["end"])
        first, second = endpoints[start], endpoints[end]
        path = [[round(float(u), 1), round(float(v), 1)] for u, v in item.get("path") or []]
        tail = (second.get("exit_u"), second.get("exit_v"))
        if tail[0] is None:
            tail = (second.get("u"), second.get("v"))
        if tail[0] is not None and tail[1] is not None:
            path.append([round(float(tail[0]), 1), round(float(tail[1]), 1)])
        reverse = [
            [round(float(u), 1), round(float(v), 1)]
            for u, v in item.get("reverse_path") or []
        ]
        pairs.append((first, second))
        traces.append({
            "path": path,
            "reverse": reverse,
            "score": float(item.get("score", 0.0)),
            "distance": float(item.get("distance", 0.0)),
            "detail": item.get("detail") or {},
            "reverse_detail": item.get("reverse_detail") or {},
        })
        for key in ("mask_search_stage", "mask_donor", "search_masks"):
            if key in item:
                traces[-1][key] = item[key]
        used.update((start, end))
    unpaired = [endpoint for index, endpoint in enumerate(endpoints) if index not in used]
    failed = []
    for attempt in attempts:
        start = int(attempt["start"])
        partner = attempt.get("partner")
        failed.append({
            "start": start,
            "endpoint": endpoints[start],
            "partner_hole": (endpoints[int(partner)].get("hole")
                             if partner is not None else None),
            "path": [[round(float(u), 1), round(float(v), 1)]
                     for u, v in attempt.get("path") or []],
            "score": float(attempt.get("score", 0.0)),
            "steps": int(attempt.get("steps", 0)),
            "detail": attempt.get("detail") or {},
            "default_visible": start not in used,
        })
    return pairs, unpaired, traces, failed


def working_frame(image, endpoints, pitch):
    """Scale photo and endpoints toward the training hole pitch when needed."""
    if not pitch or pitch <= 0:
        return image, endpoints, 1.0
    scale = min(max(BC_TARGET_PITCH / float(pitch), 0.2), 3.0)
    if 0.75 <= scale <= 1.33:
        return image, endpoints, 1.0
    height, width = image.shape[:2]
    work = cv2.resize(
        image, (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
    )
    scaled = []
    for endpoint in endpoints:
        item = dict(endpoint)
        for key in ("u", "v", "exit_u", "exit_v"):
            if item.get(key) is not None:
                item[key] = float(item[key]) * scale
        if item.get("box") is not None:
            item["box"] = np.asarray(item["box"], dtype=np.float32) * scale
        if item.get("point") is not None:
            item["point"] = np.asarray(item["point"], dtype=np.float32) * scale
        scaled.append(item)
    return work, scaled, scale


def identity_map(endpoints, masks, width, height, radius=25.0,
                 capacity=2, align_weight=4.0, assignment="greedy", *,
                 assign=assign_endpoints, direction_helper=exit_directions):
    """Assign endpoint indices to their own masks for six-channel policies."""
    if assignment not in IDENTITY_ASSIGNMENTS:
        raise ValueError(f"未知身份归属：{assignment}")
    direction_helper(endpoints)
    groups, unassigned = assign(
        endpoints, masks, width, height, radius, capacity, align_weight,
        assignment=assignment,
    )
    mapping = {index: masks[mask_index]
               for mask_index, indices in groups.items() for index in indices}
    return mapping, unassigned


def run(image, endpoints, request: dict, device: str, pitch=None, *,
        segmentation_turns=0, default_seg_iou=0.7, policy_mask_input=None,
        model_cache: dict, load_model, predict_segment_masks, identity_mapper=None):
    """Run one BC policy route and return the established internal trace tuple."""
    from bc.geometry import CROP_SIZE
    from bc.tracking import ControllerParams, run_image
    from bc.model import load_policy

    request = resolve_request(request)
    if len(endpoints) < 2:
        return [], list(endpoints), [], [], 1.0, options(request, CROP_SIZE)
    path = request["policy_model"]
    cached = model_cache.get(path)
    if cached is None:
        policy, bins = load_policy(path, weights_only=False)
        try:
            policy.to(device).eval()
        except Exception:
            policy.to("cpu").eval()
        cached = (policy, bins)
        model_cache[path] = cached
    policy, bins = cached
    settings = options(request, CROP_SIZE)
    if settings["path_head"] and getattr(policy, "path_head", None) is None:
        from bc.future_path import FUTURE_PATH_VERSION, FuturePathHead
        import torch
        payload = torch.load(path, map_location="cpu", weights_only=True).get("future_path")
        if payload is None or payload.get("version") != FUTURE_PATH_VERSION:
            raise ValueError("path_head 需要 train bc --future-path 产出的检查点")
        horizon = int(payload["horizon"])
        settings["path_steps"] = min(settings["path_steps"], horizon)
        if settings["hybrid_steps"]:
            if not 2 <= settings["hybrid_steps"] <= horizon:
                raise ValueError(f"hybrid_steps 必须介于 2 和检查点 horizon {horizon} 之间")
        head = FuturePathHead(policy.action.in_features, horizon)
        head.load_state_dict(payload["state_dict"])
        policy.path_head = head.to(device).eval()
    work, work_endpoints, scale = working_frame(image, endpoints, pitch)
    rgb = cv2.cvtColor(work, cv2.COLOR_BGR2RGB)
    identity = None
    mask_candidates = None
    validate_request(request, policy_mask_input)
    if policy.input_channels > 5 and not request.get("identity_seg_model"):
        raise ValueError("六通道策略需要线身份分割模型（identity_seg_model）")
    supplied = "instance" if policy.input_channels > 5 else "none"
    validate_bc_mask_input(policy.input_channels, supplied, policy_mask_input)
    settings["mask_input"] = supplied
    if policy.input_channels > 5:
        seg_path = request["identity_seg_model"]
        seg_model = load_model(seg_path)
        seg_conf = min(max(float(request.get("seg_conf", 0.25)), 0.01), 0.95)
        seg_iou_value = min(max(float(request.get("seg_iou", default_seg_iou)), 0.1), 0.95)
        imgsz = int(min(max(int(request.get("imgsz", 1280)), 320), 2048))
        masks, device = predict_segment_masks(
            seg_model, work, device, turns=segmentation_turns, conf=seg_conf, imgsz=imgsz,
            iou=seg_iou_value,
        )
        work_height, work_width = work.shape[:2]
        radius = float(min(max(float(request.get("radius", 25)), 5), 120))
        assignment = str(request.get("identity_assignment") or "greedy")
        if settings.get("mask_top_k"):
            masks = [np.ascontiguousarray(np.asarray(mask, dtype=bool), dtype=np.uint8) * 255
                     for mask in masks]
            mask_candidates = (work_endpoints, masks, radius)
        mapper = identity_mapper or identity_map
        identity, unassigned = mapper(
            work_endpoints, masks, work_width, work_height, radius,
            assignment=assignment,
        )
        settings["identity"] = {
            "masks": len(masks),
            "assignment": assignment,
            "detected": len(work_endpoints),
            "assigned": len(identity),
            "unassigned": len(unassigned),
        }
    details: dict = {}
    selected = run_image(
        rgb, work_endpoints, policy, bins,
        settings["crop_size"], settings["arrival"], settings["max_steps"],
        settings["threshold"], settings["hypotheses"],
        probe_rescue=settings["probe_rescue"],
        single_threshold=settings["single_threshold"],
        arrival_angle=settings["arrival_angle"],
        details=details,
        identity_map=identity,
        mask_share=settings.get("mask_share", False),
        mask_candidates=mask_candidates, mask_top_k=settings.get("mask_top_k", 0),
        mask_share_path_px=settings.get("mask_share_path_px", 12.0),
        mask_share_additive=settings.get("mask_share_additive", False),
        batch_jobs=settings.get("trace_batch_jobs", 1),
        jump_refinement=settings["jump_refinement"],
        branch_lookahead=settings["branch_lookahead"],
        params=ControllerParams(
            heading_smooth=settings["heading_smooth"],
            terminate_guard=settings["terminate_guard"],
            probe_count=settings["probe_count"],
            probe_step=settings["probe_step"],
            probe_steps=settings["probe_steps"],
            start_color=settings["start_color"],
            color_weight=settings["color_weight"],
            jump_guard=settings["jump_guard"],
            arrival_gate_single=settings["arrival_gate_single"],
            pair_path_check=settings["pair_path_check"],
            jump=settings["jump"],
            terminate=settings["terminate"],
            probe_terminate=settings.get("probe_terminate"),
            path_steps=(settings["path_steps"]
                        if settings["path_head"] and not settings["hybrid_steps"] else 0),
            arrival_check_all_waypoints=settings["arrival_check_all_waypoints"],
            hybrid_steps=settings["hybrid_steps"],
            hybrid_heading_once=settings.get("hybrid_heading_once", True),
            hybrid_arrival_final_only=settings["hybrid_arrival_final_only"],
        ),
    )
    settings["pair_path_rejected"] = int(details.get("pair_path_rejected", 0))
    if "mask_share" in details:
        settings["mask_share_stats"] = details["mask_share"]
    attempts = details.get("attempts") or []
    if scale != 1.0:
        for item in selected:
            item["path"] = [np.asarray(point, dtype=np.float32) / scale
                            for point in item["path"]]
            if item.get("reverse_path"):
                item["reverse_path"] = [np.asarray(point, dtype=np.float32) / scale
                                        for point in item["reverse_path"]]
        for attempt in attempts:
            attempt["path"] = [np.asarray(point, dtype=np.float32) / scale
                               for point in attempt["path"]]
    return (*result(selected, endpoints, attempts), scale, settings)


def infer_pairs(image, endpoints, request: dict, *, context: dict) -> dict:
    """Run BC inference and preserve route-specific warnings and diagnostics."""
    warnings = []
    pairs, unpaired = [], list(endpoints)
    traces, failed, scale, settings = [], [], 1.0, None
    try:
        pairs, unpaired, traces, failed, scale, settings = run(
            image, endpoints, request, context["device"], context["pitch"],
            segmentation_turns=context["segmentation_turns"],
            default_seg_iou=context["default_seg_iou"],
            policy_mask_input=context["policy_mask_input"],
            model_cache=context["model_cache"],
            load_model=context["load_model"],
            predict_segment_masks=context["predict_segment_masks"],
            identity_mapper=context["identity_mapper"],
        )
    except Exception as exc:
        warnings.append(f"BC 追踪失败：{exc}")
    if len(endpoints) >= 2 and not pairs:
        warnings.append(
            "BC 追踪未配出跳线：可调低双向门限、打开探针救援，"
            "或检查端点检测是否漏线；叠加图不会有追踪线。"
        )
    elif pairs and any(len(trace["path"]) < 2 for trace in traces):
        warnings.append("部分配对没有追踪路径，叠加图已用端点连线代替。")
    turns_applied = (context["segmentation_turns"]
                     if settings and settings.get("identity") is not None else None)
    return {
        "pairs": pairs,
        "unpaired": unpaired,
        "masks": [],
        "device": context["device"],
        "bc_scale": scale,
        "bc_settings": settings,
        "seg_settings": None,
        "seg_turns_applied": turns_applied,
        "traces": traces,
        "failed": failed,
        "warnings": warnings,
    }


def wire_fields(trace: dict) -> dict:
    """Serialize BC trace metadata attached to a paired wire."""
    exported = trace_export(trace.get("detail"), trace["path"])
    for key in ("mask_search_stage", "mask_donor", "search_masks"):
        if key in trace:
            exported[key] = trace[key]
    exported["pair_score"] = round(float(trace["score"]), 4)
    exported["path_distance_px"] = round(float(trace["distance"]), 1)
    fields = {"trace_points": len(trace["path"]), "trace": exported}
    if trace.get("reverse"):
        fields["trace_points_back"] = len(trace["reverse"])
        fields["trace_back"] = trace_export(trace.get("reverse_detail"), trace["reverse"])
    return fields


def failed_trace_fields(failed: list[dict]) -> list[dict]:
    """Serialize BC trace attempts that did not become selected wire pairs."""
    output = []
    for order, attempt in enumerate(failed, start=1):
        endpoint = attempt["endpoint"]
        detail = trace_export(attempt.get("detail"), attempt["path"])
        output.append({
            "id": f"F{order}",
            "hole": endpoint.get("hole"),
            "endpoint_index": int(attempt["start"]),
            "partner_hole": attempt.get("partner_hole"),
            "u": _round_value(endpoint.get("u")),
            "v": _round_value(endpoint.get("v")),
            "points": len(attempt["path"]),
            "steps": attempt["steps"],
            "score": _round_value(attempt["score"], 3),
            "stop": detail["stop"],
            "stop_label": detail["stop_label"],
            "gate_rejected_steps": detail["gate_rejected_steps"],
            "trace": detail,
            "default_visible": bool(attempt.get("default_visible", True)),
        })
    return output


def result_fields(instances, request: dict, *, board=None, traces=(), failed=(),
                  round_value=None) -> dict:
    return {
        "models": {
            "seg": request.get("identity_seg_model"),
            "pose": request.get("pose_model"),
            "policy": request.get("policy_model"),
            "pair_mode": "bc_trace",
        },
        "result": {"failed_traces": failed_trace_fields(list(failed))},
    }
