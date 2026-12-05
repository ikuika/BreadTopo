"""Recognize breadboard photos from pixel arrays and explicit model paths."""
from __future__ import annotations

import math
import re
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from photo_routes import inference_adapter, route_names
from photo_routes.contracts import round_value, route_fields
from vision.hole_ids import apply_id_frame, normalize_frame, quarter_turn_frame
from vision.endpoints import (
    block_pitches, filter_off_board_endpoints, hole_for_with_keypoint_fallback,
    project_endpoint,
)
from vision.mask_pairing import assign_endpoints, exit_directions
from vision.rotation import (
    inverse_affine,
    inverse_box,
    inverse_mask,
    inverse_point,
    inverse_points,
    inverse_vector,
    quad_residual_deg,
    quad_rotation,
    rotate_image,
)

DEFAULT_SEG_IOU = 0.7
ROUTES = route_names()
_MODEL_CACHE: dict[str, object] = {}
# 侧栏可选设备；只做可用性探测，不加载权重。auto 表示按可用性自动挑选。
DEVICE_CHOICES = ("auto", "cpu", "gpu", "xpu", "cuda", "cuda:0")
DEVICE_LABELS = {
    "auto": "Auto", "cpu": "CPU", "gpu": "GPU", "xpu": "GPU",
    "cuda": "GPU", "cuda:0": "GPU",
}


def resolve_device(requested: str) -> str:
    value = str(requested or "auto").strip().lower()
    if value not in {"", "auto", "gpu"}:
        return "cuda:0" if value == "cuda" else value
    try:
        import torch
    except Exception:
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "cuda:0"
    except Exception:
        pass
    try:
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return "xpu"
    except Exception:
        pass
    return "cpu"



def available_devices() -> list[dict]:
    """Report generic GPU availability without exposing backend names in the GUI."""
    has_gpu = False
    has_cuda = False
    has_xpu = False
    try:
        import torch
    except Exception:
        torch = None
    if torch is not None:
        try:
            has_cuda = bool(torch.cuda.is_available())
        except Exception:
            pass
        try:
            has_xpu = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        except Exception:
            pass
    has_gpu = has_cuda or has_xpu
    items = [{"value": "gpu", "label": "GPU", "available": has_gpu}]
    items.append({"value": "cpu", "label": "CPU", "available": True})
    return items



def requested_device(request: dict, default: str = "cpu") -> str:
    """解析单次请求的设备；未指定时沿用启动参数，保持既有调用行为。"""
    raw = request.get("device")
    if not raw:
        return default
    value = str(raw).strip().lower()
    if value not in DEVICE_CHOICES:
        raise ValueError(f"未知推理设备：{raw}")
    return resolve_device(value)



def load_model(path: str):
    model = _MODEL_CACHE.get(path)
    if model is None:
        from ultralytics import YOLO

        model = YOLO(path)
        _MODEL_CACHE[path] = model
    return model



def predict(model, image, device: str, **kwargs):
    """推理一次；设备不可用时退回 CPU，返回 (结果, 实际设备)。"""
    try:
        return model.predict(image, device=device, verbose=False, **kwargs)[0], device
    except Exception:
        if device == "cpu":
            raise
        return model.predict(image, device="cpu", verbose=False, **kwargs)[0], "cpu"



def _reject_snap_outliers(holes, predicted, pitch):
    """把被伪孔心拽离局部网格的端子孔回退到纯几何预测。

    导线和阴影在自适应阈值图上会碎成和孔径相近的小块；一旦它落在吸附半径
    内、又比真孔更近（真孔被导线遮住时就会发生），孔位就被拽过去了。判据是
    列距的二阶差分：真实网格在透视下相邻列距平缓变化，被拽偏的孔会让左右两个
    间距一增一减，二阶差分出现孤立尖峰。只处理端子行，电源轨有自己的顺序约束。
    """
    if not predicted or not holes or pitch <= 0:
        return 0
    groups = {}
    for index, hole in enumerate(holes):
        match = re.fullmatch(r"([A-Z])(\d+)", str(hole.get("id") or ""))
        if not match:
            continue
        groups.setdefault(match.group(1), []).append((int(match.group(2)), index))
    reverted = 0
    for columns in groups.values():
        if len(columns) < 5:
            continue
        columns.sort()
        indices = [item[1] for item in columns]
        gaps = [holes[indices[i + 1]]["u"] - holes[indices[i]]["u"]
                for i in range(len(indices) - 1)]
        seconds = [abs(gaps[i + 1] - gaps[i]) for i in range(len(gaps) - 1)]
        if not seconds:
            continue
        threshold = max(0.35 * pitch, 5.0 * float(np.median(seconds)))
        for offset, value in enumerate(seconds):
            if value <= threshold:
                continue
            index = indices[offset + 1]
            hole = holes[index]
            origin = predicted.get(hole["id"])
            if origin is None:
                continue
            if abs(hole["u"] - origin[0]) < 1e-9 and abs(hole["v"] - origin[1]) < 1e-9:
                continue
            hole["u"], hole["v"] = origin
            reverted += 1
    return reverted



def normalize_orientation(value) -> str:
    text = str(value or "natural").strip().lower()
    if text == "auto":
        return "auto"
    return normalize_frame(text)



def run_boardmap(image, flip: bool, confirm_orientation: bool, column_shift: int = 0,
                  snap: bool = True, orientation: str = "natural", probe_image=None):
    """自动孔位识别，返回与 boardmap CLI 同构的 JSON（含 frame_homography）。

    orientation 只重命名孔号，不改孔位几何：
      natural          模板左上角为 A1（历史默认）
      mirror           列号按丝印反向（1 列在右）
      half-turn        上下翻转（A 行在下）
      mirror+half-turn 同时镜像和翻转
      auto             读端部列号丝印推断 mirror 或 half-turn，读不清则保持原号
    probe_image 用于 auto：识别在旋转后的图上做，丝印仍从原始照片读，避免
    90° 旋转把端标方向语义带反。
    """
    from boardmap.auto import auto_controls
    from boardmap.cli import _snap_radius
    from boardmap.detect import detect_hole_centroids
    from boardmap.mapping import build_hole_map, refine_rails, snap_holes
    from boardmap.profile import BoardProfile

    requested_orientation = normalize_orientation(orientation)
    profile = BoardProfile.standard_830()
    auto = auto_controls(
        image, profile, flip=flip, orientation_confirmed=confirm_orientation or flip,
        column_shift=int(column_shift or 0),
    )
    controls = auto.get("dense_controls") or auto["controls"]
    height, width = image.shape[:2]
    result = build_hole_map(
        profile,
        controls,
        {"path": "upload", "width": width, "height": height},
        degree=auto.get("mapping_degree", 1),
    )
    centers = detect_hole_centroids(image)
    radius = _snap_radius(result["holes"], profile)
    predicted = {hole["id"]: (hole["u"], hole["v"]) for hole in result["holes"]}
    if snap:
        result["holes"], snapped = snap_holes(
            result["holes"], centers, radius=radius, profile=profile,
        )
        result["holes"], refined = refine_rails(result["holes"], centers, profile)
        reverted = _reject_snap_outliers(result["holes"], predicted, radius / 0.6)
    else:
        snapped = refined = reverted = 0
    deltas = []
    for hole in result["holes"]:
        origin = predicted.get(hole["id"])
        if origin is None:
            continue
        deltas.append(math.hypot(hole["u"] - origin[0], hole["v"] - origin[1]))
    if deltas:
        ordered = sorted(deltas)
        # 位移超过半个吸附半径说明这一孔几乎是被孔心拽过去的；导线、阴影
        # 造成的伪孔心就藏在这个区间里。
        result["stats"]["snap_delta"] = {
            "median_px": round(float(ordered[len(ordered) // 2]), 3),
            "p90_px": round(float(ordered[int(len(ordered) * 0.9)]), 3),
            "max_px": round(float(ordered[-1]), 3),
            "radius_px": round(float(radius), 3),
            "over_half_radius": int(sum(1 for value in deltas if value > 0.5 * radius)),
            "applied": bool(snap),
        }
    result["stats"]["snapped_holes"] = snapped
    result["stats"]["refined_rail_holes"] = refined
    result["stats"]["reverted_snap_outliers"] = reverted
    result["auto"] = {
        "method": auto["detection"]["method"],
        "mapping_degree": auto.get("mapping_degree", 1),
        "frame_homography": [
            [float(value) for value in row] for row in auto["frame_homography"]
        ],
        "alignment_score": float(auto["alignment_score"]),
        "orientation": auto["orientation"],
        "column_shift": int(column_shift or 0),
        "column_shift_applied": bool((auto.get("detection") or {}).get("column_shift")),
        "column_anchor": (auto.get("detection") or {}).get("column_anchor"),
    }
    quality = auto.get("quality") or {}
    result["quality"] = quality
    result["needs_review"] = bool(quality.get("needs_review", False))
    result["diagnostics"] = [
        {"level": "warning", "code": item["code"], "message": item["message"]}
        for item in quality.get("reasons", []) if item.get("blocking")
    ]
    silkscreen = None
    applied_orientation = requested_orientation
    if requested_orientation == "auto":
        if flip:
            silkscreen = {"status": "unknown", "reason": "flip 与自动丝印判向同时使用会重复翻转"}
        else:
            from boardmap.silkscreen import read_column_end_labels

            probe_image = image if probe_image is None else probe_image
            transform = np.asarray(auto["frame_homography"], dtype=float)
            if probe_image is not image:
                probe = auto_controls(
                    probe_image, profile, flip=flip,
                    orientation_confirmed=confirm_orientation or flip,
                    column_shift=int(column_shift or 0),
                )
                transform = np.asarray(probe["frame_homography"], dtype=float)
            silkscreen = read_column_end_labels(probe_image, transform, profile)
        applied_orientation = {
            "left60": "mirror",
            "right60": "half-turn",
        }.get(silkscreen.get("status"), "natural")
        if probe_image is not image:
            applied_orientation = quarter_turn_frame(applied_orientation)
        message = {
            "mirror": "按端部丝印判定列号左右镜像，已重命名孔号，请核对首末列",
            "half-turn": "按端部丝印判定照片从板另一端拍摄，已上下翻转孔号，请核对首末行",
            "natural": "端部丝印不可辨，孔号方向未自动修正",
        }[applied_orientation]
        result["diagnostics"].append(
            {"level": "warning", "code": "orientation_auto", "message": message}
        )
    report = apply_id_frame(result, applied_orientation)
    report["requested"] = requested_orientation
    result["silkscreen"] = silkscreen
    return result



def _bc_adapter():
    return inference_adapter("bc")


def __getattr__(name: str):
    """Expose moved BC helpers through the old module path during migration."""
    if name in {"BC_TARGET_PITCH", "TRACE_DETAIL_LIMIT", "STOP_LABELS",
                "IDENTITY_ASSIGNMENTS"}:
        return getattr(_bc_adapter(), name)
    raise AttributeError(name)


def _bc_options(request: dict, crop_size: int) -> dict:
    return _bc_adapter().options(request, crop_size)


def _trace_export(detail: dict | None, path: list) -> dict:
    return _bc_adapter().trace_export(detail, path)


def _bc_result(selected: list[dict], endpoints: list[dict], attempts=()):
    return _bc_adapter().result(selected, endpoints, attempts)


def _bc_working_frame(image, endpoints, pitch):
    return _bc_adapter().working_frame(image, endpoints, pitch)


def identity_map(endpoints, masks, width, height, radius=25.0,
                 capacity=2, align_weight=4.0, assignment="greedy"):
    return _bc_adapter().identity_map(
        endpoints, masks, width, height, radius, capacity, align_weight, assignment,
        assign=assign_endpoints, direction_helper=exit_directions,
    )


def segmentation_turns(board, model_path, enabled, upright_checkpoint=None):
    """Return a clockwise quarter-turn for a clearly vertical B1 lattice."""
    if not enabled or not board or not model_path:
        return 0
    auto = board.get("auto") or {}
    if auto.get("method") != "lattice" or (auto.get("column_anchor") or {}).get("status") != "confirmed":
        return 0
    if upright_checkpoint is None or Path(model_path).resolve() != Path(upright_checkpoint).resolve():
        return 0

    holes = {hole["id"]: hole for hole in board.get("holes", ()) if hole.get("in_frame", True)}
    # 两侧的孔列走向都应落在竖直方向 ±20° 内。只取轴，不依赖孔号正反。
    max_slope = math.tan(math.radians(20))
    for row in ("C", "H"):
        first, last = holes.get(f"{row}5"), holes.get(f"{row}59")
        if first is None or last is None:
            return 0
        dx, dy = last["u"] - first["u"], last["v"] - first["v"]
        if not math.isfinite(dx) or not math.isfinite(dy) or dy == 0 or abs(dx) > abs(dy) * max_slope:
            return 0
    return 3



def seg_iou(request: dict, default: float = DEFAULT_SEG_IOU) -> float:
    return min(max(float(request.get("seg_iou", default)), 0.1), 0.95)



def _predict_segment_masks(model, image, device, *, turns, conf, imgsz, iou):
    """Compatibility wrapper; jumper mask inference lives in its model adapter."""
    from mvmodels.jumper_segmentation import predict_masks

    height, width = image.shape[:2]
    return predict_masks(
        model, image, device, turns=turns, conf=conf, imgsz=imgsz, iou=iou,
        width=width, height=height, fallback_to_cpu=True,
    )



def _run_bc(image, endpoints, request: dict, device: str, pitch=None, *,
            segmentation_turns=0, default_seg_iou=DEFAULT_SEG_IOU, policy_mask_input=None):
    """Compatibility facade for the BC route adapter."""
    return _bc_adapter().run(
        image, endpoints, request, device, pitch,
        segmentation_turns=segmentation_turns,
        default_seg_iou=default_seg_iou,
        policy_mask_input=policy_mask_input,
        model_cache=_MODEL_CACHE,
        load_model=load_model,
        predict_segment_masks=_predict_segment_masks,
        identity_mapper=identity_map,
    )



def _center(box) -> tuple[float, float]:
    return float((box[0] + box[2]) / 2), float((box[1] + box[3]) / 2)



def _endpoint_payload(endpoint: dict) -> dict:
    return {
        "u": round_value(endpoint.get("u")),
        "v": round_value(endpoint.get("v")),
        "exit_u": round_value(endpoint.get("exit_u")),
        "exit_v": round_value(endpoint.get("exit_v")),
        "conf": round_value(endpoint.get("conf"), 3),
        "hole": endpoint.get("hole"),
        "hole_candidate": endpoint.get("hole_candidate"),
        "hole_distance": round_value(endpoint.get("hole_distance")),
        "hole_source": endpoint.get("hole_source"),
        "hole_conflict": endpoint.get("hole_conflict"),
        "reject_reason": endpoint.get("endpoint_reject_reason"),
        "hole_ratio": round_value(endpoint.get("endpoint_hole_ratio"), 3),
    }



def _resistor_entries(instances: list[dict]) -> list[dict]:
    """Compatibility facade for the resistor route's result adapter."""
    from photo_routes.resistor import entries

    return entries(instances)



def upright_rotation(image):
    """Use the board quad to find the 90° rotation that puts the long edge horizontal."""
    try:
        from boardmap.detect import DetectionError, detect_board_quad

        try:
            quad = detect_board_quad(image)["quad"]
        except DetectionError:
            return 0, None
    except Exception:
        return 0, None
    k = quad_rotation(quad)
    return k, quad_residual_deg(quad, k)



def _restore_detail(detail, k):
    if not detail:
        return
    headings = detail.get("headings")
    if headings:
        detail["headings"] = [list(inverse_vector(dx, dy, k)) for dx, dy in headings]



def _restore_endpoint(endpoint, k, width, height):
    if endpoint.get("u") is not None and endpoint.get("v") is not None:
        endpoint["u"], endpoint["v"] = inverse_point(
            endpoint["u"], endpoint["v"], k, width, height,
        )
    if endpoint.get("exit_u") is not None and endpoint.get("exit_v") is not None:
        endpoint["exit_u"], endpoint["exit_v"] = inverse_point(
            endpoint["exit_u"], endpoint["exit_v"], k, width, height,
        )
    if endpoint.get("point") is not None:
        endpoint["point"] = inverse_points([endpoint["point"]], k, width, height)[0]
    if endpoint.get("box") is not None:
        endpoint["box"] = inverse_box(endpoint["box"], k, width, height)
    if endpoint.get("dir") is not None:
        dx, dy = endpoint["dir"]
        endpoint["dir"] = inverse_vector(dx, dy, k)



def _restore_resistor(instance, k, width, height):
    """Compatibility facade for the resistor route's coordinate adapter."""
    from photo_routes.resistor import restore_instances

    restore_instances([instance], k, width, height)



def restore_to_original(k, width, height, endpoints, masks, board, traces, failed,
                         resistors=(), *, route_instances=None, route_adapter=None):
    """Map every prediction produced on the upright image back to the photo frame."""
    for endpoint in endpoints:
        _restore_endpoint(endpoint, k, width, height)
    if route_instances is None:
        route_instances = resistors
    if route_instances:
        if route_adapter is None:
            route_adapter = inference_adapter("resistor")
        route_adapter.restore_instances(route_instances, k, width, height)
    masks[:] = [inverse_mask(mask, k) for mask in masks]
    if board:
        holes = board.get("holes") or []
        points = inverse_points([[hole["u"], hole["v"]] for hole in holes], k, width, height)
        for hole, (u, v) in zip(holes, points):
            hole["u"], hole["v"] = float(u), float(v)
        image_meta = board.setdefault("image", {})
        image_meta["width"], image_meta["height"] = width, height
        auto = board.get("auto") or {}
        homography = auto.get("frame_homography")
        if homography is not None:
            mapped = inverse_affine(k, width, height) @ np.asarray(homography, dtype=float)
            auto["frame_homography"] = mapped.tolist()
    for trace in traces:
        trace["path"] = inverse_points(trace.get("path") or [], k, width, height).tolist()
        trace["reverse"] = inverse_points(
            trace.get("reverse") or [], k, width, height,
        ).tolist()
        _restore_detail(trace.get("detail"), k)
        _restore_detail(trace.get("reverse_detail"), k)
    for attempt in failed:
        attempt["path"] = inverse_points(
            attempt.get("path") or [], k, width, height,
        ).tolist()
        _restore_detail(attempt.get("detail"), k)



def recognize(image, request: dict, *, default_device: str = "cpu",
              default_seg_iou: float = DEFAULT_SEG_IOU, upright_seg_checkpoint=None,
              render_data: dict | None = None, policy_mask_input: str | None = None) -> dict:
    """Run board, jumper segmentation, BC, or optional resistor recognition.

    Model paths come from the caller. Results use original image coordinates.
    An optional render_data dict receives arrays for callers that draw overlays.
    policy_mask_input can declare a known BC policy's expected mask input.
    """
    route = request.get("route", "seg")
    if route not in ROUTES:
        raise ValueError("未知识别路线")
    route_adapter = inference_adapter(route)
    resolve_request = getattr(route_adapter, "resolve_request", None)
    if callable(resolve_request):
        request = resolve_request(request)
    validate_request = getattr(route_adapter, "validate_request", None)
    if callable(validate_request):
        validate_request(request, policy_mask_input)
    started = time.time()
    warnings: list[str] = []
    height, width = image.shape[:2]
    device_request = requested_device(request, default_device)
    device = device_request

    conf = min(max(float(request.get("conf", 0.25)), 0.01), 0.95)
    seg_conf = min(max(float(request.get("seg_conf", 0.25)), 0.01), 0.95)
    seg_iou_value = seg_iou(request, default_seg_iou)
    imgsz = int(min(max(int(request.get("imgsz", 1280)), 320), 2048))
    radius = float(min(max(float(request.get("radius", 25)), 5), 120))
    pair_mode = request.get("pair_mode", "evidence")
    flip = bool(request.get("flip", False))
    confirm_orientation = bool(request.get("confirm_orientation", True))
    try:
        orientation = normalize_orientation(request.get("orientation", "natural"))
    except ValueError as exc:
        orientation = "natural"
        warnings.append(str(exc))
    try:
        column_shift = int(request.get("column_shift") or 0)
    except (TypeError, ValueError):
        column_shift = 0
        warnings.append("列锚点偏移必须是整数，已按 0 处理")
    endpoint_hole_limit = float(min(max(float(request.get("endpoint_hole_limit", 1.5)), 0.0), 5.0))

    rotation_k, residual_deg = upright_rotation(image)
    work_image = rotate_image(image, rotation_k) if rotation_k else image
    work_height, work_width = work_image.shape[:2]
    rotation_deg = 90 if rotation_k == 1 else (-90 if rotation_k == 3 else 0)
    if residual_deg is not None and residual_deg > 30.0:
        warnings.append(
            f"板面残余倾角 {residual_deg:.0f}°，超出合成训练范围，识别结果仅供参考"
        )

    board = None
    try:
        options = {}
        if column_shift:
            options["column_shift"] = column_shift
        if orientation != "natural":
            options["orientation"] = orientation
        if orientation == "auto" and rotation_k:
            options["probe_image"] = image
        board = run_boardmap(work_image, flip, confirm_orientation, **options)
        frame_report = (board or {}).get("id_frame") or {}
        if orientation == "auto":
            silkscreen = (board or {}).get("silkscreen") or {}
            if frame_report.get("frame") == "natural":
                warnings.append(
                    "孔号方向自动判定失败："
                    f"{silkscreen.get('reason') or '端部丝印不可辨'}，孔号保持自动识别结果"
                )
            else:
                warnings.append(
                    f"孔号方向已按端部丝印自动改为 {frame_report.get('frame')}，"
                    "请核对首末行和首末列"
                )
        anchor = ((board or {}).get("auto") or {}).get("column_anchor") or {}
        if anchor.get("status") == "ambiguous":
            warnings.append(
                "列锚点不确定（端部支持不足），请核对首末列孔号；"
                "必要时用列锚点偏移参数修正"
            )
    except Exception as exc:
        warnings.append(f"孔位识别失败：{exc}")

    seg_upright = request.get("seg_upright") is True
    seg_model_key = getattr(route_adapter, "SEGMENTATION_MODEL_KEY", "seg_model")
    seg_model_path = request.get(seg_model_key)
    seg_turns = segmentation_turns(
        board, seg_model_path,
        seg_upright and bool(getattr(route_adapter, "USES_SEG_UPRIGHT", False)),
        upright_seg_checkpoint,
    )
    seg_turns_applied = None

    board_pose = None
    if board and getattr(route_adapter, "USES_POSE_ENDPOINTS", False):
        try:
            from calibrate import calibration_from_boardmap

            board_pose = calibration_from_boardmap(board)
        except Exception as exc:
            warnings.append(f"板面标定退化，孔号改用端点几何估计：{exc}")
    if board and board.get("needs_review"):
        reasons = [
            item.get("message") for item in (board.get("diagnostics") or [])
            if item.get("message")
        ]
        if reasons:
            warnings.extend(f"孔位质量门：{message}" for message in reasons)
        else:
            warnings.append("孔位质量门存在阻断项，请在叠加图上核对孔号与方向。")

    endpoints: list[dict] = []
    rejected_endpoints: list[dict] = []
    masks: list = []
    pairs: list = []
    traces: list[dict] = []
    failed: list[dict] = []
    bc_scale = 1.0
    bc_settings: dict | None = None
    seg_settings: dict | None = None
    unpaired: list = []
    route_instances: list[dict] = []
    hole_tolerance = float(min(max(float(request.get("hole_tolerance", 0.5)), 0.1), 5.0))
    hole_conflict_policy = request.get("hole_conflict_policy", "legacy")
    if hole_conflict_policy not in ("legacy", "review", "prefer-pose"):
        raise ValueError("hole_conflict_policy 须为 legacy、review 或 prefer-pose")

    if route_adapter is not None and hasattr(route_adapter, "infer_instances"):
        route_instances, device, route_warnings = route_adapter.infer_instances(
            work_image, board, request, device, conf=conf, imgsz=imgsz,
            hole_tolerance=hole_tolerance, load_model=load_model, predict=predict,
        )
        warnings.extend(route_warnings)
    elif getattr(route_adapter, "USES_POSE_ENDPOINTS", False):
        options = SimpleNamespace(
            use_keypoints=True, keypoint_ratio=1.0, hole_tolerance=0.5,
            hole_pitch_fallback=12.0, keypoint_tolerance=1.0, prefer_keypoint=True,
            hole_conflict_policy=hole_conflict_policy,
        )
        holes = board["holes"] if board else []
        pitches = block_pitches(holes) if holes else {}

        try:
            pose_model = load_model(request["pose_model"])
            result, device = predict(pose_model, work_image, device, conf=conf, imgsz=imgsz)
            keypoints = result.keypoints.xy.cpu().numpy() if result.keypoints is not None else None
            for index, box in enumerate(result.boxes):
                if int(box.cls.item()) != 0:
                    continue
                point = keypoints[index, 0] if keypoints is not None else None
                endpoints.append({
                    "box": box.xyxy[0].cpu().numpy(),
                    "conf": float(box.conf.item()),
                    "point": point,
                })
            endpoints.sort(key=lambda item: item["conf"], reverse=True)
        except Exception as exc:
            warnings.append(f"端点检测失败：{exc}")

        for endpoint in endpoints:
            u, v, exit_u, exit_v = project_endpoint(endpoint, board_pose, options)
            endpoint.update(u=u, v=v, exit_u=exit_u, exit_v=exit_v)
            conflict = None
            if board:
                hole_id, _hole, distance, source, candidate, conflict = \
                    hole_for_with_keypoint_fallback(
                        endpoint, board_pose, "boardmap" if board_pose else None,
                        options, holes, holes, pitches,
                    )
            else:
                hole_id = distance = candidate = source = None
            endpoint.update(
                hole=hole_id, hole_distance=distance, hole_source=source,
                hole_candidate=candidate, hole_conflict=conflict,
            )

        rejected_endpoints = []
        if endpoint_hole_limit > 0:
            endpoints, rejected_endpoints = filter_off_board_endpoints(
                endpoints, holes, pitches, endpoint_hole_limit, options.hole_pitch_fallback,
            )
        if rejected_endpoints:
            warnings.append(
                f"端点质量门：{len(rejected_endpoints)} 个端点远离板面孔位，已忽略。"
            )

        recovered = [
            item for item in endpoints
            if str(item.get("hole_source", "")).endswith("_keypoint")
        ]
        conflicts = [item for item in endpoints if item.get("hole_conflict")]
        if recovered:
            names = "、".join(str(item.get("hole")) for item in recovered[:6])
            warnings.append(
                f"线缆出口对称点补孔号 {len(recovered)} 个：{names}；请核对。"
            )
        unresolved = [item for item in conflicts if item.get("hole") is None]
        resolved = [item for item in conflicts if item.get("hole") is not None]
        if unresolved:
            candidates = "、".join(
                f"{item['hole_candidate']} / {item['hole_conflict']}"
                for item in unresolved[:6]
            )
            warnings.append(f"孔号冲突待复核 {len(unresolved)} 个：{candidates}。")
        if resolved:
            pairs = "、".join(
                f"{item['hole']} / {item['hole_conflict']}" for item in resolved[:6]
            )
            detail = ("采用通过质量门的位姿结果" if hole_conflict_policy == "prefer-pose"
                      else "请核对所选孔号")
            warnings.append(f"孔号与线缆出口对称点冲突 {len(resolved)} 个：{pairs}；{detail}。")

        pitch = float(np.median(list(pitches.values()))) if pitches else None
        route_context = {
            "device": device,
            "pitch": pitch,
            "segmentation_turns": seg_turns,
            "default_seg_iou": default_seg_iou,
            "policy_mask_input": policy_mask_input,
            "model_cache": _MODEL_CACHE,
            "load_model": load_model,
            "predict_segment_masks": _predict_segment_masks,
            "identity_mapper": identity_map,
            "seg_conf": seg_conf,
            "seg_iou": seg_iou_value,
            "imgsz": imgsz,
            "radius": radius,
            "pair_mode": pair_mode,
            "work_width": work_width,
            "work_height": work_height,
        }
        inference = route_adapter.infer_pairs(
            work_image, endpoints, request, context=route_context,
        )
        pairs = inference["pairs"]
        unpaired = inference["unpaired"]
        masks = inference["masks"]
        device = inference["device"]
        bc_scale = inference["bc_scale"]
        bc_settings = inference["bc_settings"]
        seg_settings = inference["seg_settings"]
        seg_turns_applied = inference["seg_turns_applied"]
        traces = inference["traces"]
        failed = inference["failed"]
        warnings.extend(inference["warnings"])

    if rotation_k:
        restore_to_original(
            rotation_k, width, height, endpoints, masks, board, traces, failed,
            route_instances=route_instances, route_adapter=route_adapter,
        )
        for endpoint in rejected_endpoints:
            _restore_endpoint(endpoint, rotation_k, width, height)

    if device != device_request:
        warnings.append(f"请求的设备 {device_request} 不可用，已回退到 {device}。")

    route_output = route_fields(
        route_adapter, request, route_instances, board=board, traces=traces,
        failed=failed, round_value=round_value,
    )

    wires = []
    for order, (first, second) in enumerate(pairs, start=1):
        frm, to = first.get("hole"), second.get("hole")
        wire = {
            "id": f"W{order}",
            "from": frm,
            "to": to,
            "hole_ok": bool(frm and to and frm != to),
            "confidence": round_value(min(first["conf"], second["conf"]), 3),
            "endpoints": [_endpoint_payload(first), _endpoint_payload(second)],
        }
        if order <= len(traces):
            trace = traces[order - 1]
            wire_fields = getattr(route_adapter, "wire_fields", None)
            if callable(wire_fields):
                wire.update(wire_fields(trace))
        wires.append(wire)

    board_summary = None
    if board:
        diagnostics = [
            item.get("message") or item.get("code")
            for item in (board.get("diagnostics") or [])
        ]
        board_summary = {
            "holes": len(board["holes"]),
            "method": board["auto"].get("method"),
            "needs_review": bool(board.get("needs_review")),
            "alignment_score": round_value(board["auto"].get("alignment_score"), 3),
            "reprojection_error_median_px": round_value(
                board["stats"].get("reprojection_error_median_px")
            ),
            "snapped_holes": board["stats"].get("snapped_holes"),
            "orientation_confirmed": bool(board["auto"].get("orientation", {}).get("confirmed")),
            "id_frame": (board.get("id_frame") or {}).get("frame", "natural"),
            "column_shift": board["auto"].get("column_shift"),
            "column_shift_applied": board["auto"].get("column_shift_applied"),
            "diagnostics": [item for item in diagnostics if item],
        }

    result = {
        "ok": True,
        "schema": "mv-photo-diagnostic-v1",
        "image": {"width": width, "height": height},
        "input": {"width": width, "height": height},
        "board": board_summary,
        "wires": wires,
        "unpaired": [_endpoint_payload(endpoint) for endpoint in unpaired],
        "rejected_endpoints": [_endpoint_payload(endpoint) for endpoint in rejected_endpoints],
        "warnings": warnings,
        "params": {
            "route": route,
            "device": device,
            "conf": conf,
            "seg_conf": seg_conf,
            "seg_iou": seg_iou_value,
            "endpoint_hole_limit": endpoint_hole_limit,
            "hole_tolerance": hole_tolerance,
            **({"hole_conflict_policy": hole_conflict_policy} if hole_conflict_policy != "legacy" else {}),
            "imgsz": imgsz,
            "radius": radius,
            "flip": flip,
            "confirm_orientation": confirm_orientation,
            "orientation": orientation,
            "column_shift": column_shift,
            "coordinate_frame": "原图像素坐标",
            "rotation_deg": rotation_deg,
            "rotation_residual_deg": round_value(residual_deg, 1),
            "seg_upright": seg_upright,
            "seg_rotation_deg": (None if seg_turns_applied is None else
                                 ((rotation_k + seg_turns_applied + 2) % 4 - 2) * 90),
            "seg": seg_settings,
            "bc": bc_settings,
            "bc_scale_applied": round_value(bc_scale, 3),
        },
        "stats": {
            "endpoints": len(endpoints),
            "endpoints_detected": len(endpoints) + len(rejected_endpoints),
            "endpoints_rejected": len(rejected_endpoints),
            "masks": len(masks),
            "pairs": len(pairs),
            "trace_points": sum(len(trace["path"]) for trace in traces),
            "failed_traces": len(failed),
            "bc_scale": round_value(bc_scale, 3),
            "rotation_deg": rotation_deg,
            "wires_with_holes": sum(1 for wire in wires if wire["hole_ok"]),
            "unpaired_endpoints": len(unpaired),
            "elapsed_ms": int((time.time() - started) * 1000),
        },
        "models": {"route": route, "device": device},
    }
    result.update(route_output["result"])
    result["stats"].update(route_output["stats"])
    result["models"].update(route_output["models"])
    if render_data is not None:
        render_data.update({
            "image": image, "board": board, "masks": masks, "endpoints": endpoints,
            "pairs": pairs, "traces": traces, "failed": failed, "route": route,
            "bc_scale": bc_scale, "rotation_deg": rotation_deg,
        })
        render_data.update(route_output["render_data"])
    return result
