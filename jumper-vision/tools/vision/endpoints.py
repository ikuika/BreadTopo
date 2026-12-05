"""Detection and board-relative endpoint localization shared by pairing strategies."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from board_solver import BoardPose

if TYPE_CHECKING:
    from ultralytics import YOLO


def _nearest_hole(holes, u: float, v: float):
    best = None
    best_distance = math.inf
    for hole in holes:
        if not hole.get("in_frame", True):
            continue
        distance = math.hypot(hole["u"] - u, hole["v"] - v)
        if distance < best_distance:
            best, best_distance = hole, distance
    return best, best_distance


_BLOCK = re.compile(r"([A-Z]+)(\d+)$")


def _block_of(hole) -> str:
    match = _BLOCK.match(str(hole.get("id", "")))
    return match.group(1) if match else ""


def _two_nearest_holes(holes, u: float, v: float):
    """返回 (最近孔, 距离, 次近孔, 次近距离)，用于判断孔号是否可信。"""
    best = second = None
    best_distance = second_distance = math.inf
    for hole in holes:
        if not hole.get("in_frame", True):
            continue
        distance = math.hypot(hole["u"] - u, hole["v"] - v)
        if distance < best_distance:
            best, second = hole, best
            best_distance, second_distance = distance, best_distance
        elif distance < second_distance:
            second, second_distance = hole, distance
    return best, best_distance, second, second_distance


def block_pitches(holes) -> dict[str, float]:
    """每个孔区的孔距中位数；窄排（BI/BP/TI/TP）比主区更密，需按区取门限。"""
    blocks: dict[str, list[dict]] = defaultdict(list)
    for hole in holes:
        if hole.get("in_frame", True):
            blocks[_block_of(hole)].append(hole)
    pitches = {}
    for name, items in blocks.items():
        sample = items[:: max(1, len(items) // 60)]
        nearest = []
        for index, hole in enumerate(sample):
            best = math.inf
            for other_index, other in enumerate(sample):
                if other_index != index:
                    best = min(best, math.hypot(hole["u"] - other["u"], hole["v"] - other["v"]))
            if math.isfinite(best):
                nearest.append(best)
        if nearest:
            nearest.sort()
            pitches[name] = nearest[len(nearest) // 2]
    return pitches


def project_endpoint(endpoint, board_pose, options):
    """把检测框换算成孔口坐标；返回 (u, v, exit_u, exit_v)。"""
    x0, y0, x1, y1 = endpoint["box"]
    box_u, box_v = float((x0 + x1) / 2), float((y0 + y1) / 2)
    exit_u = exit_v = None
    if options.use_keypoints and endpoint.get("point") is not None:
        # 无论有没有板面位姿，都保留可见的线缆出口，供端点对裁剪使用。
        exit_u, exit_v = float(endpoint["point"][0]), float(endpoint["point"][1])
    if board_pose is not None:
        # 壳体框中心 = 孔口与出口投影中点，几何反解把 13 px 偏移消掉。
        u, v = (float(value) for value in board_pose.solve_hole((box_u, box_v)))
    elif exit_u is not None:
        # 孔口在壳体另一侧：孔 ≈ 中心 − 比例 ×（出口 − 中心）。
        u = box_u - options.keypoint_ratio * (exit_u - box_u)
        v = box_v - options.keypoint_ratio * (exit_v - box_v)
    else:
        u, v = box_u, box_v
    return u, v, exit_u, exit_v


def snap_point_to_hole(u: float, v: float, holes, pitches, tolerance: float,
                       fallback_pitch: float = 12.0):
    """像素点吸附到最近孔，返回 `(hole_id, hole, 距离, 原因)`。

    `原因` 为 `ok`/`uncertain`/`ambiguous`/`miss`；后三种 `hole_id` 为 None，
    但 `uncertain`/`ambiguous` 仍带最近孔供复核。跨孔区近 tie 视为不可判。
    """
    hole, distance, second, second_distance = _two_nearest_holes(holes, u, v)
    if hole is None:
        return None, None, distance, "miss"
    block = _block_of(hole)
    pitch = pitches.get(block) or fallback_pitch
    if distance > tolerance * pitch:
        return None, hole, distance, "uncertain"
    if second is not None and _block_of(second) != block:
        if second_distance - distance < max(2.0, 0.15 * pitch):
            return None, hole, distance, "ambiguous"
    return hole["id"], hole, distance, "ok"


def hole_for(endpoint, board_pose, pose_source, options, snap_holes, holes, pitches):
    """按当前精度来源求孔号，返回 (hole_id, hole, 距离, 来源, 候选孔号)。

    孔号不可信时 `hole_id` 为 None、`来源` 带 `_uncertain`/`_ambiguous` 后缀，
    由 `review` 承接；`候选孔号` 仅用于排查。
    """
    u, v = endpoint["u"], endpoint["v"]
    if board_pose is not None:
        source = "boardmap_pose" if pose_source == "boardmap" else "board_pose"
        hole_id, auto, distance, reason = snap_point_to_hole(
            u, v, snap_holes, pitches, options.hole_tolerance,
            options.hole_pitch_fallback)
        if auto is None:
            return None, None, distance, source, None
        if reason != "ok":
            return None, auto, distance, f"{source}_{reason}", auto["id"]
        return hole_id, auto, distance, source, hole_id
    if options.use_keypoints:
        auto, distance = _nearest_hole(holes, u, v)
        return (auto["id"] if auto else None), auto, distance, "yolo_pose_wire_exit", None
    return endpoint.get("gt_hole"), endpoint.get("gt_hole_point"), None, "synthetic_gt_for_demo", None


def _keypoint_hole_point(endpoint, options):
    """孔口的第二估计：框中心关于可见线缆出口的对称点。

    合成标签把孔口放在壳体底端、线缆出口放在顶端中心；透视投影下
    孔口 ≈ 框中心 −（出口 − 框中心）。真实照片里检测框中心常偏向
    线缆侧，因此只在位姿反解失败时用这个估计补孔号。
    """
    if not options.use_keypoints:
        return None
    point = endpoint.get("point")
    if point is not None:
        exit_u, exit_v = float(point[0]), float(point[1])
    elif endpoint.get("exit_u") is not None and endpoint.get("exit_v") is not None:
        exit_u, exit_v = float(endpoint["exit_u"]), float(endpoint["exit_v"])
    else:
        return None
    x0, y0, x1, y1 = endpoint["box"]
    center_u = (float(x0) + float(x1)) / 2.0
    center_v = (float(y0) + float(y1)) / 2.0
    return 2.0 * center_u - exit_u, 2.0 * center_v - exit_v


def hole_for_with_keypoint_fallback(endpoint, board_pose, pose_source, options,
                                    snap_holes, holes, pitches):
    """位姿反解与出口对称点各自估孔号，采用离估计点更近的那个。

    返回 `(hole_id, hole, distance, source, candidate, conflict)`。
    - 两路一致时保留位姿来源。
    - 两路冲突时比较两个估计点到各自孔心的像素距离，采用更近者；
      被放弃的孔号记入 `conflict`，来源带 `_conflict`（采用位姿）或
      `_keypoint`（采用出口对称点）。
    - 可选 review / prefer-pose 策略将未解决的孔号冲突留给复核，并保留两个候选。
    - 默认下位姿反解失败（uncertain/ambiguous）时，出口对称点只要落在
      最近孔的一个孔距内就接管。
    """
    primary = hole_for(endpoint, board_pose, pose_source, options,
                       snap_holes, holes, pitches)
    if board_pose is None:
        return (*primary, None)
    point = _keypoint_hole_point(endpoint, options)
    if point is None:
        return (*primary, None)
    keypoint_hole, keypoint_distance = _nearest_hole(snap_holes or holes, point[0], point[1])
    if keypoint_hole is None:
        return (*primary, None)
    keypoint_id = keypoint_hole["id"]
    block = _block_of(keypoint_hole)
    pitch = pitches.get(block)
    limit = float(getattr(options, "keypoint_tolerance", 1.0))
    if pitch and keypoint_distance > limit * pitch:
        return (*primary, None)

    hole_id, hole, distance, source, candidate = primary
    base_source = source.removesuffix("_uncertain").removesuffix("_ambiguous")
    policy = getattr(options, "hole_conflict_policy", "legacy")
    if policy != "legacy" and candidate is not None and candidate != keypoint_id:
        if policy == "prefer-pose" and hole_id is not None:
            return hole_id, hole, distance, f"{source}_conflict", candidate, keypoint_id
        return None, hole, distance, f"{base_source}_conflict_review", candidate, keypoint_id
    if hole_id is None:
        return keypoint_id, keypoint_hole, keypoint_distance, \
            f"{base_source}_keypoint", keypoint_id, None
    if keypoint_id == hole_id:
        return (*primary, None)
    prefer_keypoint = bool(getattr(options, "prefer_keypoint", False))
    if not prefer_keypoint and distance is not None and float(distance) <= keypoint_distance:
        return hole_id, hole, distance, f"{source}_conflict", candidate, keypoint_id
    conflict = candidate if candidate is not None else hole_id
    return keypoint_id, keypoint_hole, keypoint_distance, \
        f"{base_source}_keypoint", keypoint_id, conflict


def _pitch_for_endpoint(endpoint, holes, pitches, fallback):
    hole_id = endpoint.get("hole_candidate") or endpoint.get("hole")
    block = _block_of({"id": hole_id}) if hole_id else ""
    if pitches.get(block):
        return pitches[block]
    if endpoint.get("u") is not None and endpoint.get("v") is not None:
        nearest, _ = _nearest_hole(holes, endpoint["u"], endpoint["v"])
        if nearest is not None and pitches.get(_block_of(nearest)):
            return pitches[_block_of(nearest)]
    finite = [value for value in pitches.values() if math.isfinite(value) and value > 0]
    return float(np.median(finite)) if finite else fallback


def filter_off_board_endpoints(endpoints, holes, pitches, max_pitch=1.5,
                               fallback_pitch=12.0):
    """丢弃离板面网格超过 `max_pitch` 个孔距的端点检测。

    `hole_distance` 在无板面位姿时仍是到最近孔的距离。真实端点通常落在一个孔距
    内，板外文字、书脊等背景框会落在数倍孔距外。返回 `(保留, 丢弃)`，保留顺序不变。
    """
    kept, rejected = [], []
    for endpoint in endpoints:
        distance = endpoint.get("hole_distance")
        if not holes or distance is None or not math.isfinite(float(distance)):
            kept.append(endpoint)
            continue
        pitch = _pitch_for_endpoint(endpoint, holes, pitches, fallback_pitch)
        ratio = float(distance) / pitch if pitch > 0 else math.inf
        if ratio > max_pitch:
            endpoint["endpoint_reject_reason"] = "off_board"
            endpoint["endpoint_hole_ratio"] = ratio
            rejected.append(endpoint)
        else:
            kept.append(endpoint)
    return kept, rejected


def detect_endpoints(detector: YOLO, image_path: Path, conf: float, imgsz: int, device: str) -> list[dict]:
    result = detector.predict(str(image_path), conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
    if result.keypoints is None:
        return []
    keypoints = result.keypoints.xy.cpu().numpy()
    endpoints = [{"box": box.xyxy[0].cpu().numpy(), "conf": float(box.conf.item()),
                  "exit_u": float(keypoints[index, 0, 0]), "exit_v": float(keypoints[index, 0, 1])}
                 for index, box in enumerate(result.boxes) if int(box.cls.item()) == 0]
    return sorted(endpoints, key=lambda item: item["conf"], reverse=True)


def locate_endpoint_holes(endpoints: list[dict], data: dict,
                          keypoint_fallback: bool = False) -> list[str | None]:
    pose = BoardPose.from_label(data)
    holes = data["holes"]
    pitches = block_pitches(holes)
    options = SimpleNamespace(use_keypoints=True, keypoint_ratio=1.0,
                              hole_tolerance=0.5, hole_pitch_fallback=12.0,
                              keypoint_tolerance=1.0)
    located = []
    for endpoint in endpoints:
        box_u, box_v = np.asarray(endpoint["box"]).reshape(2, 2).mean(axis=0, dtype=np.float64)
        if pose is not None:
            endpoint["u"], endpoint["v"] = (float(value) for value in pose.solve_hole((box_u, box_v)))
        else:
            endpoint["u"] = box_u - options.keypoint_ratio * (endpoint["exit_u"] - box_u)
            endpoint["v"] = box_v - options.keypoint_ratio * (endpoint["exit_v"] - box_v)
        if keypoint_fallback:
            hole_id, _, distance, source, candidate, conflict = \
                hole_for_with_keypoint_fallback(
                    endpoint, pose, "label_gt", options, holes, holes, pitches)
        else:
            hole_id, _, distance, source, candidate = hole_for(
                endpoint, pose, "label_gt", options, holes, holes, pitches)
            conflict = None
        endpoint.update(hole=hole_id, hole_distance=distance, hole_source=source,
                        hole_candidate=candidate, hole_conflict=conflict)
        located.append(hole_id)
    return located
