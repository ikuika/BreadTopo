"""YOLO labels for jumper wires and wire endpoints."""

import math
from pathlib import Path

import cv2
import numpy as np

from vision.frozen_data import jumper_instances as instances

from .common import MIN_SEG_AREA, normalized_box, read_gray

ENDPOINT_IDS = (2, 3)
ENDPOINT_PAD = 2
WIRE_PAD = 2
# 15×15 closing reconnects thin fragments before extracting the contour.
SEG_CLOSE_KERNEL = 15


def _box_from_mask(mask: np.ndarray, ids: tuple[int, ...], pad: int, width: int, height: int):
    selected = np.isin(mask, ids)
    ys, xs = np.nonzero(selected)
    if xs.size == 0:
        return None
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(width - 1, int(xs.max()) + pad)
    y1 = min(height - 1, int(ys.max()) + pad)
    return x0, y0, x1, y1


def bridge_mask(binary: np.ndarray, centerline: list[dict]) -> np.ndarray:
    """沿完整中心线画管，与可见掩膜取并集，补出被遮挡的线段。"""
    if int(binary.sum()) == 0 or not centerline:
        return binary
    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    values = distance[distance > 0]
    thickness = int(round(2.0 * float(np.median(values)))) if values.size else 5
    thickness = max(3, min(9, thickness))
    height, width = binary.shape
    points = []
    for point in centerline:
        if "u" not in point or "v" not in point:
            continue
        x = min(max(int(round(point["u"])), 0), width - 1)
        y = min(max(int(round(point["v"])), 0), height - 1)
        points.append((x, y))
    if len(points) < 2:
        return binary
    tube = np.zeros_like(binary)
    for first, second in zip(points, points[1:]):
        cv2.line(tube, first, second, 1, thickness, cv2.LINE_8)
    for point in points:
        cv2.circle(tube, point, thickness // 2, 1, -1)
    return np.maximum(binary, tube)


def largest_polygon(mask: np.ndarray, width: int, height: int, epsilon: float):
    binary = (mask > 0).astype(np.uint8) * 255
    # 闭运算连接细线在抗锯齿/遮挡下产生的短缺口，避免把一根线拆成多个实例。
    kernel = np.ones((SEG_CLOSE_KERNEL, SEG_CLOSE_KERNEL), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < MIN_SEG_AREA:
        return None
    contour = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
    if len(contour) < 3:
        return None
    points = []
    for x, y in contour:
        points.append(f"{min(max(x / width, 0.0), 1.0):.6f} {min(max(y / height, 0.0), 1.0):.6f}")
    return " ".join(points)


def detect_lines(
    instances: list[dict], src: Path, width: int, height: int,
) -> list[str]:
    lines = []
    for instance in instances:
        part_mask = read_gray(src / instance["part_mask"])
        for part_id in ENDPOINT_IDS:
            if int((part_mask == part_id).sum()) < 10:
                continue
            endpoint_box = _box_from_mask(part_mask, (part_id,), ENDPOINT_PAD, width, height)
            if endpoint_box:
                lines.append("0 " + normalized_box(endpoint_box, width, height))
        box = instance.get("visible_bbox_xywh")
        if not box:
            continue
        x, y, w, h = box
        wire_box = (
            max(0, int(x) - WIRE_PAD),
            max(0, int(y) - WIRE_PAD),
            min(width - 1, int(x + w) + WIRE_PAD),
            min(height - 1, int(y + h) + WIRE_PAD),
        )
        lines.append("1 " + normalized_box(wire_box, width, height))
    return lines


def pose_lines(instances: list[dict], src: Path, width: int, height: int) -> list[str]:
    lines = []
    for instance in instances:
        part_mask = read_gray(src / instance["part_mask"])
        for part_id in ENDPOINT_IDS:
            if int((part_mask == part_id).sum()) < 10:
                continue
            endpoint_box = _box_from_mask(part_mask, (part_id,), ENDPOINT_PAD, width, height)
            if not endpoint_box:
                continue
            ys, xs = np.nonzero(part_mask == part_id)
            cx = float((xs.min() + xs.max()) / 2)
            cy = float((ys.min() + ys.max()) / 2)
            # 两个壳体相距较远，用最近端点即可稳定关联。
            endpoint = min(
                instance["endpoints"],
                key=lambda item: math.hypot(
                    item["housing_base"]["u"] - cx,
                    item["housing_base"]["v"] - cy,
                ),
            )
            # 孔口被壳体挡住，关键点改用可见的线缆出口；
            # 推理时用壳体中心与出口的连线反推孔口。
            exit_point = endpoint["wire_exit"]
            lines.append(
                "0 "
                + normalized_box(endpoint_box, width, height)
                + f" {exit_point['u'] / width:.6f} {exit_point['v'] / height:.6f} 2"
            )
    return lines


def segment_lines(
    instances: list[dict],
    src: Path,
    width: int,
    height: int,
    bridge: bool,
    epsilon: float,
) -> list[str]:
    lines = []
    for instance in instances:
        mask = read_gray(src / instance["mask"])
        if bridge:
            mask = bridge_mask((mask > 0).astype(np.uint8), instance.get("centerline") or [])
        polygon = largest_polygon(mask, width, height, epsilon)
        if polygon:
            lines.append("0 " + polygon)
    return lines
