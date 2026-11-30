"""读取列号丝印端标，判断拍摄方向。

标准板两端都印有列号（60、55……5）。数字是空心字形，用自适应阈值和
轮廓层级数"环"比读数字本身稳：有环的是 60/10 这一类，无环的是 5。
左窗口有环、右窗口无环说明 60 印在模板左侧；反过来说明照片从另一端拍。
两端都有环时取离板边更近的一侧，距离相近则不判。只用于方向提示，
不改变孔位几何。
"""

import cv2
import numpy as np

# 环面积/尺寸门限按 1 个孔距 ≈ scale 像素折算，实拍在 scale=24 时稳定。
_SCALE = 24.0
_MIN_RING_HOLE = 4.0


def read_column_end_labels(image, transform, profile, scale=_SCALE):
    """返回 {"status", "left_rings", "right_rings", "left", "right", "scale"}。

    status 取值：
      left60  — 模板左侧端标是双位数（照片方向与模板列号相反）
      right60 — 模板右侧端标是双位数（照片从板另一端拍摄）
      unknown — 丝印被遮挡、模糊或找不到可辨端标，不做判断
    """
    frame = profile.frame
    index = profile.hole_index()
    last_row = profile.terminal_rows[-1]
    anchor = index[f"{last_row}1"]
    x_min, x_max = float(frame[0]), float(frame[2])
    y0 = float(anchor.y) + 0.1
    y1 = float(anchor.y) + 1.4
    if x_max - x_min < 16 or y1 <= y0:
        return _unknown("板框范围不足")
    result = {
        "status": "unknown",
        "left_rings": 0,
        "right_rings": 0,
        "left": {},
        "right": {},
        "scale": float(scale),
    }
    try:
        matrix = np.linalg.inv(np.asarray(transform, dtype=float))
    except (np.linalg.LinAlgError, ValueError, TypeError):
        return _unknown("配准矩阵不可逆", result)
    result["left"] = _window_rings(image, matrix, x_min, x_min + 8.0, y0, y1, scale)
    result["right"] = _window_rings(image, matrix, x_max - 8.0, x_max, y0, y1, scale)
    result["left_rings"] = int(result["left"]["rings"])
    result["right_rings"] = int(result["right"]["rings"])
    if result["left_rings"] and not result["right_rings"]:
        result["status"] = "left60"
    elif result["right_rings"] and not result["left_rings"]:
        result["status"] = "right60"
    elif result["left_rings"] and result["right_rings"]:
        # 列号每 5 列印一次，窗口内缘可能带进相邻的 50/10。真正的端标
        # 离板边更近；两端距离相近才按"都有端标"处理。
        window = int(round(8.0 * scale))
        left_gap = min(box["x"] for box in result["left"]["boxes"])
        right_gap = min(window - (box["x"] + box["w"]) for box in result["right"]["boxes"])
        if left_gap * 1.5 < right_gap:
            result["status"] = "left60"
        elif right_gap * 1.5 < left_gap:
            result["status"] = "right60"
        else:
            result["reason"] = "两端都有环，无法判定"
    else:
        result["reason"] = "两端都无端标"
    return result


def _unknown(reason, base=None):
    result = dict(base or {})
    result.update({"status": "unknown", "left_rings": 0, "right_rings": 0, "left": {}, "right": {}})
    result["reason"] = reason
    return result


def _window_rings(image, inverse, x0, x1, y0, y1, scale):
    width = max(1, int(round((x1 - x0) * scale)))
    height = max(1, int(round((y1 - y0) * scale)))
    shift = np.array(
        [[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale], [0.0, 0.0, 1.0]]
    )
    crop = cv2.warpPerspective(image, shift @ inverse, (width, height))
    if crop.size == 0:
        return {"rings": 0, "boxes": []}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4)).apply(gray)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 8
    )
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
    contours, hierarchy = cv2.findContours(
        binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
    )
    if hierarchy is None:
        return {"rings": 0, "boxes": []}
    boxes = []
    for index, contour in enumerate(contours):
        if hierarchy[0][index][3] != -1:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        area = cv2.contourArea(contour)
        holes = 0
        child = hierarchy[0][index][2]
        while child != -1:
            if cv2.contourArea(contours[child]) >= _MIN_RING_HOLE:
                holes += 1
            child = hierarchy[0][child][0]
        if holes < 1:
            continue
        # 两个数字可能粘成一团（竖排的 60），有多个环时允许更高的外框。
        max_height = 1.6 * scale if holes >= 2 else 1.1 * scale
        if not (0.28 * scale <= h <= max_height):
            continue
        if w < 3 or w > 1.2 * h or area < 20:
            continue
        boxes.append({"x": int(x), "y": int(y), "w": int(w), "h": int(h), "holes": holes})
    if not boxes:
        return {"rings": 0, "boxes": []}
    return {"rings": len(boxes), "boxes": boxes}
