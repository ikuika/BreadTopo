"""传统视觉检测：面包板外框四边形与孔心位置。

仅在自动模式下需要 OpenCV；人工控制点模式不依赖本模块。
"""

import cv2
import numpy as np

from .mapping import MappingError

WORK_MAX_SIDE = 1024
WARP_WIDTH = 800
WARP_HEIGHT = 400
# 候选门限（面积≤45px²、边长≤10px、阈值窗口 15px）有效的孔距上限，
# 以及降采样检测的目标孔距。两者来自实拍尺度扫描：孔距 8.8–13.5px 时
# 检测与晶格配准稳定，14.8px 起真孔开始被门限丢弃。
_MAX_DETECT_PITCH = 14.0
_TARGET_PITCH = 11.0


class DetectionError(MappingError):
    """未能检测到板或方向不可信。"""


def load_image(path):
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise DetectionError(f"无法读取图像: {path}")
    return image


def detect_board_quad(image):
    """检测板外框四边形，返回 {"quad", "area_ratio", "method"}。

    quad 顺序为左上、右上、右下、左下（相对工作图坐标）。
    """
    work, scale = _resize(image)
    height, width = work.shape[:2]
    mask = _board_mask(work)

    found = _largest_quad(mask, width, height)
    method = "contour"
    rail_rect = None
    if found is None:
        found = _rail_fallback(work, width, height)
        method = "rails"
        rail_rect = found[2] if found is not None else None
    if found is None:
        raise DetectionError("未能检测到面包板外框")

    quad, area_ratio = found[0], found[1]
    return {
        "quad": quad / scale,
        "area_ratio": float(area_ratio),
        "method": method,
        "rail_rect": None
        if rail_rect is None
        else (
            (float(rail_rect[0][0]) / scale, float(rail_rect[0][1]) / scale),
            (float(rail_rect[1][0]) / scale, float(rail_rect[1][1]) / scale),
            float(rail_rect[2]),
        ),
    }


def detect_hole_centroids(image):
    """检测板上暗色小孔的中心，返回原图坐标。

    候选块的尺寸门限是绝对像素，只在孔距约 14px 以内有效；高分辨率照片的
    孔径会超出门限，真孔全部被丢弃。因此先在缩略图上估计孔距：孔距足够小
    时按原分辨率检测保留亚像素精度，否则把整图缩到孔距约 11px 的工作尺度
    再检测，最后把孔心映射回原图坐标。
    """
    work, scale = _resize(image)
    centers = _hole_centers(work)
    if scale >= 1.0:
        return centers
    pitch = _nearest_pitch(centers)
    if pitch <= 0:
        return _hole_centers(image)
    pitch_full = pitch / scale
    if pitch_full <= _MAX_DETECT_PITCH:
        return _hole_centers(image)
    target = _TARGET_PITCH / pitch_full
    if target >= scale:
        return centers / scale
    height, width = image.shape[:2]
    resized = cv2.resize(
        image,
        (max(1, int(round(width * target))), max(1, int(round(height * target)))),
        interpolation=cv2.INTER_AREA,
    )
    return _hole_centers(resized) / target


def _nearest_pitch(centers):
    """最近邻距离中位数，作为孔距估计；点太少时返回 0。"""
    centers = np.asarray(centers, dtype=float)
    if len(centers) < 2:
        return 0.0
    if len(centers) > 4000:
        centers = centers[:: len(centers) // 4000 + 1]
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    return float(np.median(distances.min(axis=1)))


def _hole_centers(image):
    """固定工作尺度下的孔心检测。

    板面印刷的数字/符号同样是暗色，笔画会被阈值分割成小块，尺寸常常接近
    孔径，并且会和紧邻的孔粘连成更大的块，把质心拉向印刷位置。同一张照片
    里真实孔的尺寸高度一致，因此先按候选块尺寸的中位数估计孔径，再丢弃
    明显偏大的候选（粘连块、成段笔画），保留圆孔。孔径过滤相对中位数计算；
    候选门限与阈值窗口是绝对像素，调用方须保证孔距在 _MAX_DETECT_PITCH 内。
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    binary = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 8
    )
    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    candidates = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not 1.5 <= area <= 45.0:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        if width > 10 or height > 10:
            continue
        candidates.append((x, y, width, height))
    if not candidates:
        return np.empty((0, 2), dtype=float)
    hole_size = float(np.median([max(item[2], item[3]) for item in candidates]))
    max_side = 1.5 * hole_size
    max_asym = max(2.0, 0.5 * hole_size)

    centers = []
    for x, y, width, height in candidates:
        if max(width, height) > max_side or abs(width - height) > max_asym:
            continue
        box = binary[y:y + height + 1, x:x + width + 1]
        ys, xs = np.nonzero(box)
        if len(xs) == 0:
            centers.append((x + (width - 1) / 2.0, y + (height - 1) / 2.0))
            continue
        # 用阈值掩膜的质心代替外接矩形中心：外接矩形中心固定偏右下 0.5px，
        # 且无法反映孔洞形状；质心是亚像素的，也不会受单个亮斑影响。
        cx = x + float(xs.mean())
        cy = y + float(ys.mean())
        # 极端情况下轮廓可能混入细线，限制偏移不超过 1px
        cx = float(np.clip(cx, x + (width - 1) / 2.0 - 1.0, x + (width - 1) / 2.0 + 1.0))
        cy = float(np.clip(cy, y + (height - 1) / 2.0 - 1.0, y + (height - 1) / 2.0 + 1.0))
        centers.append((cx, cy))
    return np.asarray(centers, dtype=float).reshape(-1, 2)


def points_in_quad(points, quad):
    """判断点是否落在板的外框四边形内，用于过滤投影到板外的孔位。"""
    polygon = np.asarray(quad, dtype=np.float32)
    return np.array(
        [
            cv2.pointPolygonTest(polygon, (float(point[0]), float(point[1])), False) >= 0
            for point in points
        ]
    )


def ensure_long_horizontal(quad):
    """重排角点，使板的长边对应图像的 x 方向（列方向）。"""
    quad = np.asarray(quad, dtype=float)
    top_edge = float(np.linalg.norm(quad[1] - quad[0]))
    side_edge = float(np.linalg.norm(quad[3] - quad[0]))
    if side_edge > top_edge:
        return quad[[3, 0, 1, 2]]
    return quad


def _resize(image, max_side=WORK_MAX_SIDE):
    height, width = image.shape[:2]
    scale = min(1.0, max_side / max(height, width))
    if scale >= 1.0:
        return image, 1.0
    resized = cv2.resize(
        image, (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _board_mask(image):
    """低饱和、较高亮度的区域视为板体，再闭运算填补孔洞。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 80), (180, 80, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)


def _largest_quad(mask, width, height):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    total_area = float(width * height)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:5]:
        area = cv2.contourArea(contour)
        if area < 0.05 * total_area:
            break
        if area > 0.92 * total_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_quad(approx.reshape(4, 2)), area / total_area
    return None


def _rail_fallback(image, width, height):
    """轮廓法失败时，用蓝色电源轨的最小外接矩形（红色噪声较多，仅作兜底）。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    blue_mask = _blue_mask(hsv)
    points = cv2.findNonZero(blue_mask)
    if points is None or len(points) < 200:
        points = cv2.findNonZero(_red_mask(hsv) | blue_mask)
    if points is None or len(points) < 200:
        return None
    rect = cv2.minAreaRect(points)
    if rect[1][0] < 20 or rect[1][1] < 10:
        return None
    box = cv2.boxPoints(rect)
    center = box.mean(axis=0)
    box = (box - center) * 1.05 + center
    quad = order_quad(box)
    area_ratio = cv2.contourArea(quad.astype(np.float32)) / float(width * height)
    return quad, area_ratio, rect


def order_quad(points):
    points = np.asarray(points, dtype=float)
    center = points.mean(axis=0)
    angles = np.arctan2(points[:, 1] - center[1], points[:, 0] - center[0])
    ordered = points[np.argsort(angles)]
    start = int(np.argmin(ordered.sum(axis=1)))
    return np.roll(ordered, -start, axis=0)


def _red_mask(hsv):
    lower = cv2.inRange(hsv, (0, 80, 50), (10, 255, 255))
    upper = cv2.inRange(hsv, (170, 80, 50), (180, 255, 255))
    return lower | upper


def _blue_mask(hsv):
    return cv2.inRange(hsv, (95, 80, 50), (135, 255, 255))
