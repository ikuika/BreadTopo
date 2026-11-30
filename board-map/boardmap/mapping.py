"""照片像素坐标与孔位编号之间的映射：单应/多项式拟合、孔心吸附与电源轨反推。"""

import json
from pathlib import Path

import numpy as np

from .homography import HomographyError, apply_homography, invert_homography, solve_homography
from .profile import BoardProfile

DEFAULT_MAX_MEDIAN_ERROR_PX = 2.0


class MappingError(ValueError):
    """控制点或配置不合法，无法建立映射。"""


def parse_control(item):
    """把 "A1:120.5,88" 或 {"hole","u","v"} 统一成控制点字典。"""
    if isinstance(item, str):
        try:
            hole, coords = item.split(":", 1)
            u, v = coords.split(",", 1)
            return {"hole": hole.strip(), "u": float(u), "v": float(v)}
        except ValueError as exc:
            raise MappingError(f"无法解析控制点 {item!r}，正确格式为 A1:120,88") from exc
    if isinstance(item, dict):
        try:
            return {
                "hole": str(item["hole"]).strip(),
                "u": float(item["u"]),
                "v": float(item["v"]),
            }
        except (KeyError, TypeError, ValueError) as exc:
            raise MappingError(f"控制点缺少 hole/u/v: {item!r}") from exc
    raise MappingError(f"不支持的控制点类型: {type(item).__name__}")


def load_controls(points=(), path=None):
    items = list(points)
    if path:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, list):
            items.extend(data)
        elif isinstance(data, dict) and isinstance(data.get("points"), list):
            items.extend(data["points"])
        else:
            raise MappingError("控制点文件必须是数组或包含 points 数组的对象")
    return [parse_control(item) for item in items]


def _poly_terms(degree):
    return [(i, j) for i in range(degree + 1) for j in range(degree + 1 - i)]


def _poly_design(points, degree, center, span):
    """归一化模板坐标上的多项式基，避免 62^3 量级导致病态。"""
    u = (points[:, 0] - center[0]) / span[0]
    v = (points[:, 1] - center[1]) / span[1]
    return np.stack([u ** i * v ** j for i, j in _poly_terms(degree)], axis=1)


def solve_polynomial(source, target, degree=3, trim=0.02):
    """模板坐标 → 像素坐标的多项式拟合。

    镜头畸变和板体轻微不平会让孔点阵偏离单应性，纯单应拟合只能把误差
    摊到边缘；低阶多项式可以吸收这种平滑形变。参数是全局的（每张图拟
    一次），不做任何按图硬编码的修正。
    """
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if degree < 2:
        raise HomographyError("多项式阶数至少为 2")
    center = (source.min(axis=0) + source.max(axis=0)) / 2.0
    span = (source.max(axis=0) - source.min(axis=0)) / 2.0
    span[span < 1e-9] = 1.0
    design = _poly_design(source, degree, center, span)
    if len(source) < design.shape[1] + 6:
        raise HomographyError(
            f"多项式 {degree} 阶需要至少 {design.shape[1] + 6} 个控制点，收到 {len(source)}"
        )

    keep = np.ones(len(source), dtype=bool)
    coefficients = None
    for _ in range(4):
        coefficients = np.stack(
            [
                np.linalg.lstsq(design[keep], target[keep, 0], rcond=None)[0],
                np.linalg.lstsq(design[keep], target[keep, 1], rcond=None)[0],
            ],
            axis=1,
        )
        residual = np.linalg.norm(design @ coefficients - target, axis=1)
        # 用中位绝对偏差估计噪声尺度：强透视下总有一部分孔点被导线遮挡、
        # 检测偏到相邻孔，固定比例裁剪压不住它们，会把整个曲面拉偏。
        median = float(np.median(residual[keep]))
        sigma = 1.4826 * float(np.median(np.abs(residual[keep] - median)))
        limit = max(1.0, 3.0 * sigma)
        new_keep = residual <= limit
        floor = max(len(source) // 2, design.shape[1] + 6)
        if new_keep.sum() < floor:
            limit = np.quantile(residual, 1.0 - max(trim, 1.0 - floor / len(source)))
            new_keep = residual <= limit
        if new_keep.sum() == keep.sum():
            break
        keep = new_keep
    return {
        "degree": int(degree),
        "center": [float(center[0]), float(center[1])],
        "span": [float(span[0]), float(span[1])],
        "coefficients": coefficients,
    }


def apply_polynomial(mapping, points):
    points = np.asarray(points, dtype=float)
    design = _poly_design(
        points, mapping["degree"], np.array(mapping["center"]), np.array(mapping["span"])
    )
    return design @ mapping["coefficients"]


def _align_monotone(predicted, observed, gap):
    """按顺序对齐两组一维坐标，返回匹配的 (i, j) 下标。

    电源轨的孔距只有约一个模板单位，模型偏差却可能达到同量级，逐个取
    最近孔心会把孔位吸到隔壁孔上。这里强制保持顺序，并允许两侧跳过
    元素（检测漏孔或伪孔），因此不会出现交叉吸附。
    """
    n, m = len(predicted), len(observed)
    inf = float("inf")
    cost = np.full((n + 1, m + 1), inf)
    back = np.zeros((n + 1, m + 1), dtype=np.int8)
    cost[0, 0] = 0.0
    for i in range(n + 1):
        for j in range(m + 1):
            current = cost[i, j]
            if not np.isfinite(current):
                continue
            if i < n and j < m:
                value = current + abs(predicted[i] - observed[j])
                if value < cost[i + 1, j + 1]:
                    cost[i + 1, j + 1] = value
                    back[i + 1, j + 1] = 0
            if i < n and current + gap < cost[i + 1, j]:
                cost[i + 1, j] = current + gap
                back[i + 1, j] = 1
            if j < m and current + gap < cost[i, j + 1]:
                cost[i, j + 1] = current + gap
                back[i, j + 1] = 2
    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        step = back[i, j]
        if step == 0:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif step == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _snap_rail(points, rows, centers):
    """沿电源轨顺序吸附：先拟合轨线，再按顺序配对，避免跨孔误吸。"""
    pts = points[rows]
    centered = pts - pts.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    direction = vt[0]
    if direction[0] < 0:
        direction = -direction
    normal = np.array([-direction[1], direction[0]])
    along = centered @ direction
    spacing = float(np.median(np.diff(np.sort(along))))
    if not np.isfinite(spacing) or spacing <= 0:
        return 0
    relative = centers - pts.mean(axis=0)
    near = (np.abs(relative @ normal) < 0.6 * spacing) & (
        (relative @ direction > along.min() - 0.6 * spacing)
        & (relative @ direction < along.max() + 0.6 * spacing)
    )
    if int(near.sum()) < 5:
        return 0
    order = np.argsort(relative[near] @ direction)
    candidates = np.flatnonzero(near)[order]
    observed = relative[candidates] @ direction
    count = 0
    for i, j in _align_monotone(along, observed, gap=0.8 * spacing):
        if abs(along[i] - observed[j]) > 0.7 * spacing:
            continue
        target = centers[candidates[j]]
        if np.linalg.norm(points[rows[i]] - target) > 1e-6:
            count += 1
        points[rows[i]] = target
    return count


def snap_holes(holes, centers, radius=3.5, profile=None):
    """把每个预测孔位吸附到最近的灰度检测孔心，超出半径的保持模型值。

    要求互为最近邻：孔位 A 选了孔心 B，则 B 也必须选 A。否则两个孔位会
    抢同一个孔心，或吸附到阴影/印刷点造成的伪孔心上，反而把网格拉歪。
    提供 profile 时，电源轨改用顺序约束的吸附：轨孔间距与模型偏差同量级，
    逐个取最近邻会吸到隔壁孔。
    """
    if centers is None or len(centers) == 0:
        return holes, 0
    centers = np.asarray(centers, dtype=float)
    points = np.array([[hole["u"], hole["v"]] for hole in holes], dtype=float)
    delta = points[:, None, :] - centers[None, :, :]
    distances = np.hypot(delta[:, :, 0], delta[:, :, 1])
    nearest_center = distances.argmin(axis=1)
    nearest_hole = distances.argmin(axis=0)
    snapped = 0
    for index, center_index in enumerate(nearest_center):
        if nearest_hole[center_index] != index:
            continue
        if distances[index, center_index] > radius:
            continue
        points[index] = centers[center_index]
        snapped += 1
    if profile is not None:
        for rail in profile.rails:
            rows = [
                index
                for index, hole in enumerate(holes)
                if hole["id"].startswith(rail.id)
                and hole["id"][len(rail.id):].isdigit()
            ]
            if len(rows) < 8:
                continue
            rows.sort(key=lambda index: int(holes[index]["id"][len(rail.id):]))
            snapped += _snap_rail(points, rows, centers)
    output = [
        {**hole, "u": round(float(point[0]), 3), "v": round(float(point[1]), 3)}
        for hole, point in zip(holes, points)
    ]
    return output, snapped


def refine_rails(holes, centers, profile):
    """用已检出的轨孔反推整条电源轨，补齐漏检孔的位置。

    电源轨的孔常与轨槽暗线粘连而被漏检，只剩模型外推值，误差可达一个
    孔距。这里把轨上检出的孔心按顺序配到模板轨孔，用它们拟合“轨孔
    序号 → 像素坐标”的二次曲线，再推回全部 50 个孔。只有锚点足够多、
    且覆盖轨长 60% 以上时才替换，避免在证据不足时乱改。
    """
    if centers is None or len(centers) == 0:
        return holes, 0
    index = profile.hole_index()
    centers = np.asarray(centers, dtype=float)
    points = np.array([[hole["u"], hole["v"]] for hole in holes], dtype=float)
    changed = 0
    for rail in profile.rails:
        rows = [
            row
            for row, hole in enumerate(holes)
            if hole["id"].startswith(rail.id) and hole["id"][len(rail.id):].isdigit()
        ]
        if len(rows) < 8:
            continue
        rows.sort(key=lambda row: int(holes[row]["id"][len(rail.id):]))
        pts = points[rows]
        centered = pts - pts.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        direction = vt[0]
        if direction[0] < 0:
            direction = -direction
        normal = np.array([-direction[1], direction[0]])
        along = centered @ direction
        spacing = float(np.median(np.diff(np.sort(along))))
        if not np.isfinite(spacing) or spacing <= 0:
            continue
        relative = centers - pts.mean(axis=0)
        near = (np.abs(relative @ normal) < 0.6 * spacing) & (
            (relative @ direction > along.min() - 0.6 * spacing)
            & (relative @ direction < along.max() + 0.6 * spacing)
        )
        if int(near.sum()) < 8:
            continue
        candidates = np.flatnonzero(near)[np.argsort(relative[near] @ direction)]
        observed = relative[candidates] @ direction
        anchors = [
            (i, j)
            for i, j in _align_monotone(along, observed, gap=0.8 * spacing)
            if abs(along[i] - observed[j]) < 0.75 * spacing
        ]
        if len(anchors) < 8:
            continue
        template = np.array(
            [index[holes[row]["id"]].as_tuple()[0] for row in rows], dtype=float
        )
        anchor_t = template[[i for i, _ in anchors]]
        if anchor_t.max() - anchor_t.min() < 0.6 * (template.max() - template.min()):
            continue
        anchor_xy = centers[candidates[[j for _, j in anchors]]]
        keep = np.ones(len(anchor_t), dtype=bool)
        for _ in range(2):
            coef_u = np.polyfit(anchor_t[keep], anchor_xy[keep, 0], 2)
            coef_v = np.polyfit(anchor_t[keep], anchor_xy[keep, 1], 2)
            residual = np.hypot(
                anchor_xy[:, 0] - np.polyval(coef_u, anchor_t),
                anchor_xy[:, 1] - np.polyval(coef_v, anchor_t),
            )
            updated = residual < 1.0
            if updated.sum() < 6 or np.array_equal(updated, keep):
                break
            keep = updated
        predicted = np.stack(
            [np.polyval(coef_u, template), np.polyval(coef_v, template)], axis=1
        )
        for position, row in zip(predicted, rows):
            # 已经落在检出孔心上的轨孔保持不动，只补没检出的那些。
            current = points[row]
            if np.hypot(centers[:, 0] - current[0], centers[:, 1] - current[1]).min() <= 0.6:
                continue
            distances = np.hypot(centers[:, 0] - position[0], centers[:, 1] - position[1])
            closest = distances.argmin()
            if distances[closest] <= 0.5:
                position = centers[closest]
            changed += 1
            points[row] = position
    output = [
        {**hole, "u": round(float(point[0]), 3), "v": round(float(point[1]), 3)}
        for hole, point in zip(holes, points)
    ]
    return output, changed


def build_hole_map(profile, controls, image=None, max_median_error_px=None, degree=1):
    """根据控制点求解映射，输出全部孔位的像素坐标。

    degree=1 为单应性（默认，人工控制点用）；degree>=2 为多项式曲面，
    用于自动模式下的大量检测孔点。
    """
    if max_median_error_px is None:
        max_median_error_px = DEFAULT_MAX_MEDIAN_ERROR_PX

    index = profile.hole_index()
    if len(controls) < 4:
        raise MappingError(f"至少需要 4 个控制点，收到 {len(controls)}")

    holes = []
    used = set()
    for control in controls:
        hole_id = control["hole"]
        if hole_id in used:
            raise MappingError(f"控制点孔位重复: {hole_id}")
        used.add(hole_id)
        position = index.get(hole_id)
        if position is None:
            raise MappingError(f"控制点孔位不在板型 {profile.name} 中: {hole_id}")
        holes.append(position)

    source = np.array([hole.as_tuple() for hole in holes])
    target = np.array([(control["u"], control["v"]) for control in controls])

    degree = int(degree)
    profile_points = np.array([hole.as_tuple() for hole in profile.holes()], dtype=float)
    model_json = {}
    try:
        if degree <= 1:
            homography = solve_homography(source, target)
            pixel_points = apply_homography(homography, profile_points)
            control_pixels = apply_homography(homography, source)
            model_json = {
                "homography": [[round(float(value), 9) for value in row] for row in homography],
                "inverse_homography": [
                    [round(float(value), 9) for value in row]
                    for row in invert_homography(homography)
                ],
            }
        else:
            polynomial = solve_polynomial(source, target, degree)
            pixel_points = apply_polynomial(polynomial, profile_points)
            control_pixels = apply_polynomial(polynomial, source)
            model_json = {
                "mapping": {
                    "type": "polynomial",
                    "degree": polynomial["degree"],
                    "center": [round(value, 6) for value in polynomial["center"]],
                    "span": [round(value, 6) for value in polynomial["span"]],
                    "coefficients": [
                        [round(float(value), 9) for value in row]
                        for row in polynomial["coefficients"]
                    ],
                }
            }
    except HomographyError as exc:
        raise MappingError(str(exc)) from exc

    errors = np.linalg.norm(control_pixels - target, axis=1)
    median_error = float(np.median(errors))
    max_error = float(errors.max())

    diagnostics = []
    if median_error > max_median_error_px:
        diagnostics.append(
            {
                "level": "warning",
                "code": "HIGH_REPROJECTION_ERROR",
                "message": (
                    f"控制点重投影误差中位数 {median_error:.2f}px 超过阈值 "
                    f"{max_median_error_px:.2f}px，板型参数或控制点可能有误"
                ),
            }
        )

    inside_ratio = None
    if image and image.get("width") and image.get("height"):
        width, height = float(image["width"]), float(image["height"])
        inside = (
            (pixel_points[:, 0] >= 0)
            & (pixel_points[:, 0] <= width)
            & (pixel_points[:, 1] >= 0)
            & (pixel_points[:, 1] <= height)
        )
        inside_ratio = float(inside.mean())
        if inside_ratio < 1.0:
            diagnostics.append(
                {
                    "level": "warning",
                    "code": "HOLES_OUTSIDE_IMAGE",
                    "message": (
                        f"{int((~inside).sum())} 个孔位投影到图像之外"
                        f"（图内比例 {inside_ratio:.3f}），请检查控制点顺序与拍摄范围"
                    ),
                }
            )

    profile_holes = profile.holes()
    output_holes = [
        {
            "id": hole.id,
            "u": round(float(point[0]), 3),
            "v": round(float(point[1]), 3),
        }
        for hole, point in zip(profile_holes, pixel_points)
    ]

    stats = {
        "control_points": len(controls),
        "reprojection_error_median_px": round(median_error, 3),
        "reprojection_error_max_px": round(max_error, 3),
        "holes": len(output_holes),
    }
    if inside_ratio is not None:
        stats["holes_inside_image_ratio"] = round(inside_ratio, 4)

    return {
        "image": image or {},
        "board": profile.to_dict(),
        **model_json,
        "holes": output_holes,
        "stats": stats,
        "diagnostics": diagnostics,
    }
