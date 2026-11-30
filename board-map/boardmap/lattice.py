"""孔阵列直接配准：不依赖板面颜色，只用孔心拟合模板晶格。

流程：
1. 用最近邻距离估计孔距，并剔除没有足够近邻的孤立孔心；
2. 由相邻孔心的差分向量投票出两条晶格轴，建立“整数格坐标”；
3. 迭代用格坐标与像素坐标拟合单应，把孔心稳定地索引到整数行列；
4. 只用残差很小的高置信点统计行/列占用：端子行是 5+2 空+5 的断档结构，
   端子列是连续的 63 列，据此确定绝对相位；
5. 固定 A 端在左、y 轴向下（图像右手系）消解 180° 与镜像歧义；
6. 用模板孔位做最后一轮最近邻吸附，得到模板 -> 像素的单应。

颜色、板框和背景都不参与配准，因此木板、灰板、白板的差异不会影响结果。
"""

from __future__ import annotations

import cv2
import numpy as np

from .homography import apply_homography, invert_homography

# 孔心到整数格点的最大残差（单位：孔距）。初值，迭代后收紧到 _CORE_RESIDUAL。
_KEEP_RESIDUAL = 0.42
_CORE_RESIDUAL = 0.20
_FIT_RESIDUAL_PX = 1.5


def _fit_threshold(pitch):
    """RANSAC 重投影门限（像素）：随孔距缩放，小图上保持历史标定值。"""
    return max(_FIT_RESIDUAL_PX, 0.12 * pitch)


def _neighbor_vectors(points, pitch):
    """返回所有长度接近一个孔距的差分向量（含方向，两个方向都保留）。"""
    diff = points[:, None, :] - points[None, :, :]
    distance = np.linalg.norm(diff, axis=2)
    np.fill_diagonal(distance, np.inf)
    near = np.argwhere(distance < 1.45 * pitch)
    vectors = diff[near[:, 0], near[:, 1]]
    length = np.linalg.norm(vectors, axis=1)
    keep = (length > 0.6 * pitch) & (length < 1.3 * pitch)
    return vectors[keep]


def _robust_centers(centers, radius=1.45):
    """估计孔距并保留有近邻的孔心。孤立点来自丝印、纹理或噪声。

    透视很强时同一个孔距在图像不同位置可能相差一倍以上（近端 12px、远端
    5px），固定半径会误删拉伸区的真实孔，所以调用方会再用更宽的半径重试；
    离群伪孔由后续的整数格 RANSAC 剔除。
    """
    centers = np.asarray(centers, dtype=float)
    if len(centers) < 50:
        return centers, 0.0
    distances = np.linalg.norm(centers[:, None] - centers[None], axis=2)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    pitch = float(np.median(nearest))
    if pitch <= 0:
        return centers, 0.0
    counts = (distances < radius * pitch).sum(axis=1)
    return centers[counts >= 2], pitch


def _axis_vectors(vectors, angle):
    """取与指定方向夹角小于 12° 的向量，投影到该方向后取中位长度。"""
    delta = np.abs(((np.arctan2(vectors[:, 1], vectors[:, 0]) % np.pi) - angle + np.pi / 2) % np.pi - np.pi / 2)
    selected = vectors[delta < np.radians(12)]
    if len(selected) < 20:
        return None
    rotation = np.array(
        [[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]]
    )
    local = selected @ rotation.T
    return rotation.T @ np.array([np.median(np.abs(local[:, 0])), 0.0])


def _estimate_basis(points, pitch):
    """用相邻孔心的方向直方图估计两条晶格轴。"""
    vectors = _neighbor_vectors(points, pitch)
    if len(vectors) < 40:
        return None
    angles = np.arctan2(vectors[:, 1], vectors[:, 0]) % np.pi
    histogram, edges = np.histogram(angles, bins=72, range=(0.0, np.pi))
    first = (edges[histogram.argmax()] + edges[histogram.argmax() + 1]) / 2.0
    axis_a = _axis_vectors(vectors, first)
    if axis_a is None:
        return None
    # 第二条轴与第一条相差至少 50°，避免把对角线也当作晶格轴。
    reduce = np.abs(((angles - first + np.pi / 2) % np.pi) - np.pi / 2)
    remaining = angles[reduce > np.radians(50)]
    if len(remaining) < 40:
        return None
    histogram, edges = np.histogram(remaining, bins=72, range=(0.0, np.pi))
    second = (edges[histogram.argmax()] + edges[histogram.argmax() + 1]) / 2.0
    axis_b = _axis_vectors(vectors, second)
    if axis_b is None:
        return None
    return axis_a, axis_b


def _refine_lattice(points, axis_a, axis_b, pitch):
    """迭代拟合“整数格坐标 -> 像素”的单应，返回 (H, 整数坐标, 残差)。"""
    matrix = np.eye(3)
    matrix[:2, :2] = np.column_stack([axis_a, axis_b])
    matrix[:2, 2] = points.mean(axis=0)
    for _ in range(10):
        projected = apply_homography(invert_homography(matrix), points)
        index = np.round(projected)
        residual = np.linalg.norm(projected - index, axis=1)
        keep = residual < _KEEP_RESIDUAL
        # 透视较强时初值只有中心区能对上，但几十个点就足以把单应拉正。
        if keep.sum() < 50:
            return None
        refined, _ = cv2.findHomography(index[keep], points[keep], cv2.RANSAC, _fit_threshold(pitch))
        if refined is None:
            return None
        matrix = refined
    projected = apply_homography(invert_homography(matrix), points)
    index = np.round(projected)
    residual = np.linalg.norm(projected - index, axis=1)
    return matrix, index, residual


def _row_phase(row_count):
    """找端子行 5 + 空 2 + 5 的起始行，要求槽内两行几乎没有孔。"""
    if not row_count:
        return None
    low, high = min(row_count), max(row_count)
    best = None
    for start in range(low - 2, high - 9):
        block = sum(
            row_count.get(row, 0)
            for row in list(range(start, start + 5)) + list(range(start + 7, start + 12))
        )
        gap = row_count.get(start + 5, 0) + row_count.get(start + 6, 0)
        score = block - 2.0 * gap
        if best is None or score > best[0]:
            best = (score, start)
    return None if best is None or best[0] <= 0 else best[1]


def _column_phase(column_score, count):
    """在整数列上滑窗，找支持度最高的连续 count 列。"""
    if not column_score:
        return None
    low, high = min(column_score), max(column_score)
    if high - low + 1 < count:
        return None
    totals = []
    for start in range(low, high - count + 2):
        totals.append(
            (sum(column_score.get(col, 0.0) for col in range(start, start + count)), start)
        )
    totals.sort(reverse=True)
    return totals


def _rail_phase(
    projected,
    inlier,
    column_axis,
    row_axis,
    anchor_column,
    anchor_row,
    sign_x,
    sign_y,
    profile,
):
    """用电源轨的绝对 x 跨度修正整体列相位。

    轨孔在模板中的 x 为 1.73..59.73，且每 5 孔留 2 孔空档：平移 6 列时
    大部分孔仍能重合，因此不能用残差中位数，只能看“落在轨位上的比例”，
    并对较大的平移量加轻微惩罚。返回模板 x 的整体平移量（整数列）。
    """
    rail_ids = tuple(rail.id for rail in profile.rails)
    rail_points = [
        hole for hole in profile.holes() if hole.id.startswith(rail_ids)
    ]
    if len(rail_points) < 20:
        return None
    rail_x = np.array(sorted({hole.x for hole in rail_points}))
    rail_y = np.array(sorted({hole.y for hole in rail_points}))
    row_local = sign_y * (projected[:, row_axis] - anchor_row)
    near = inlier & np.any(np.abs(row_local[:, None] - rail_y[None, :]) < 0.6, axis=1)
    if near.sum() < 20:
        return None
    values = sign_x * (projected[near, column_axis] - anchor_column)
    low, high = np.percentile(values, [2.0, 98.0])
    best = None
    for shift in range(-12, 13):
        distance = np.abs((values + shift)[:, None] - rail_x[None, :]).min(axis=1)
        cover = float((distance < 0.45).mean())
        # 覆盖率对平移 6 列几乎不敏感（轨孔每 6 列重复一次），必须同时用
        # 观测到的左右端点与模板轨孔跨度对齐；缺几颗端孔时只有一端能对齐，
        # 端点误差之和仍能选出正确平移。
        extent = abs(low + shift - rail_x[0]) + abs(high + shift - rail_x[-1])
        score = cover - 0.05 * extent - 0.002 * abs(shift)
        if best is None or score > best[0]:
            best = (score, shift, cover)
    if best is None or best[2] < 0.6:
        return None
    return int(best[1])


def _box_axes(points, profile):
    """用孔点云最小外接矩形给出另一组初始晶格轴。

    强透视下同一个孔距在图像两端可能相差一倍，按固定半径筛差分向量会漏掉
    拉伸方向的孔；此时外接矩形的长边/短边比例更接近 62 列与 19 行（含电源
    轨）的总跨度，能提供正确的初始尺度。
    """
    rectangle = cv2.minAreaRect(points.astype(np.float32))
    (_, _), (width, height), angle = rectangle
    if width < 4.0 or height < 4.0:
        return None
    if width < height:
        width, height = height, width
        angle += 90.0
    holes = np.array([hole.as_tuple() for hole in profile.holes()], dtype=float)
    span_x = float(np.ptp(holes[:, 0]))
    span_y = float(np.ptp(holes[:, 1]))
    if span_x <= 0 or span_y <= 0:
        return None
    radians = np.radians(angle)
    along = np.array([np.cos(radians), np.sin(radians)])
    across = np.array([-np.sin(radians), np.cos(radians)])
    return along * (width / span_x), across * (height / span_y)


def _align(centers, pitch, profile, min_coverage):
    """在一组已过滤的孔心上完成晶格拟合、定相与单应细化。"""
    neighbor_basis = _estimate_basis(centers, pitch)
    neighbor = None
    if neighbor_basis is not None:
        neighbor = _refine_lattice(centers, neighbor_basis[0], neighbor_basis[1], pitch)
    box_basis = _box_axes(centers, profile)
    box = None
    if box_basis is not None:
        box = _refine_lattice(centers, box_basis[0], box_basis[1], pitch)

    selected = None
    if neighbor is not None:
        selected = neighbor
    if box is not None:
        neighbor_core = 0 if neighbor is None else int((neighbor[2] < _CORE_RESIDUAL).sum())
        box_core = int((box[2] < _CORE_RESIDUAL).sum())
        # 只有外接矩形初值明显更贴合（强透视、拉伸方向孔距翻倍）时才换用，
        # 避免在普通照片上让错误的矩形轴覆盖正确的差分向量轴。
        if neighbor is None or box_core > 1.15 * neighbor_core:
            selected = box
    if selected is None:
        return None, None
    matrix, index, residual = selected
    inlier = residual < _KEEP_RESIDUAL
    core = residual < _CORE_RESIDUAL
    if inlier.sum() < 200 or core.sum() < 150:
        return None, None

    def dense_indices(axis):
        """该轴上孔点足够多的整数格号数量；离群伪点只占孤立的 1 个点。"""
        values = index[core, axis].astype(int)
        _, counts = np.unique(values, return_counts=True)
        return int((counts >= 3).sum())

    # 列方向有 63 个密集格号，行方向只有 10 个端子行加 4 条轨，用密集格号
    # 数量区分两条轴，比用 ptp 稳健：少量伪孔会把 ptp 撑到 80 以上。
    if dense_indices(0) >= dense_indices(1):
        column_axis, row_axis = 0, 1
    else:
        column_axis, row_axis = 1, 0
    if dense_indices(column_axis) < 30:
        return None, None
    # 用拟合后的单应取两条轴在图像中的实际方向（含透视倾斜），而不是初值。
    origin = apply_homography(matrix, [(0.0, 0.0)])[0]
    axis_direction = [
        apply_homography(matrix, [(1.0, 0.0)])[0] - origin,
        apply_homography(matrix, [(0.0, 1.0)])[0] - origin,
    ]
    column_vector = axis_direction[column_axis]
    row_vector = axis_direction[row_axis]

    core_column = index[core, column_axis].astype(int)
    core_row = index[core, row_axis].astype(int)
    row_count = {int(row): int((core_row == row).sum()) for row in np.unique(core_row)}
    first_row = _row_phase(row_count)
    if first_row is None:
        return None, None
    terminal_rows = set(range(first_row, first_row + 5)) | set(
        range(first_row + 7, first_row + 12)
    )

    # 列占用用全部内点统计：真实照片两端常有几列孔被遮挡或过暗，只取高置信
    # 点会让有效范围短于 63 列。权重按残差衰减，板边/导线形成的伪列（残差
    # 接近 0.42）贡献远小于真实孔列。
    projected = apply_homography(invert_homography(matrix), centers)
    inlier_column = index[inlier, column_axis].astype(int)
    inlier_row = index[inlier, row_axis].astype(int)
    keep_terminal = np.isin(inlier_row, list(terminal_rows))
    weight = np.clip(1.0 - residual[inlier] / _KEEP_RESIDUAL, 0.0, 1.0)
    column_count, column_weight = {}, {}
    for column, value, keep in zip(inlier_column, weight, keep_terminal):
        if not keep:
            continue
        column_count[int(column)] = column_count.get(int(column), 0) + 1
        column_weight[int(column)] = column_weight.get(int(column), 0.0) + float(value)

    windows = _column_phase(column_weight, profile.cols)
    if windows:
        first_column = windows[0][1]
    else:
        # 端子孔可能整段缺失，列范围不足 63；先用已检出列的起点做临时相位，
        # 再交给电源轨确定整体平移。没有轨孔证据就无法唯一定相，返回失败。
        first_column = min(column_count)
    support = [
        int(column_count.get(column, 0))
        for column in range(first_column, first_column + profile.cols)
    ]
    dense = sum(1 for value in support if value >= 2)
    if dense < 0.7 * profile.cols:
        return None, None

    # 图像右手系约定：列方向朝右，行方向与列方向构成正定向（A 端在左上）。
    if column_vector[0] >= 0:
        sign_x = 1
        anchor_column = first_column
    else:
        sign_x = -1
        anchor_column = first_column + profile.cols - 1
    # NumPy 2 移除了二维向量的 np.cross，这里直接用标量叉积。
    cross = sign_x * (column_vector[0] * row_vector[1] - column_vector[1] * row_vector[0])
    sign_y = 1 if cross > 0 else -1
    anchor_row = first_row if sign_y > 0 else first_row + 11

    # 端列缺失或窗口得分接近时，占用模式无法区分整体平移；用电源轨的绝对
    # 跨度锚定。轨孔在模板里从 1.73 到 59.73，且每 5 孔留 2 孔空档，
    # 只有平移量为 6 的倍数时才会大部分重合，靠覆盖率和跨度共同排除。
    margin = (
        windows[0][0] - windows[1][0]
        if windows and len(windows) > 1
        else (windows[0][0] if windows else -1.0)
    )
    anchored = False
    if (
        not windows
        or dense < profile.cols
        or support[0] < 2
        or support[-1] < 2
        or margin < 1.0
    ):
        shift = _rail_phase(
            projected,
            inlier,
            column_axis,
            row_axis,
            anchor_column,
            anchor_row,
            sign_x,
            sign_y,
            profile,
        )
        if shift is None:
            if not windows:
                return None, None
        else:
            first_column -= sign_x * shift
            anchor_column -= sign_x * shift
            support = [
                int(column_count.get(column, 0))
                for column in range(first_column, first_column + profile.cols)
            ]
            dense = sum(1 for value in support if value >= 2)
            anchored = True
    if dense < 0.7 * profile.cols:
        return None, None

    source, target = [], []
    for position in np.flatnonzero(inlier):
        column = int(index[position, column_axis])
        row = int(index[position, row_axis])
        if not (
            first_column <= column < first_column + profile.cols
            and row in terminal_rows
        ):
            continue
        source.append((sign_x * (column - anchor_column), sign_y * (row - anchor_row)))
        target.append(centers[position])
    if len(source) < 200:
        return None, None
    matrix, _ = cv2.findHomography(
        np.asarray(source, float), np.asarray(target, float), cv2.RANSAC, _fit_threshold(pitch)
    )
    if matrix is None:
        return None, None

    template = np.array([hole.as_tuple() for hole in profile.holes()], dtype=float)
    for _ in range(3):
        predicted = apply_homography(matrix, template)
        distance = np.linalg.norm(
            predicted[:, None] - centers[None, :], axis=2
        )
        nearest = distance.argmin(axis=1)
        closest = distance.min(axis=1)
        matched = closest < 0.5 * pitch
        if matched.sum() < 400:
            break
        refined, _ = cv2.findHomography(
            template[matched], centers[nearest[matched]], cv2.RANSAC, max(1.0, 0.08 * pitch)
        )
        if refined is None:
            break
        matrix = refined

    predicted = apply_homography(matrix, template)
    distance = np.linalg.norm(predicted[:, None] - centers[None, :], axis=2).min(axis=1)
    coverage = float((distance < 0.5 * pitch).mean())
    if coverage < min_coverage:
        return None, None

    total = float(profile.cols * len(terminal_rows))
    confirmed = (
        coverage >= 0.75
        and dense >= 0.9 * profile.cols
        and (margin >= 1.0 or anchored)
    )
    info = {
        "inlier": float(inlier.mean()),
        "columns": int(sum(1 for value in support if value > 0)),
        "rows": int(len(terminal_rows)),
        "residual": float(np.median(distance)),
        "pitch": pitch,
        "coverage": coverage,
        "column_anchor": {
            "status": "confirmed" if confirmed else "ambiguous",
            "spacing_px": round(float(pitch), 3),
            "margin": round(float(margin), 3),
            "coverage": round(float(sum(support) / total), 4) if total else 0.0,
            "missing_columns": [
                first_column + offset for offset, value in enumerate(support) if value < 2
            ],
            "rejected_peaks": [],
            "column_support": support,
            "end_support": [support[0], support[-1]],
            "global_shift_risk": bool(not anchored and margin < 1.0),
            "alternatives": [
                {"offset": int(start), "score": round(float(score), 2)}
                for score, start in (windows[1:4] if windows else [])
            ],
        },
    }
    return matrix, info


def register(centers, profile, min_coverage: float = 0.55):
    """返回 (模板->像素单应, 诊断信息)；无法可靠配准时返回 (None, None)。

    先用较严的近邻半径，尽量排除丝印/纹理伪孔；若强透视下拉伸区的真实孔
    被误删、导致定相不可靠，再用更宽的半径重试。两次都失败才放弃。
    """
    raw = np.asarray(centers, dtype=float)
    best = None
    for radius in (1.45, 1.9):
        filtered, pitch = _robust_centers(raw, radius)
        if len(filtered) < 200 or pitch <= 0:
            continue
        matrix, info = _align(filtered, pitch, profile, min_coverage)
        if matrix is None:
            continue
        if (
            info["column_anchor"]["status"] == "confirmed"
            and info["coverage"] >= 0.8
        ):
            return matrix, info
        if best is None or info["coverage"] > best[1]["coverage"]:
            best = (matrix, info)
    return (None, None) if best is None else best
