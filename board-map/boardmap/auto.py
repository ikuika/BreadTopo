"""自动对齐：板框 → 列峰/列锚点 → 行模板 → 模板到像素的映射。

方向不由图像推断（板型左右对称、红蓝印刷随机批次相反）：默认 A 端在左，
倒置照片由调用方传 flip=True。输出映射、密集控制点、质量诊断与方向信息。
"""

import cv2
import numpy as np

from .detect import (
    DetectionError,
    _nearest_pitch,
    detect_board_quad,
    detect_hole_centroids,
    ensure_long_horizontal,
    order_quad,
)
from .homography import apply_homography, solve_homography
from .lattice import register as register_lattice
from .mapping import MappingError, apply_polynomial, solve_polynomial
from .quality import assemble_quality


def _orientation(flip, confirmed):
    """保留旧字段；confirmed 只在 --flip 或显式 --confirm-orientation 时为真。"""
    return {
        "flip": bool(flip),
        "confidence": 1.0 if (flip or confirmed) else 0.0,
        "source": "manual",
        "confirmed": bool(flip or confirmed),
        "red_peaks": [],
        "blue_peaks": [],
    }


def auto_controls(image, profile, flip=False, orientation_confirmed=False, outer=None,
                  column_shift=0):
    """返回 {"controls", "quad", "orientation", "detection", "frame_homography"}。

    方向不再根据红蓝电源轨推断：不同批次板子的红蓝印刷可能完全相反，
    颜色不可靠。默认认为 A 端在左；确实倒置拍摄时由调用方传 flip=True，
    正常方向可用 orientation_confirmed=True 显式确认。

    `column_shift` 修正列锚点整体错窗口：正数把模板往板列号增大的方向挪。
    与标注侧的孔号平移同一约定——丝印 A1 被标成 A3 时传 -2。只在 lattice
    路径生效，作用在模板坐标上（沿列方向平移整数个孔距），所以仍然输出
    完整的 63 列，边缘两列靠外推加孔心吸附定位。
    """
    if profile.frame is None:
        raise MappingError("自动模式需要板型配置提供 frame 外框范围")

    if outer is not None:
        # 调用方已给出板壳外框（例如合成渲染的板框），颜色检测可能失败，跳过它。
        quad = np.asarray(outer, dtype=np.float32)
        detection = {
            "method": "provided",
            "quad": quad,
            "area_ratio": abs(cv2.contourArea(quad))
            / float(image.shape[0] * image.shape[1]),
        }
    else:
        try:
            detection = detect_board_quad(image)
        except DetectionError:
            # 导轨检测失败时仍可走颜色外框 + 网格路径。
            detection = {"method": "color", "quad": _board_outer_quad(image)}
    centers = detect_hole_centroids(image)
    detection["hole_candidates"] = int(len(centers))

    # 首选孔阵列配准：只用孔心几何，不依赖板面颜色，木板/灰板/白板都适用。
    lattice_matrix, lattice_info = register_lattice(centers, profile)
    if lattice_matrix is not None:
        transform = lattice_matrix
        if column_shift:
            # 模板 x 加 shift 再走原变换：模板列 c 落到原 c+shift 的位置。
            # 锚点偏右 shift 列时传 -shift，与原孔号平移同一个符号约定。
            offset_x = float(-column_shift) * float(profile.pitch)
            transform = transform @ np.array(
                [
                    [1.0, 0.0, offset_x],
                    [0.0, 1.0, 0.0],
                    [0.0, 0.0, 1.0],
                ]
            )
            detection["column_shift"] = int(column_shift)
        if flip:
            x_min, y_min, x_max, y_max = profile.frame
            rotate = np.array(
                [
                    [-1.0, 0.0, x_min + x_max],
                    [0.0, -1.0, y_min + y_max],
                    [0.0, 0.0, 1.0],
                ]
            )
            transform = transform @ rotate
        dense_controls = None
        detection["method"] = "lattice"
        detection["lattice"] = lattice_info
        detection["column_anchor"] = lattice_info["column_anchor"]
        orientation = _orientation(flip, orientation_confirmed)
        if outer is not None:
            quad = np.asarray(outer, dtype=np.float32)
        else:
            x_min, y_min, x_max, y_max = profile.frame
            quad = apply_homography(
                transform,
                [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
            ).astype(np.float32)
    else:
        grid = _grid_from_projection(image, centers, profile, flip=flip, outer=outer)
        if grid is not None:
            transform, outer_quad, info, dense_controls, orientation = grid
            quad = outer_quad
            detection["method"] = "grid"
            detection.update(info)
            orientation = _orientation(flip, orientation_confirmed)
        else:
            dense_controls = None
            quad, method = _locate_quad(centers, detection, profile)
            detection["method"] = method
            quad = ensure_long_horizontal(quad)
            orientation = _orientation(flip, orientation_confirmed)
            if orientation["flip"]:
                quad = quad[[2, 3, 0, 1]]
            x_min, y_min, x_max, y_max = profile.frame
            frame_local = np.array(
                [[x_min, y_min], [x_max, y_min], [x_max, y_max], [x_min, y_max]],
                dtype=float,
            )
            transform = solve_homography(frame_local, quad)
            pitch = float(np.linalg.norm(quad[1] - quad[0])) / max(profile.cols - 1, 1)
            refined = _refine_alignment(transform, centers, profile, pitch)
            holes_array = np.array([hole.as_tuple() for hole in profile.holes()])
            check_radius = max(2.0, pitch * 0.6)
            if _match_score(apply_homography(refined, holes_array), centers, check_radius) >= _match_score(
                apply_homography(transform, holes_array), centers, check_radius
            ):
                transform = refined

    detection["area_ratio"] = abs(cv2.contourArea(np.asarray(quad, np.float32))) / float(
        image.shape[0] * image.shape[1]
    )
    index = profile.hole_index()
    first_row, last_row = profile.terminal_rows[0], profile.terminal_rows[-1]
    control_ids = [
        f"{first_row}1",
        f"{first_row}{profile.cols}",
        f"{last_row}1",
        f"{last_row}{profile.cols}",
    ]
    pixels = apply_homography(transform, [index[hole_id].as_tuple() for hole_id in control_ids])
    controls = [
        {"hole": hole_id, "u": float(point[0]), "v": float(point[1])}
        for hole_id, point in zip(control_ids, pixels)
    ]
    mapping_degree = _GRID_MAPPING_DEGREE if dense_controls else 1

    # 评分必须反映最终用于出图的模型：密集控制点走多项式，否则只看单应性
    if dense_controls:
        source = np.array([index[control["hole"]].as_tuple() for control in dense_controls])
        target = np.array([[control["u"], control["v"]] for control in dense_controls])
        model = solve_polynomial(source, target, _GRID_MAPPING_DEGREE)
        predicted = apply_polynomial(model, [hole.as_tuple() for hole in profile.holes()])
    else:
        predicted = apply_homography(transform, [hole.as_tuple() for hole in profile.holes()])

    # 固定门限：投影模型的局部相邻端子孔距；覆盖度与编号置信分开输出。
    predicted_by_id = {
        hole.id: (float(point[0]), float(point[1]))
        for hole, point in zip(profile.holes(), predicted)
    }
    grid_info = detection if detection["method"] in ("grid", "lattice") else None
    quality = assemble_quality(
        profile, predicted_by_id, centers, orientation, detection["method"], grid_info
    )

    return {
        "controls": controls,
        "dense_controls": dense_controls,
        "mapping_degree": mapping_degree,
        "quad": quad,
        "orientation": orientation,
        "detection": detection,
        "frame_homography": transform,
        "alignment_score": quality["coverage"]["ratio"],
        "quality": quality,
    }


def _grid_from_projection(image, centers, profile, flip=False, outer=None):
    """板外框校正后，用整列灰度投影定位列线，孔点定位行，再拟合全单应性。"""
    if len(centers) < 200:
        return None
    if outer is None:
        outer = _board_outer_quad(image)
    if outer is None:
        return None
    outer = ensure_long_horizontal(outer)
    long_side = 0.5 * (np.linalg.norm(outer[1] - outer[0]) + np.linalg.norm(outer[2] - outer[3]))
    short_side = 0.5 * (np.linalg.norm(outer[3] - outer[0]) + np.linalg.norm(outer[2] - outer[1]))
    if long_side < 40 or short_side < 10:
        return None

    width = 62 * _GRID_PIXELS_PER_PITCH
    height = int(round(width * short_side / long_side))
    if height < 40:
        return None
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32
    )
    warp = cv2.getPerspectiveTransform(outer.astype(np.float32), target)
    warped = cv2.warpPerspective(image, warp, (width, height))

    warped_points = apply_homography(warp, centers)
    inside = (
        (warped_points[:, 0] > 0)
        & (warped_points[:, 0] < width)
        & (warped_points[:, 1] > 0)
        & (warped_points[:, 1] < height)
    )
    warped_points = warped_points[inside]
    if len(warped_points) < 200:
        return None

    row_fit = _row_geometry(warped_points)
    if row_fit is None:
        return None
    pitch_y, offset_y = row_fit

    # 倒置拍摄（B 端在上）时把校正图再转 180°，保证模板方向与照片一致。
    # 红蓝印刷在不同批次上可能相反，因此方向只能由调用方显式指定。
    if flip:
        rotate = np.array(
            [[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0], [0.0, 0.0, 1.0]]
        )
        warp = rotate @ warp
        warped = cv2.rotate(warped, cv2.ROTATE_180)
        warped_points = apply_homography(rotate, warped_points)
        row_fit = _row_geometry(warped_points)
        if row_fit is None:
            return None
        pitch_y, offset_y = row_fit
    orientation = _orientation(flip, False)

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # 列位置用检出孔心的 x 分布，而不是灰度暗投影：合成图上投影会漏峰/并峰，
    # 63 个等距列可能只出 50 个峰，列索引因此整体错位。
    histogram, _ = np.histogram(warped_points[:, 0], bins=np.arange(0, width + 1))
    peaks = _line_peaks(
        histogram.astype(float), int(0.55 * _GRID_PIXELS_PER_PITCH), 0.18
    )
    lattice = _column_lattice(peaks, profile)
    if lattice is None:
        return None
    # 板边、阴影和印刷线也会在投影里形成暗峰。先按规则间距拟合列格点，
    # 再给候选起始列比较左右端支持与边距；不再假定峰值恰好有 63 个，
    # 缺峰由格点补位，伪峰落在格点外则拒绝，列索引保持模板列号。
    row_template = np.array(_row_values(profile), dtype=float)
    point_darkness = _sample_darkness(gray, warped_points)
    anchor = _choose_column_anchor(
        warped_points,
        lattice,
        profile,
        pitch_y,
        offset_y,
        row_template,
        width,
        point_darkness,
    )
    if anchor is None:
        return None
    columns = anchor["columns"]

    row_positions = pitch_y * row_template + offset_y
    fitted = _grid_from_points(
        warped_points, columns, pitch_y, offset_y, row_template, warp
    )
    if fitted is None:
        transform = _grid_homography(columns, row_positions, profile, warp)
        pairs = None
    else:
        transform, pairs = fitted
    if transform is None:
        return None
    chosen = columns
    score = _grid_score(transform, profile, centers)
    if score < 0.15:
        return None
    info = {
        "grid_score": float(score),
        "warp": (int(width), int(height)),
        "column_first": float(chosen[0]),
        "column_last": float(chosen[-1]),
        "column_anchor": anchor["report"],
        "warp_homography": warp,
    }
    controls = None
    if pairs:
        labels = profile.terminal_rows
        controls = [
            {"hole": f"{labels[row_index]}{col_index + 1}", "u": u, "v": v}
            for col_index, row_index, u, v in pairs
        ]
    return transform, outer, info, controls, orientation


def _row_geometry(points):
    """拟合行距与首行偏移，失败返回 None。"""
    pitch = _autocorr_pitch(points[:, 1], 10, 40)
    if pitch is None:
        return None
    return _fit_row_lines(points[:, 1], pitch)


def _column_lattice(peaks, profile):
    """按相邻间距给投影暗峰编号，保留真实峰位置并允许缺峰。

    透视校正是把板壳外框而不是孔阵坐标映射成矩形，所以校正图里的列距
    沿板长并不恒定（07 实测 21.5–24.9px）。用单一间距拟合相位会累计
    漂移，把真实列峰当成伪峰、让列号整体错位，因此这里不拟合相位：
    相邻峰差按本地中位列距量化为若干步，真实列依次得到整数编号，
    缺峰处留空号，由列锚点用邻近列距补位。夹在两个半间距之间的峰
    与左右邻峰都不足一个孔距，才视为伪峰。
    """
    peaks = np.asarray(peaks, dtype=float)
    if len(peaks) < max(20, profile.cols // 2):
        return None
    diffs = np.diff(peaks)
    diffs = diffs[diffs > 2.0]
    if len(diffs) == 0:
        return None
    spacing = float(np.median(diffs))
    if spacing < 4.0:
        return None

    rejected = []
    keep = [0]
    for index in range(1, len(peaks) - 1):
        left = float(peaks[index] - peaks[index - 1])
        right = float(peaks[index + 1] - peaks[index])
        if left < 0.6 * spacing and right < 0.6 * spacing:
            rejected.append(round(float(peaks[index]), 2))
            continue
        keep.append(index)
    keep.append(len(peaks) - 1)
    kept = peaks[np.asarray(keep, dtype=int)]
    if len(kept) < max(20, 0.5 * profile.cols):
        return None
    if float(kept[-1] - kept[0]) < 0.6 * (profile.cols - 1) * spacing:
        return None

    steps = np.clip(np.rint(np.diff(kept) / spacing).astype(int), 1, 3)
    indices = np.concatenate([[0], np.cumsum(steps)])
    positions = {int(index): float(x) for index, x in zip(indices, kept)}
    return {
        "spacing": spacing,
        "positions": positions,
        "index_min": int(indices.min()),
        "index_max": int(indices.max()),
        "rejected_peaks": rejected,
        "span": float(kept[-1] - kept[0]),
    }


def _lattice_columns(lattice, start, count):
    """按列号取真实峰位置；空号插值，端部按本地列距线性外推。

    端部必须外推而不是复制边界峰：复制会让错一列的窗口也拿到满额行支持，
    两种解释的得分变得几乎相同，列锚点就无法给出确定结论。
    """
    indices = np.arange(start, start + count, dtype=int)
    values = np.array(
        [lattice["positions"].get(int(index), np.nan) for index in indices], dtype=float
    )
    known = np.isfinite(values)
    if not known.any():
        return None
    known_index = indices[known]
    known_value = values[known]
    if len(known_index) == 1:
        return known_value[0] + (indices - known_index[0]) * lattice["spacing"]
    columns = np.interp(indices, known_index, known_value)
    left_slope = (known_value[1] - known_value[0]) / (known_index[1] - known_index[0])
    right_slope = (known_value[-1] - known_value[-2]) / (known_index[-1] - known_index[-2])
    low = indices < known_index[0]
    high = indices > known_index[-1]
    columns[low] = known_value[0] + (indices[low] - known_index[0]) * left_slope
    columns[high] = known_value[-1] + (indices[high] - known_index[-1]) * right_slope
    return columns


def _choose_column_anchor(
    points, lattice, profile, pitch, offset, rows, width, darkness=None
):
    """比较竞争起始列，输出列号锚点状态；不把中心沟槽当列锚点。

    候选列沿真实列峰生成（缺峰处插值、端部外推），再用每列的行支持度、
    左右端支持、是否越出校正图和左右留白是否对称打分。孔阵在板壳内左右
    对称，错一列的窗口必然一头多一个孔距、另一头少一个，这一项能把被板端
    印刷字母顶上去的错误候选压回去。错一列的候选若仍完整落在孔区内，
    还要比较争议列的暗度：板端印的字母虽然也排在 10 行上，但比通孔浅，
    可以据此排除。最佳与次佳的差距过小、端列无支持或列超出校正图时
    标为 ambiguous。
    """
    spacing = lattice["spacing"]
    count = profile.cols
    row_count = max(len(rows), 1)
    # 峰可能多于 63 个（板边、阴影）：枚举所有可能把 63 列放进峰序列的起始
    # 列，而不是只围绕最小峰号取 ±2；真实峰位置本身已由 lattice 保留。
    extra = max(0, len(lattice["positions"]) - count)
    # 板端印刷、边缘暗线会在首列之前形成额外暗峰。只从 index_min-2 起枚举
    # 会把真实起始列排除在候选之外（合成图上首列前常有 4–6 个伪峰），
    # 这里放宽左侧范围，由覆盖率/越界/端支持继续筛选。
    starts = range(lattice["index_min"] - 8, lattice["index_min"] + extra + 3)
    candidates = []
    for start in starts:
        columns = _lattice_columns(lattice, start, count)
        if columns is None:
            continue
        support, column_dark = _column_quality(
            points, columns, pitch, offset, rows, darkness
        )
        total = float(support.sum())
        # 覆盖率封顶 1.0：错一列的窗口可能把板外的一列（板端印刷字母）算进来，
        # 让覆盖率虚高到 1.0016，进而反超正确解。
        coverage = min(1.0, total / float(count * row_count))
        left_margin = float(columns[0])
        right_margin = float((width - 1) - columns[-1])
        outside = int(
            np.sum(
                (columns < -0.5 * spacing) | (columns > (width - 1) + 0.5 * spacing)
            )
        )
        end_left = int(support[0])
        end_right = int(support[-1])
        # 孔阵在板壳内左右对称（各 1.5 个孔距），错一列会让一边留白多一个
        # 孔距、另一边少一个。留白差按孔距归一后作为轻微惩罚：迁错一列
        # 至少差 1 个孔距（-0.03），大于挪动一列的覆盖率收益（≤1/63≈0.016），
        # 又小于两行支撑度的差值，不会压过真实几何证据。
        balance = abs(left_margin - right_margin) / spacing if spacing > 0 else 0.0
        score = (
            coverage
            # 两端列的行支持是可直接核对的几何证据；边距仅记录，不参与
            # 主要打分（外框检测误差会让边距差达到一个孔距以上）。
            + 0.02 * (end_left + end_right) / row_count
            - 0.15 * outside
            - 0.03 * min(balance, 3.0)
        )
        candidates.append(
            {
                "offset": int(start),
                "columns": columns,
                "support": support,
                "column_dark": column_dark,
                "coverage": coverage,
                "left_margin_px": left_margin,
                "right_margin_px": right_margin,
                "balance": balance,
                "outside": outside,
                "score": float(score),
            }
        )
    if not candidates:
        return None
    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = candidates[0]
    second = candidates[1] if len(candidates) > 1 else None
    margin = best["score"] - (second["score"] if second else 0.0)
    support = best["support"]
    end_left = int(support[0])
    end_right = int(support[-1])
    # 错一列的候选如果有一端只剩不到 0.4 个孔距，就落在板壳边缘之外，说明
    # 那一列是板端印刷的字母/边缘暗线，不是孔列。只有这种候选才算“可信竞争
    # 者”；得分差 0.02 的旧阈值高于丢一个端列的理论上限（1/63≈0.0159），
    # 单独用它永远无法确认。
    finite_dark = best["column_dark"][np.isfinite(best["column_dark"])]
    best_dark = float(np.median(finite_dark)) if len(finite_dark) else None

    def credible(item):
        """错一列的候选是否仍可能是真实列（而不是板端印刷）。"""
        if item["outside"] != 0:
            return False
        if item["left_margin_px"] < 0.4 * spacing:
            return False
        if item["right_margin_px"] < 0.4 * spacing:
            return False
        if best_dark is None:
            return True
        # 两个窗口只差一列：偏移更大时多出的列在右端，否则在左端。
        disputed = item["column_dark"][-1 if item["offset"] > best["offset"] else 0]
        if not np.isfinite(disputed):
            return True
        # 丝印字母比通孔浅得多；留 20 灰阶 + 40% 的余量适应曝光差异。
        return disputed <= best_dark + max(20.0, 0.4 * best_dark)

    rival = [
        item
        for item in candidates[1:]
        if abs(item["offset"] - best["offset"]) <= 1 and credible(item)
    ]
    confirmed = (
        best["coverage"] >= 0.35
        and best["outside"] == 0
        and end_left >= 0.4 * row_count
        and end_right >= 0.4 * row_count
        and (margin >= 0.02 or not rival)
    )
    shift_risk = bool(
        not confirmed
        and second is not None
        and abs(second["offset"] - best["offset"]) == 1
    )
    missing = [index + 1 for index, value in enumerate(support) if value < 2]
    report = {
        "status": "confirmed" if confirmed else "ambiguous",
        "offset": int(best["offset"]),
        "spacing_px": round(float(spacing), 3),
        "margin": round(float(margin), 4),
        "coverage": round(float(best["coverage"]), 4),
        "left_margin_px": round(best["left_margin_px"], 2),
        "right_margin_px": round(best["right_margin_px"], 2),
        "end_support": [end_left, end_right],
        "missing_columns": missing,
        "rejected_peaks": lattice["rejected_peaks"],
        "column_support": [int(value) for value in support],
        "global_shift_risk": shift_risk,
        "alternatives": [
            {
                "offset": item["offset"],
                "delta": int(item["offset"] - best["offset"]),
                "score": round(item["score"], 4),
                "coverage": round(item["coverage"], 4),
                "left_margin_px": round(item["left_margin_px"], 2),
                "right_margin_px": round(item["right_margin_px"], 2),
                "balance": round(item["balance"], 3),
                "end_support": [int(item["support"][0]), int(item["support"][-1])],
            }
            for item in candidates[:3]
        ],
    }
    return {"columns": best["columns"], "report": report}


def _grid_from_points(points, columns, pitch, offset, rows, warp):
    """逐列估计行偏移，用真实孔点坐标做最小二乘单应拟合。

    透视下同一行的 y 随列变化、同一列的 x 随行变化，因此不能把每列压成
    一个 x、每行压成一个 y；直接用孔点坐标可以保留这种倾斜。
    """
    offsets = _column_row_offsets(points, columns, pitch, offset, rows)
    if offsets is None:
        return None
    src, dst, meta = [], [], []
    half = 0.42 * _GRID_PIXELS_PER_PITCH
    for col_index, xc in enumerate(columns):
        selected = points[np.abs(points[:, 0] - xc) < half]
        if len(selected) == 0:
            continue
        predicted = offsets[col_index] + pitch * rows
        distances = np.abs(selected[:, 1][:, None] - predicted[None, :])
        nearest = distances.argmin(axis=1)
        closest = distances.min(axis=1)
        keep = {}
        for index, row_index in enumerate(nearest):
            if closest[index] >= 0.35 * pitch:
                continue
            if row_index not in keep or closest[index] < closest[keep[row_index]]:
                keep[row_index] = index
        for row_index, index in keep.items():
            src.append((col_index, rows[row_index]))
            dst.append(selected[index])
            meta.append((col_index, int(row_index)))
    if len(src) < 200:
        return None
    matrix, _ = cv2.findHomography(np.array(src, float), np.array(dst, float), method=0)
    if matrix is None:
        return None
    inverse = np.linalg.inv(warp)
    pixels = apply_homography(inverse, np.array(dst, float))
    pairs = [
        (col_index, row_index, float(point[0]), float(point[1]))
        for (col_index, row_index), point in zip(meta, pixels)
    ]
    return inverse @ matrix, pairs


def _sample_darkness(gray, points):
    """每个检测点在灰度图 3×3 邻域内的最暗值，用来区分深孔和丝印字。"""
    height, width = gray.shape
    values = []
    for u, v in points:
        x = min(max(int(round(float(u))), 1), width - 2)
        y = min(max(int(round(float(v))), 1), height - 2)
        values.append(float(gray[y - 1:y + 2, x - 1:x + 2].min()))
    return np.asarray(values, dtype=float)


def _column_quality(points, peaks, pitch, offset, rows, darkness=None):
    """每列落在 10 个行位置上的孔心数量，以及这些孔心的最暗灰度中位数。

    伪列（板边、阴影、印刷线）的检测点虽然也在这一列附近，但 y 是散的，
    不会同时落在 10 行上；真实列总是有接近满分的支持度。板端印刷的字母
    也正好排在 10 行上，几何上无法区分，因此同时返回每列的暗度供调用方
    判断：通孔比丝印字明显更暗。
    """
    half = 0.45 * _GRID_PIXELS_PER_PITCH
    candidates = offset + pitch * np.arange(-1.0, 1.01, 0.08)
    quality, dark = [], []
    for peak in peaks:
        indices = np.flatnonzero(np.abs(points[:, 0] - peak) < half)
        values = points[indices, 1]
        if len(values) < 2:
            quality.append(0)
            dark.append(np.nan)
            continue
        best = 0
        best_center = None
        for center in candidates:
            distances = np.abs(
                values[:, None] - (center + pitch * rows)[None, :]
            ).min(axis=1)
            count = int((distances < 0.22 * pitch).sum())
            if count > best:
                best, best_center = count, center
        quality.append(best)
        if darkness is None or best_center is None or best == 0:
            dark.append(np.nan)
            continue
        distances = np.abs(
            values[:, None] - (best_center + pitch * rows)[None, :]
        ).min(axis=1)
        matched = darkness[indices][distances < 0.22 * pitch]
        dark.append(float(np.median(matched)) if len(matched) else np.nan)
    return np.asarray(quality, dtype=float), np.asarray(dark, dtype=float)


def _column_row_offsets(points, columns, pitch, offset, rows):
    """从中间列向两侧传播，逐列用梳状匹配求行的 y 偏移。"""
    count = len(columns)

    def fit_column(index, center):
        selected = points[
            np.abs(points[:, 0] - columns[index]) < 0.38 * _GRID_PIXELS_PER_PITCH, 1
        ]
        if len(selected) < 4:
            return None
        best = (-1, center)
        for delta in np.arange(-0.7 * pitch, 0.7 * pitch + 1e-6, 0.04 * pitch):
            candidate = center + delta
            distances = np.abs(
                selected[:, None] - (candidate + pitch * rows)[None, :]
            ).min(axis=1)
            matches = int((distances < 0.3 * pitch).sum())
            if matches > best[0]:
                best = (matches, candidate)
        center = best[1]
        distances = np.abs(selected[:, None] - (center + pitch * rows)[None, :])
        nearest = distances.argmin(axis=1)
        keep = distances.min(axis=1) < 0.3 * pitch
        if int(keep.sum()) >= 4:
            center = float(np.median(selected[keep] - pitch * rows[nearest[keep]]))
        return center

    middle = count // 2
    start = fit_column(middle, offset)
    if start is None:
        return None
    result = np.full(count, np.nan)
    result[middle] = start
    for direction in (1, -1):
        previous = result[middle]
        index = middle + direction
        while 0 <= index < count:
            current = fit_column(index, previous)
            result[index] = previous if current is None else current
            previous = result[index]
            index += direction
    # 透视下逐列的 y 偏移是近似线性的；某列被导线/阴影带偏时会锁定到错误的
    # 梳状位置并整列跳一行，而且误差会沿传播方向延续下去。用稳健直线拟合
    # 找出这种离群列并拉回，否则该列之后的所有孔都会错一行。
    valid = ~np.isnan(result)
    if int(valid.sum()) >= 6:
        positions = np.arange(count, dtype=float)
        keep = valid.copy()
        for _ in range(3):
            coefficients = np.polyfit(positions[keep], result[keep], 1)
            trend = np.polyval(coefficients, positions)
            residual = np.abs(result - trend)
            new_keep = valid & (residual <= max(0.45 * pitch, 3.0))
            if int(new_keep.sum()) < 6 or np.array_equal(new_keep, keep):
                break
            keep = new_keep
        trend = np.polyval(np.polyfit(positions[keep], result[keep], 1), positions)
        result = np.where(valid & (np.abs(result - trend) > 0.45 * pitch), trend, result)
    return result


def _board_outer_quad(image):
    """用低饱和高亮区域取板体外轮廓，再取凸包四角。"""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = image.shape[:2]
    border = np.zeros((height, width), bool)
    border[:20] = border[-20:] = True
    border[:, :20] = border[:, -20:] = True
    background = float(np.median(hsv[:, :, 2][border]))
    highlight = float(np.percentile(hsv[:, :, 2], 99))
    # 板面是画面里最亮的大块区域。固定阈值 120 在浅色台面上会把整幅画布
    # 都算成板体，这里按边框背景与高光的中点取阈值。
    threshold = (
        background + 0.5 * (highlight - background)
        if highlight - background >= 8
        else 120.0
    )
    mask = ((hsv[:, :, 1] < 40) & (hsv[:, :, 2] > threshold)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 0.05 * image.shape[0] * image.shape[1]:
        return None
    hull = cv2.convexHull(contour)
    approx = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True)
    box = approx.reshape(-1, 2).astype(float) if len(approx) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
    return order_quad(box)


def _autocorr_pitch(values, low, high):
    counts, _ = np.histogram(values, bins=np.arange(values.min() - 1, values.max() + 2, 1.0))
    signal = counts.astype(float) - counts.mean()
    corr = np.correlate(signal, signal, mode="full")[len(signal) - 1:]
    corr /= corr[0] if corr[0] else 1.0
    low_i, high_i = int(np.floor(low)), int(np.ceil(high))
    window = corr[low_i:high_i]
    if window.size == 0:
        return None
    # 2 倍周期（两行/两列）常常比基频更强。取第一个达到 0.8 倍最大值的局部峰，
    # 避免把 2 倍周期当成行距。
    top = float(window.max())
    for index in range(1, len(window) - 1):
        if (
            window[index] >= 0.8 * top
            and window[index] >= window[index - 1]
            and window[index] > window[index + 1]
        ):
            return float(low_i + index)
    return float(low_i + np.argmax(window))


def _fit_row_lines(values, pitch_guess):
    """按 0..4、7..11 的行图案做梳状匹配，返回 (pitch, offset)。"""
    if pitch_guess is None:
        return None
    template = np.array([0, 1, 2, 3, 4, 7, 8, 9, 10, 11], dtype=float)
    best = (-1, None, None)
    for pitch in np.arange(pitch_guess - 1.5, pitch_guess + 1.51, 0.05):
        for offset in np.arange(-3 * pitch, 14 * pitch, 0.5):
            predicted = pitch * template + offset
            matches = (np.abs(values[:, None] - predicted[None, :]).min(axis=1) < 0.3 * pitch).sum()
            if matches > best[0]:
                best = (int(matches), pitch, offset)
    if best[1] is None:
        return None
    pitch, offset = best[1], best[2]
    predicted = pitch * template + offset
    distances = np.abs(values[:, None] - predicted[None, :])
    nearest = distances.argmin(axis=1)
    keep = distances.min(axis=1) < 0.3 * pitch
    indices = np.array([k for k in range(len(template)) if ((nearest == k) & keep).any()], dtype=int)
    # 匹配到的行少于 2 个（低对比度背景常见）时无法拟合，交给调用方降级处理。
    if len(indices) < 2:
        return None
    centers = np.array([values[(nearest == k) & keep].mean() for k in indices])
    pitch, offset = np.polyfit(template[indices], centers, 1)
    return float(pitch), float(offset)


def _line_peaks(profile, min_distance, ratio):
    baseline = np.convolve(profile, np.ones(31) / 31.0, mode="same")
    high = profile - baseline
    if high.max() <= 0:
        return np.array([])
    threshold = ratio * high.max()
    raw = []
    for index in range(1, len(high) - 1):
        if high[index] > threshold and high[index] >= high[index - 1] and high[index] > high[index + 1]:
            if raw and index - raw[-1] < min_distance:
                if high[index] > high[raw[-1]]:
                    raw[-1] = index
            else:
                raw.append(index)
    refined = []
    for index in raw:
        denominator = high[index - 1] - 2 * high[index] + high[index + 1]
        delta = 0.5 * (high[index - 1] - high[index + 1]) / denominator if abs(denominator) > 1e-6 else 0.0
        refined.append(index + float(np.clip(delta, -0.5, 0.5)))
    return np.array(refined)


def _grid_homography(columns, rows, profile, warp):
    col_template = np.arange(profile.cols, dtype=float)
    row_template = np.array(_row_values(profile), dtype=float)
    src, dst = [], []
    for row_index in range(len(row_template)):
        for col_index in range(profile.cols):
            src.append((col_template[col_index], row_template[row_index]))
            dst.append((columns[col_index], rows[row_index]))
    transform, _ = cv2.findHomography(
        np.array(src, float), np.array(dst, float), method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    if transform is None:
        return None
    return np.linalg.inv(warp) @ transform


def _row_values(profile):
    positions = profile.row_positions()
    return [positions[label] for label in profile.terminal_rows]


def _grid_score(transform, profile, centers):
    """把检测孔点反投影到模板空间，统计落在最近孔位 0.25 个 pitch 内的比例。

    只统计端子孔：电源轨的模板参数是标定出来的，不能反过来影响对齐选择。
    """
    if transform is None:
        return 0.0
    holes = np.array(
        [
            hole.as_tuple()
            for hole in profile.holes()
            if hole.id[0] in profile.terminal_rows and hole.id[1:].isdigit()
        ]
    )
    projected = apply_homography(np.linalg.inv(transform), centers)
    diff = projected[:, None, :] - holes[None, :, :]
    distances = np.sqrt((diff ** 2).sum(axis=2)).min(axis=1)
    return float((distances < 0.25).mean())


_GRID_PIXELS_PER_PITCH = 24
_GRID_MAPPING_DEGREE = 3



def _match_score(predicted, centers, radius):
    """预测孔位中有多少能在检测到的孔点云附近找到对应点。"""
    if len(centers) == 0:
        return 0.0
    diff = predicted[:, None, :] - centers[None, :, :]
    distances = np.sqrt((diff ** 2).sum(axis=2))
    return float((distances.min(axis=1) <= radius).mean())


def _locate_quad(centers, detection, profile):
    """优先用孔点云的外框，其次用轨矩形外推，最后用板轮廓。"""
    if len(centers) >= 120:
        try:
            return _quad_from_holes(centers, detection.get("rail_rect")), "holes"
        except MappingError:
            pass
    if detection["method"] == "rails" and detection.get("rail_rect"):
        return _quad_from_rail_rect(detection["rail_rect"], profile), "rails"
    return detection["quad"], detection["method"]


def _quad_from_holes(centers, rail_rect=None):
    # 不再用蓝线矩形做 ROI：蓝线缺失时会把边缘孔裁掉，导致外框与方向都偏
    # 密度网格随孔距缩放：固定 12px 在大孔距照片上每格不足 2 点，真孔全被滤掉。
    pitch = _nearest_pitch(centers)
    points = _dense_points(centers, cell=max(12.0, 0.55 * pitch))
    if len(points) < 100:
        raise MappingError("板区内检测到的孔位太少")

    points = _trim_outliers(points)
    rect = cv2.minAreaRect(points.astype(np.float32))
    box = cv2.boxPoints(rect)
    edge_a = box[1] - box[0]
    edge_b = box[2] - box[1]
    main_edge = edge_a if np.linalg.norm(edge_a) >= np.linalg.norm(edge_b) else edge_b
    angle = float(np.degrees(np.arctan2(main_edge[1], main_edge[0])))
    while angle <= -90.0:
        angle += 180.0
    while angle > 90.0:
        angle -= 180.0
    radians = np.deg2rad(angle)
    cos, sin = np.cos(radians), np.sin(radians)
    rotation = np.array([[cos, -sin], [sin, cos]])
    axis_u = points[:, 0] * cos + points[:, 1] * sin
    axis_v = -points[:, 0] * sin + points[:, 1] * cos

    bounds_u = _active_bounds(axis_u)
    bounds_v = _active_bounds(axis_v)
    if bounds_u is None or bounds_v is None:
        raise MappingError("孔点云分布不足以确定孔区范围")

    center_uv = np.array(
        [(bounds_u[0] + bounds_u[1]) / 2.0, (bounds_v[0] + bounds_v[1]) / 2.0]
    )
    center = rotation @ center_uv
    half_width = (bounds_u[1] - bounds_u[0]) / 2.0
    half_height = (bounds_v[1] - bounds_v[0]) / 2.0
    corners = np.array(
        [
            [-half_width, -half_height],
            [half_width, -half_height],
            [half_width, half_height],
            [-half_width, half_height],
        ]
    ) @ rotation.T + center
    return order_quad(corners)


def _active_bounds(values, bin_size=1.0, ratio=0.25):
    """取投影直方图中最外两个显著孔行/列的中心，作为孔中心范围边界。"""
    low, high = float(values.min()), float(values.max())
    if high - low < 10:
        return None
    bins = np.arange(low, high + bin_size, bin_size)
    histogram, edges = np.histogram(values, bins=bins)
    smoothed = np.convolve(histogram.astype(float), np.ones(3) / 3.0, mode="same")
    if smoothed.max() <= 0:
        return None
    threshold = smoothed.max() * ratio
    peaks = [
        index
        for index in range(1, len(smoothed) - 1)
        if smoothed[index] >= threshold
        and smoothed[index] >= smoothed[index - 1]
        and smoothed[index] >= smoothed[index + 1]
    ]
    if len(peaks) < 2:
        return None
    return (
        float(edges[peaks[0]] + bin_size / 2.0),
        float(edges[peaks[-1]] + bin_size / 2.0),
    )


def _principal_angle(points):
    centered = points - points.mean(axis=0)
    covariance = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    main = eigenvectors[:, int(np.argmax(eigenvalues))]
    return float(np.degrees(np.arctan2(main[1], main[0])))


def _refine_alignment(transform, centers, profile, pitch):
    """用预测孔位与检测孔点的最近邻配对，迭代修正单应性。"""
    holes = np.array([hole.as_tuple() for hole in profile.holes()])
    radius = max(2.0, pitch * 0.7)
    best = transform
    for _ in range(4):
        predicted = apply_homography(best, holes)
        diff = predicted[:, None, :] - centers[None, :, :]
        distances = np.sqrt((diff ** 2).sum(axis=2))
        nearest = distances.argmin(axis=1)
        reverse = distances.argmin(axis=0)
        mutual = reverse[nearest] == np.arange(len(holes))
        keep = mutual & (distances.min(axis=1) <= radius)
        if int(keep.sum()) < 100:
            break
        best = solve_homography(holes[keep], centers[nearest[keep]])
    return best


def _dense_points(points, cell=12.0, min_count=2):
    """板孔呈密集网格，背景木纹暗点稀疏；按网格密度过滤。"""
    if len(points) == 0:
        return points
    keys = np.floor(points / cell).astype(int)
    unique, counts = np.unique(keys, axis=0, return_counts=True)
    dense = {tuple(key) for key, count in zip(unique, counts) if count >= min_count}
    mask = np.array([tuple(key) in dense for key in keys])
    return points[mask]


def _trim_outliers(points):
    """在矩形主轴坐标下剔除两端 1% 的离群点，避免阴影或噪点撑大外框。"""
    rect = cv2.minAreaRect(points.astype(np.float32))
    angle = np.deg2rad(rect[2])
    cos, sin = np.cos(angle), np.sin(angle)
    u = points[:, 0] * cos + points[:, 1] * sin
    v = -points[:, 0] * sin + points[:, 1] * cos
    u_low, u_high = np.percentile(u, [0.2, 99.8])
    v_low, v_high = np.percentile(v, [0.2, 99.8])
    keep = (u >= u_low) & (u <= u_high) & (v >= v_low) & (v <= v_high)
    return points[keep]


def _quad_from_rail_rect(rail_rect, profile):
    """蓝色轨线通常贯穿孔区全宽；纵向只覆盖两条蓝轨之间，按板型比例补足。"""
    (center_x, center_y), (width, height), angle = rail_rect
    index = profile.hole_index()
    top_rail = index.get("TP1")
    bottom_rail = index.get("BP1")
    if top_rail is None or bottom_rail is None:
        raise MappingError("板型缺少 TP 或 BP 电源轨，无法从轨矩形推算孔区")

    rail_span_x = float(profile.cols - 1)
    rail_span_y = abs(bottom_rail.y - top_rail.y)
    frame_width = profile.frame[2] - profile.frame[0]
    frame_height = profile.frame[3] - profile.frame[1]
    ratio_x = frame_width / rail_span_x if rail_span_x else 1.0
    ratio_y = frame_height / rail_span_y if rail_span_y else 1.0

    if width >= height:
        new_width, new_height = width * ratio_x, height * ratio_y
    else:
        new_width, new_height = width * ratio_y, height * ratio_x

    box = cv2.boxPoints(((center_x, center_y), (new_width, new_height), angle))
    return order_quad(box)
