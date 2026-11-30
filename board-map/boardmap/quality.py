"""自动模式的覆盖度与编号置信判定。

评分半径固定为“投影模型的局部相邻端子孔距 × 系数”，不再用预测点到最近
检测点的残差中位数反推半径：后者在整体偏移或错一列时会把半径放大，反而
抬高分数。覆盖度只说明几何位置附近有暗孔，不能证明孔号正确，因此与编号
置信分开输出。

阈值均为第一轮的试验初值，需用独立照片标定。
"""

import math

import numpy as np

COVERAGE_FACTOR = 0.35
MIN_RADIUS_PX = 1.0
MIN_CONFIRM_COVERAGE = 0.60


def terminal_ids(profile):
    rows = set(profile.terminal_rows)
    return [
        hole.id
        for hole in profile.holes()
        if hole.id[0] in rows and hole.id[1:].isdigit()
    ]


def local_terminal_pitches(profile, points):
    """按同一行左右相邻孔距估计每个端子孔的局部孔距（像素）。"""
    lookup = {hole.id: hole for hole in profile.holes()}
    pitches = {}
    for hole_id in terminal_ids(profile):
        hole = lookup[hole_id]
        column = int(hole_id[1:])
        values = []
        for neighbor_column in (column - 1, column + 1):
            if not 1 <= neighbor_column <= profile.cols:
                continue
            neighbor = points.get(f"{hole_id[0]}{neighbor_column}")
            if neighbor is None:
                continue
            values.append(
                math.hypot(neighbor[0] - points[hole_id][0], neighbor[1] - points[hole_id][1])
            )
        pitches[hole_id] = sum(values) / len(values) if values else None
    valid = [value for value in pitches.values() if value is not None and value > 0]
    median = float(np.median(valid)) if valid else 0.0
    for hole_id, value in pitches.items():
        if value is None or value <= 0:
            pitches[hole_id] = median
    return pitches


def coverage(profile, points, centers, factor=COVERAGE_FACTOR, min_radius_px=MIN_RADIUS_PX):
    """固定局部孔距门限的端子覆盖率，要求预测孔与检测孔互为最近邻。

    互为最近邻可以避免两个预测孔抢同一个检测点，也避免导线阴影产生的
    伪孔心把覆盖率抬高。
    """
    ids = [hole_id for hole_id in terminal_ids(profile) if hole_id in points]
    pitches = local_terminal_pitches(profile, points)
    report = {
        "total": len(ids),
        "matched": 0,
        "ratio": 0.0,
        "median_local_pitch_px": round(
            float(np.median([pitches[hole_id] for hole_id in ids])), 3
        )
        if ids
        else 0.0,
        "factor": factor,
        "min_radius_px": min_radius_px,
        "radius_px": {"min": None, "median": None, "max": None},
    }
    if not ids:
        return report
    radii = np.array(
        [max(min_radius_px, factor * pitches[hole_id]) for hole_id in ids], dtype=float
    )
    report["radius_px"] = {
        "min": round(float(radii.min()), 3),
        "median": round(float(np.median(radii)), 3),
        "max": round(float(radii.max()), 3),
    }
    centers = np.asarray(centers, dtype=float) if centers is not None else np.empty((0, 2))
    if len(centers) == 0:
        return report
    predicted = np.array([points[hole_id] for hole_id in ids], dtype=float)
    distances = np.hypot(
        predicted[:, None, 0] - centers[None, :, 0],
        predicted[:, None, 1] - centers[None, :, 1],
    )
    nearest_center = distances.argmin(axis=1)
    nearest_hole = distances.argmin(axis=0)
    mutual = nearest_hole[nearest_center] == np.arange(len(ids))
    matched = mutual & (distances.min(axis=1) <= radii)
    report["matched"] = int(matched.sum())
    report["ratio"] = round(float(matched.mean()), 4)
    return report


def reason(code, message, blocking=True):
    return {"code": code, "message": message, "blocking": bool(blocking)}


def assemble_quality(profile, points, centers, orientation, method, grid_info):
    """把覆盖度、方向证据和列锚点证据合成机器可读的 quality 块。"""
    coverage_report = coverage(profile, points, centers)
    reasons = []
    orientation_confirmed = bool(orientation.get("confirmed", orientation.get("flip", False)))
    if not orientation_confirmed:
        reasons.append(
            reason(
                "ORIENTATION_UNCONFIRMED",
                "自动模式默认 A 端在左，但没有图像证据或人工确认；"
                "请用 --confirm-orientation 确认正常方向，或按实际拍摄用 --flip",
            )
        )

    numbering = {
        "status": "unverified",
        "orientation": "confirmed" if orientation_confirmed else "unconfirmed",
        "column_anchor": "not_attempted",
        "missing_columns": [],
        "rejected_column_peaks": [],
        "column_support": [],
        "alternatives": [],
        "global_shift_risk": False,
    }

    anchor = (grid_info or {}).get("column_anchor")
    if method not in ("grid", "lattice") or not anchor:
        reasons.append(
            reason(
                "GRID_FALLBACK_NO_COLUMN_MATCH",
                "未走网格列匹配（回退到孔点云/轨/轮廓），列号与孔号无法从列锚点验证",
            )
        )
    else:
        numbering.update(
            {
                "column_anchor": anchor.get("status", "ambiguous"),
                "missing_columns": list(anchor.get("missing_columns", [])),
                "rejected_column_peaks": list(anchor.get("rejected_peaks", [])),
                "column_support": list(anchor.get("column_support", [])),
                "alternatives": list(anchor.get("alternatives", [])),
                "global_shift_risk": bool(anchor.get("global_shift_risk", False)),
                "column_spacing_px": anchor.get("spacing_px"),
                "anchor_margin": anchor.get("margin"),
            }
        )
        if numbering["missing_columns"]:
            reasons.append(
                reason(
                    "MISSING_COLUMNS",
                    f"有 {len(numbering['missing_columns'])} 列缺少足够的孔点证据，"
                    f"列号由规则间距保留：{numbering['missing_columns']}",
                    blocking=False,
                )
            )
        if numbering["rejected_column_peaks"]:
            reasons.append(
                reason(
                    "SPURIOUS_COLUMN_PEAKS",
                    f"有 {len(numbering['rejected_column_peaks'])} 个投影峰未落在列格点上，"
                    "已作为伪峰拒绝",
                    blocking=False,
                )
            )
        if anchor.get("status") != "confirmed":
            code = "COLUMN_SHIFT_RISK" if numbering["global_shift_risk"] else "COLUMN_ANCHOR_AMBIGUOUS"
            reasons.append(
                reason(
                    code,
                    "起始列/端部约束不足以唯一确定列号，存在整体错一列或缺少端列的风险",
                )
            )

    low_coverage = coverage_report["ratio"] < MIN_CONFIRM_COVERAGE
    if low_coverage:
        reasons.append(
            reason(
                "LOW_TERMINAL_COVERAGE",
                f"固定局部孔距门限下端子覆盖率仅 {coverage_report['ratio']:.1%}"
                f"（门限 {MIN_CONFIRM_COVERAGE:.0%}）",
            )
        )

    if method in ("grid", "lattice") and anchor and anchor.get("status") == "confirmed":
        if not orientation_confirmed:
            numbering["status"] = "unverified"
        elif low_coverage:
            numbering["status"] = "unverified"
        else:
            numbering["status"] = "confirmed"
    elif method in ("grid", "lattice") and anchor:
        numbering["status"] = "ambiguous"

    blocking = any(item["blocking"] for item in reasons)
    if numbering["status"] == "confirmed" and not blocking:
        status = "confirmed"
    else:
        status = "needs_review"

    quality = {
        "coverage": coverage_report,
        "status": status,
        "needs_review": status != "confirmed",
        "numbering": numbering,
        "reasons": reasons,
    }
    return quality
