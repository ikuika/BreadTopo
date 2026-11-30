"""单应性求解与应用。

板局部坐标 (X, Y) 与像素坐标 (u, v) 满足：
    [u, v, 1]^T ~ H · [X, Y, 1]^T
"""

import numpy as np


class HomographyError(ValueError):
    """控制点不足或退化，无法求解单应性。"""


def _normalize(points):
    """Hartley 归一化，提高 DLT 数值稳定性。"""
    points = np.asarray(points, dtype=float)
    centroid = points.mean(axis=0)
    centered = points - centroid
    mean_distance = np.sqrt((centered ** 2).sum(axis=1)).mean()
    if mean_distance < 1e-12:
        raise HomographyError("控制点退化：所有点重合")
    scale = np.sqrt(2.0) / mean_distance
    transform = np.array(
        [
            [scale, 0.0, -scale * centroid[0]],
            [0.0, scale, -scale * centroid[1]],
            [0.0, 0.0, 1.0],
        ]
    )
    homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    normalized = (transform @ homogeneous.T).T[:, :2]
    return transform, normalized


def solve_homography(source, target):
    """用 DLT 求 source → target 的单应性矩阵，超过 4 点时按最小二乘求解。"""
    source = np.asarray(source, dtype=float)
    target = np.asarray(target, dtype=float)
    if source.ndim != 2 or source.shape[1] != 2:
        raise HomographyError("源点必须是 N×2 数组")
    if target.shape != source.shape:
        raise HomographyError("源点与目标点的数量或维度不一致")
    if source.shape[0] < 4:
        raise HomographyError(f"至少需要 4 个控制点，收到 {source.shape[0]}")

    source_transform, normalized_source = _normalize(source)
    target_transform, normalized_target = _normalize(target)

    rows = []
    for (x, y), (u, v) in zip(normalized_source, normalized_target):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    matrix = np.asarray(rows)

    _, singular_values, vt = np.linalg.svd(matrix)
    if singular_values[-2] < 1e-10 * max(singular_values[0], 1e-12):
        raise HomographyError("控制点退化（可能共线或重复）")

    normalized_h = vt[-1].reshape(3, 3)
    homography = np.linalg.inv(target_transform) @ normalized_h @ source_transform
    if abs(homography[2, 2]) < 1e-12:
        raise HomographyError("单应性矩阵退化")
    return homography / homography[2, 2]


def apply_homography(homography, points):
    """把点集从板局部坐标投影到像素坐标。"""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    homogeneous = np.hstack([points, np.ones((points.shape[0], 1))])
    projected = (homography @ homogeneous.T).T
    if np.any(np.abs(projected[:, 2]) < 1e-12):
        raise HomographyError("存在投影到无穷远的点")
    return projected[:, :2] / projected[:, 2:3]


def invert_homography(homography):
    inverse = np.linalg.inv(np.asarray(homography, dtype=float))
    return inverse / inverse[2, 2]
