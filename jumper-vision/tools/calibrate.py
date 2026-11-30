#!/usr/bin/env python3
"""从 board-map 的单应矩阵恢复相机内参与板面位姿。

board-map 输出「模板坐标（单位 = 孔距）→ 像素」的单应 H。把输入换算成米制后，
H = K[r1 r2 t]，可由 H 的两列消失点估焦距，再分解出位姿。板面法向的符号
由相机所在侧决定：跳线壳体从板面伸向相机，所以出口在相机一侧。
"""

from __future__ import annotations

import math

import numpy as np

from board_solver import BoardPose

PITCH_M = 0.00254
HOUSING_M = 0.012005


class CalibrationError(ValueError):
    """单应退化或消失点无法约束焦距。"""


def calibration_from_boardmap(
    map_data: dict, pitch_m: float = PITCH_M, housing_m: float = HOUSING_M
) -> BoardPose:
    homography = map_data.get("homography")
    if homography is None:
        # --auto 模式下输出的是多项式映射，标定用同一帧的单应矩阵。
        homography = map_data["auto"]["frame_homography"]
    homography = np.asarray(homography, dtype=float)
    width = float(map_data["image"]["width"])
    height = float(map_data["image"]["height"])
    center = np.array([width / 2.0, height / 2.0])

    if abs(homography[2, 0]) < 1e-12 or abs(homography[2, 1]) < 1e-12:
        raise CalibrationError("单应矩阵退化，无法取消失点")
    vx = homography[:, 0] / homography[2, 0]
    vy = homography[:, 1] / homography[2, 1]
    # 主点按图像中心、方形像素：两个正交方向的消失点给出 f^2 = -(vx-c)·(vy-c)。
    product = float((vx[:2] - center) @ (vy[:2] - center))
    if product >= 0:
        raise CalibrationError("消失点不满足正交约束，焦距不可估（近正视）")
    focal = math.sqrt(-product)

    intrinsics = np.array(
        [[focal, 0.0, center[0]], [0.0, focal, center[1]], [0.0, 0.0, 1.0]]
    )
    # 模板单位（孔距）→ 米：world = pitch * template。
    metric = homography @ np.diag([1.0 / pitch_m, 1.0 / pitch_m, 1.0])

    inverse = np.linalg.inv(intrinsics)
    a1 = inverse @ metric[:, 0]
    a2 = inverse @ metric[:, 1]
    a3 = inverse @ metric[:, 2]
    scale = (np.linalg.norm(a1) + np.linalg.norm(a2)) / 2.0
    if scale <= 0:
        raise CalibrationError("单应尺度异常")

    r1 = a1 / scale
    r1 = r1 / np.linalg.norm(r1)
    r2 = a2 / scale
    r2 = r2 - (r1 @ r2) * r1
    r2 = r2 / np.linalg.norm(r2)
    r3 = np.cross(r1, r2)
    rotation = np.stack([r1, r2, r3], axis=1)
    translation = a3 / scale

    camera_center = -rotation.T @ translation
    sign = 1.0 if camera_center[2] >= 0 else -1.0
    return BoardPose(
        K=intrinsics,
        rotation=rotation,
        translation=translation,
        z_board=0.0,
        z_exit=sign * housing_m,
    )
