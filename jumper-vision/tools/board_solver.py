#!/usr/bin/env python3
"""把端点检测框中心校正到真实孔口。

原理
----
跳线壳体是垂直于板面（世界 z 轴）的圆柱。它的可见框中心在二维上约等于
「孔口投影」与「线缆出口投影」的中点：

    proj((x, y, z_board)) + proj((x, y, z_exit)) = 2 * box_center

其中 (x, y) 就是孔口在板面上的平面坐标。已知相机内参与板面位姿后，用
Gauss-Newton 解出 (x, y)，再投影到 z_board 即得孔口像素。

这样不需要估计被壳体挡住的孔口关键点，也不需要线缆掩膜：框中心本身的
偏移量（约 13 px）由几何关系精确消掉。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

Z_BOARD_M = 0.0094
Z_EXIT_M = 0.0214


@dataclass
class BoardPose:
    """一台固定标定相机 + 一次板面位姿（world -> OpenCV camera，单位米）。"""

    K: np.ndarray
    rotation: np.ndarray  # 3x3
    translation: np.ndarray  # 3
    z_board: float = Z_BOARD_M
    z_exit: float = Z_EXIT_M

    @classmethod
    def from_label(cls, label: dict, z_board: float | None = None, z_exit: float | None = None):
        camera = label["camera"]
        matrix = np.asarray(camera["world_to_camera_cv"], dtype=float)
        board = label.get("board", {})
        # 合成器把孔口放在板面 z=9.4 mm；如标签给出板厚可退化推导，这里直接取常量。
        return cls(
            K=np.asarray(camera["intrinsics_px"], dtype=float),
            rotation=matrix[:3, :3],
            translation=matrix[:3, 3],
            z_board=Z_BOARD_M if z_board is None else z_board,
            z_exit=Z_EXIT_M if z_exit is None else z_exit,
        )

    def project(self, points_mm: np.ndarray) -> np.ndarray:
        points = np.atleast_2d(np.asarray(points_mm, dtype=float))
        camera = points @ self.rotation.T + self.translation
        pixels = camera @ self.K.T
        return pixels[:, :2] / pixels[:, 2:3]

    def solve_hole(self, center, iterations: int = 30) -> np.ndarray:
        """给定框中心像素，返回孔口像素。"""
        target = 2.0 * np.asarray(center, dtype=float)
        # 初值：把框中心投回板面。
        homography = self.K @ np.stack(
            [self.rotation[:, 0], self.rotation[:, 1], self.rotation[:, 2] * self.z_board + self.translation],
            axis=1,
        )
        ray = np.linalg.solve(homography, np.array([center[0], center[1], 1.0]))
        xy = np.array([ray[0] / ray[2], ray[1] / ray[2]])
        for _ in range(iterations):
            residual = self._sum_projection(xy) - target
            if np.linalg.norm(residual) < 1e-7:
                break
            jacobian = np.zeros((2, 2))
            eps = 1e-5
            for axis in range(2):
                shifted = xy.copy()
                shifted[axis] += eps
                jacobian[:, axis] = (self._sum_projection(shifted) - self._sum_projection(xy)) / eps
            try:
                xy = xy + np.linalg.solve(jacobian, -residual)
            except np.linalg.LinAlgError:
                break
        return self.project(np.array([[xy[0], xy[1], self.z_board]]))[0]

    def _sum_projection(self, xy) -> np.ndarray:
        points = np.array([[xy[0], xy[1], self.z_board], [xy[0], xy[1], self.z_exit]])
        return self.project(points).sum(axis=0)
