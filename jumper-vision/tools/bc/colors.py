"""护套颜色分组：低彩度（白/黑/灰）与彩色。

训练侧的困难样本权重和评测侧的颜色分层共用同一张表，避免两边口径漂移。
"""

from __future__ import annotations

import numpy as np

LOW_CHROMA_COLORS = frozenset({"white", "black", "gray", "grey", "silver"})


def color_family(name: str | None) -> str:
    if name is None or not str(name).strip():
        return "unknown"
    return "low_chroma" if str(name).strip().lower() in LOW_CHROMA_COLORS else "chromatic"


def is_low_chroma(name: str | None) -> bool:
    return color_family(name) == "low_chroma"


def rgb_chroma(rgb: np.ndarray) -> np.ndarray:
    """逐样本 max-min 通道差；输入 RGB 归一化到 [0, 1]，返回同形状去掉末维。"""
    array = np.asarray(rgb, dtype=np.float32)
    if array.shape[-1] != 3:
        raise ValueError("rgb 的最后一维必须是 3")
    return array.max(axis=-1) - array.min(axis=-1)
