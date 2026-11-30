"""照片像素坐标与面包板孔位编号的映射。"""

from .mapping import build_hole_map
from .profile import BoardProfile

__all__ = ["build_hole_map", "BoardProfile"]
