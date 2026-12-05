"""板型参数：孔位复用 board-map 的 profile，物理尺寸来自 configs/board_830.json。

孔位编号必须与识别器一致，所以这里不重新实现布局，而是按文件路径加载
board-map/boardmap/profile.py（它只依赖标准库），保证两边永远是同一份规则。
物理尺寸（板壳长宽厚、孔径、槽）是 profile 里没有的，单独配置。
"""

import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]           # image-modeling/
PROJECT = ROOT.parent                                # MV/
DEFAULT_CONFIG = ROOT / "configs" / "board_830.json"
V0_CONFIG = ROOT / "configs" / "board_830_v0.json"
V2_CONFIG = ROOT / "configs" / "board_830_v2.json"
PROFILE_MODULE = PROJECT / "board-map" / "boardmap" / "profile.py"
RAIL_IDS = ("TP", "TI", "BP", "BI")


def _load_profile_module():
    if not PROFILE_MODULE.exists():
        raise FileNotFoundError(f"找不到 board-map 的 profile 实现: {PROFILE_MODULE}")
    spec = importlib.util.spec_from_file_location("boardmap_profile", PROFILE_MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class Hole:
    id: str
    region: str          # terminal / rail
    x_mm: float          # A1 孔心为 0，沿列方向递增
    y_mm: float          # A 行孔心为 0，向下为正；上轨为负

    def world_mm(self, center_x, center_y, top_z):
        """转成 Blender 世界坐标（毫米）：+X 向右（列号增大），+Y 向上（A 行方向）。"""
        return (self.x_mm - center_x, center_y - self.y_mm, top_z)


class BoardSpec:
    """一块 830 板的完整几何参数。"""

    def __init__(self, config_path=DEFAULT_CONFIG):
        config_path = Path(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.config = config
        self.name = config["name"]

        profile_path = (config_path.parent / config["profile"]).resolve()
        self.profile = _load_profile_module().BoardProfile.load(profile_path)
        # profile 的坐标以「1 个孔距」为单位；物理孔距单独配置（830 标准板 2.54 mm）。
        self.pitch = float(config["pitch_mm"])

        shell = config["shell"]
        self.length = float(shell["length"])
        self.width = float(shell["width"])
        self.thickness = float(shell["thickness"])
        self.corner_radius = float(shell["corner_radius"])
        # 板体整体抬升：实物 8.5 板体 + 0.3 铝板 + 0.6 泡棉胶，板底离桌 0.9。
        self.base_offset = float(shell.get("base_offset", 0.0))
        # None 表示配置未指定，由各板型取默认值；显式 0 表示关闭倒角。
        self.edge_chamfer = None if "edge_chamfer" not in shell else float(shell["edge_chamfer"])

        hole = config["hole"]
        # 参考现成资产的建模方式：方孔 + 沉孔 + 深盲孔。mouth 是沉孔口宽，
        # bore 是孔身宽度，countersink_depth 是沉孔深度，floor 是孔底相对板底的高度。
        self.hole_mouth = float(hole["mouth"])
        self.hole_bore = float(hole["bore"])
        self.hole_countersink = float(hole["countersink_depth"])
        self.hole_floor = float(hole["floor"])

        trench = config["center_trench"]
        self.trench_width = float(trench["width"])
        self.trench_depth = float(trench["depth"])

        recess = config["rail_recess"]
        self.rail_recess_depth = float(recess["depth"]) if recess["enabled"] else 0.0
        self.rail_recess_margin = float(recess["margin"])

        self.holes = self._build_holes()
        xs = [hole.x_mm for hole in self.holes]
        ys = [hole.y_mm for hole in self.holes]
        self.hole_bbox = (min(xs), min(ys), max(xs), max(ys))
        self.center_x = (self.hole_bbox[0] + self.hole_bbox[2]) / 2.0
        self.center_y = (self.hole_bbox[1] + self.hole_bbox[3]) / 2.0

    def _build_holes(self):
        result = []
        for item in self.profile.holes():
            # 轨孔编号以 BP/BI 开头，首字母 B 同时是端子行标，必须按两位前缀判定。
            region = "rail" if item.id[:2] in RAIL_IDS else "terminal"
            result.append(
                Hole(
                    id=item.id,
                    region=region,
                    x_mm=item.x * self.pitch,
                    y_mm=item.y * self.pitch,
                )
            )
        return result

    def hole(self, hole_id):
        for item in self.holes:
            if item.id == hole_id:
                return item
        raise KeyError(hole_id)

    def funnel_entry_mm(self):
        """实拍参考孔口的上沿、导入口净宽和入口深度，后段孔身照旧。"""
        # 实拍中 1 号孔右缘到 3 号孔左缘为 60 px，再加 42 px 上沿得到两个孔距。
        reference_pitch_px = (60 + 42) / 2
        mouth = round(self.pitch * 42 / reference_pitch_px, 3)
        throat = round(self.pitch * 22 / reference_pitch_px, 3)
        if not 0.76 <= throat < mouth < self.pitch or self.hole_bore >= mouth:
            raise ValueError("漏斗孔口比例与板型孔径不兼容")
        return mouth, throat, max(self.hole_countersink, 0.47)

    def world_holes(self, rail_recess=True, base_offset_mm=None):
        """返回 [(Hole, (x, y, z)), ...]，单位毫米。

        z 取孔口表面高度：开了轨槽的板上，轨孔口在槽底（thickness - depth），
        端子孔仍在板面；干净对照板没有轨槽，全部按板面算。
        """
        base = self.base_offset if base_offset_mm is None else float(base_offset_mm)
        rail_z = self.thickness - (self.rail_recess_depth if rail_recess else 0.0)
        return [
            (
                hole,
                hole.world_mm(
                    self.center_x,
                    self.center_y,
                    base + (rail_z if hole.region == "rail" else self.thickness),
                ),
            )
            for hole in self.holes
        ]

    def hole_top_z(self, hole, rail_recess=True):
        """单个孔的孔口高度（毫米），供逐孔刀具起点使用。"""
        rail_z = self.thickness - (self.rail_recess_depth if rail_recess else 0.0)
        return self.base_offset + (rail_z if hole.region == "rail" else self.thickness)

    def corners(self, base_offset_mm=None):
        """板面四个角（毫米），顺序：A1 侧左、A1 侧右、J 侧右、J 侧左。"""
        hx, hy = self.length / 2.0, self.width / 2.0
        base = self.base_offset if base_offset_mm is None else float(base_offset_mm)
        z = base + self.thickness
        return [
            (-hx, hy, z),
            (hx, hy, z),
            (hx, -hy, z),
            (-hx, -hy, z),
        ]

    def rail_rows(self):
        """四条电源轨的 y（毫米，A 行为 0）。"""
        return {rail.id: (self.profile.row_positions()[self.profile.terminal_rows[0]] + rail.dy) * self.pitch
                if rail.anchor == "first"
                else (self.profile.row_positions()[self.profile.terminal_rows[-1]] + rail.dy) * self.pitch
                for rail in self.profile.rails}

    def terminal_rows(self):
        return {label: y * self.pitch for label, y in self.profile.row_positions().items()}

    def to_dict(self):
        return {
            "name": self.name,
            "length_mm": self.length,
            "width_mm": self.width,
            "thickness_mm": self.thickness,
            "pitch_mm": self.pitch,
            "hole_mouth_mm": self.hole_mouth,
            "hole_bore_mm": self.hole_bore,
            "hole_countersink_mm": self.hole_countersink,
            "hole_floor_mm": self.hole_floor,
            "base_offset_mm": self.base_offset,
            "profile": self.profile.to_dict(),
        }
