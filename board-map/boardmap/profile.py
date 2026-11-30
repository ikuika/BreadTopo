"""板型模板：以孔间距 pitch 为单位的理想孔位。

局部坐标约定：
- 原点在左上角端子孔（A1），x 轴沿列方向递增，y 轴沿行方向递增；
- 单位为一个孔间距 pitch；
- 中央槽在 center_after 指定的行之后插入 center_gap 的额外间距；
- 电源轨孔位由 rail 的 x_offset、anchor、dy 定义，与端子列不一一对齐。
"""

import json
from dataclasses import dataclass
from pathlib import Path

# 电源轨按物理位置命名，不用 +/- 表示极性：不同批次板子的红蓝印刷可能相反。
# T/B = 上/下两侧；P = 靠外（peripheral），I = 靠内（inner）。
RAIL_IDS = ("TP", "TI", "BP", "BI")
DEFAULT_TERMINAL_ROWS = "ABCDEFGHIJ"


class ProfileError(ValueError):
    """板型配置不合法。"""


@dataclass(frozen=True)
class HolePosition:
    id: str
    x: float
    y: float

    def as_tuple(self):
        return (self.x, self.y)


@dataclass(frozen=True)
class RailSpec:
    id: str
    count: int
    x_offset: float
    anchor: str
    dy: float
    spacing: float = 1.0
    group_gap: float = 2.0


class BoardProfile:
    def __init__(self, data):
        if not isinstance(data, dict):
            raise ProfileError("板型配置必须是 JSON 对象")

        self.name = str(data.get("name") or "unnamed")
        self.pitch = float(data.get("pitch", 1.0))
        if self.pitch <= 0:
            raise ProfileError(f"pitch 必须为正数，收到 {self.pitch}")

        rows = data.get("terminal_rows", DEFAULT_TERMINAL_ROWS)
        if isinstance(rows, int):
            if not 1 <= rows <= len(DEFAULT_TERMINAL_ROWS):
                raise ProfileError(f"terminal_rows 超出范围: {rows}")
            rows = DEFAULT_TERMINAL_ROWS[:rows]
        self.terminal_rows = tuple(str(rows).upper())
        if len(set(self.terminal_rows)) != len(self.terminal_rows):
            raise ProfileError("terminal_rows 中存在重复行标签")

        self.cols = int(data.get("cols", 63))
        if self.cols <= 0:
            raise ProfileError(f"cols 必须为正数，收到 {self.cols}")

        self.group_size = int(data.get("group_size", 5))
        if self.group_size <= 0:
            raise ProfileError(f"group_size 必须为正数，收到 {self.group_size}")

        self.center_after = int(
            data.get("center_after", len(self.terminal_rows) // 2 - 1)
        )
        if not 0 <= self.center_after < len(self.terminal_rows) - 1:
            raise ProfileError(
                f"center_after 必须在 0..{len(self.terminal_rows) - 2} 之间，"
                f"收到 {self.center_after}"
            )

        self.center_gap = float(data.get("center_gap", 1.0))
        if self.center_gap < 0:
            raise ProfileError(f"center_gap 不能为负，收到 {self.center_gap}")

        self.frame = None
        raw_frame = data.get("frame")
        if raw_frame is not None:
            if not isinstance(raw_frame, dict):
                raise ProfileError("frame 必须是包含 x_min/y_min/x_max/y_max 的对象")
            try:
                x_min = float(raw_frame["x_min"])
                y_min = float(raw_frame["y_min"])
                x_max = float(raw_frame["x_max"])
                y_max = float(raw_frame["y_max"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ProfileError("frame 必须包含 x_min/y_min/x_max/y_max") from exc
            if not (x_min < x_max and y_min < y_max):
                raise ProfileError("frame 必须满足 x_min < x_max 且 y_min < y_max")
            self.frame = (x_min, y_min, x_max, y_max)

        self.rails = []
        for item in data.get("rails", []):
            if not isinstance(item, dict):
                raise ProfileError("rails 的每一项必须是对象")
            rail_id = str(item.get("id", "")).upper()
            if rail_id not in RAIL_IDS:
                raise ProfileError(f"未定义的电源轨 id: {rail_id!r}")
            if rail_id in [rail.id for rail in self.rails]:
                raise ProfileError(f"电源轨 {rail_id} 重复定义")
            count = int(item.get("count", 50))
            if count <= 0:
                raise ProfileError(f"电源轨 {rail_id} 的 count 必须为正数")
            anchor = str(item.get("anchor", "first"))
            if anchor not in ("first", "last"):
                raise ProfileError(f"电源轨 {rail_id} 的 anchor 必须是 first 或 last")
            self.rails.append(
                RailSpec(
                    id=rail_id,
                    count=count,
                    x_offset=float(item.get("x_offset", 0.0)),
                    anchor=anchor,
                    dy=float(item.get("dy", 0.0)),
                    spacing=float(item.get("spacing", 1.0)),
                    group_gap=float(item.get("group_gap", 2.0)),
                )
            )

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as handle:
            return cls(json.load(handle))

    @classmethod
    def standard_830(cls):
        return cls(
            {
                "name": "830-standard",
                "pitch": 1.0,
                "terminal_rows": DEFAULT_TERMINAL_ROWS,
                "cols": 63,
                "group_size": 5,
                "center_after": 4,
                "center_gap": 2.0,
                "frame": {"x_min": 0.0, "y_min": -4.0, "x_max": 62.0, "y_max": 14.8},
                "rails": [
                    {"id": "TP", "count": 50, "x_offset": 1.73, "anchor": "first", "dy": -4.03, "spacing": 1.0, "group_gap": 2.0},
                    {"id": "TI", "count": 50, "x_offset": 1.73, "anchor": "first", "dy": -2.95, "spacing": 1.0, "group_gap": 2.0},
                    {"id": "BP", "count": 50, "x_offset": 1.73, "anchor": "last", "dy": 4.01, "spacing": 1.0, "group_gap": 2.0},
                    {"id": "BI", "count": 50, "x_offset": 1.73, "anchor": "last", "dy": 2.94, "spacing": 1.0, "group_gap": 2.0},
                ],
            }
        )

    def row_positions(self):
        """返回 {行标签: y}，中央槽之后的行整体下移 center_gap。"""
        positions = {}
        for index, label in enumerate(self.terminal_rows):
            shift = self.center_gap if index > self.center_after else 0.0
            positions[label] = index + shift
        return positions

    def holes(self):
        """按确定性顺序生成全部孔位：端子区逐行逐列，随后按配置顺序生成电源轨。"""
        result = []
        for label, y in self.row_positions().items():
            for col in range(1, self.cols + 1):
                result.append(
                    HolePosition(
                        id=f"{label}{col}",
                        x=(col - 1) * self.pitch,
                        y=y * self.pitch,
                    )
                )

        rows = self.row_positions()
        for rail in self.rails:
            base_y = rows[self.terminal_rows[0] if rail.anchor == "first" else self.terminal_rows[-1]]
            y = (base_y + rail.dy) * self.pitch
            step = (self.group_size - 1) * rail.spacing + rail.group_gap
            for index in range(1, rail.count + 1):
                group, within = divmod(index - 1, self.group_size)
                result.append(
                    HolePosition(
                        id=f"{rail.id}{index}",
                        x=(rail.x_offset + group * step + within * rail.spacing)
                        * self.pitch,
                        y=y,
                    )
                )
        return result

    def hole_index(self):
        return {hole.id: hole for hole in self.holes()}

    def to_dict(self):
        return {
            "name": self.name,
            "pitch": self.pitch,
            "rows": len(self.terminal_rows),
            "cols": self.cols,
            "group_size": self.group_size,
            "center_after": self.center_after,
            "center_gap": self.center_gap,
            "frame": None
            if self.frame is None
            else {
                "x_min": self.frame[0],
                "y_min": self.frame[1],
                "x_max": self.frame[2],
                "y_max": self.frame[3],
            },
            "rails": [
                {
                    "id": rail.id,
                    "count": rail.count,
                    "x_offset": rail.x_offset,
                    "anchor": rail.anchor,
                    "dy": rail.dy,
                    "spacing": rail.spacing,
                    "group_gap": rail.group_gap,
                }
                for rail in self.rails
            ],
        }
