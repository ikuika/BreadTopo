"""孔号坐标系的显式重映射。

识别出的孔号默认以模板左上角为 A1。实拍板可能按丝印从右往左编列
（镜像），或整块板从另一端拍摄（上下翻转）。这里只重命名孔号，
像素坐标不动，适用于已经完成配准的板。
"""

import re

TERMINAL_ROWS = "ABCDEFGHIJ"
RAIL_OPPOSITE = {"TP": "BP", "TI": "BI", "BP": "TP", "BI": "TI"}
ID_FRAMES = ("natural", "mirror", "half-turn", "mirror+half-turn")
_ALIASES = {"mirrored": "mirror", "flip": "half-turn", "flipped": "half-turn"}


def normalize_frame(frame):
    text = str(frame or "natural").strip().lower()
    text = _ALIASES.get(text, text)
    if text not in ID_FRAMES:
        raise ValueError(f"未知孔号方向：{frame}，应为 {' / '.join(ID_FRAMES)}")
    return text


def quarter_turn_frame(frame):
    """90° 旋转后孔号坐标系的换算：行列轴互换，镜像与上下翻转互换。"""
    return {"mirror": "half-turn", "half-turn": "mirror"}.get(frame, frame)


def mirror_hole_id(hole_id, cols, rail_counts):
    """按丝印反向编号：端子列 c→cols+1-c，电源轨 n→count+1-n。"""
    text = str(hole_id or "")
    for prefix in sorted(rail_counts, key=len, reverse=True):
        if not text.startswith(prefix):
            continue
        digits = text[len(prefix):]
        count = int(rail_counts[prefix] or 0)
        if digits.isdigit() and count and 1 <= int(digits) <= count:
            return f"{prefix}{count + 1 - int(digits)}"
    if len(text) >= 2 and text[0].isalpha() and text[1:].isdigit():
        column = int(text[1:])
        if cols and 1 <= column <= cols:
            return f"{text[0]}{cols + 1 - column}"
    return text


def half_turn_hole_id(hole_id, rows=TERMINAL_ROWS, rail_opposite=RAIL_OPPOSITE):
    """上下翻转孔号：端子行倒序，正负电源轨互换，列号不变。"""
    match = re.fullmatch(r"([A-Z]+)(\d+)", str(hole_id or ""))
    if not match:
        return str(hole_id or "")
    prefix, column = match.groups()
    if len(prefix) == 2:
        prefix = rail_opposite.get(prefix, prefix)
    elif prefix in rows:
        prefix = rows[-1 - rows.index(prefix)]
    return f"{prefix}{column}"


def apply_id_frame(board, frame):
    """就地按 frame 重命名 board["holes"]，返回报告。

    frame 为 natural / mirror / half-turn / mirror+half-turn。
    只改 id，几何、质量门和映射保持不变。
    """
    frame = normalize_frame(frame)
    report = {"frame": frame, "mirror": "mirror" in frame, "half_turn": "half-turn" in frame,
              "renamed": 0}
    spec = board.get("board") if isinstance(board.get("board"), dict) else {}
    if frame == "natural" or not isinstance(board.get("holes"), list):
        board["id_frame"] = report
        return report
    try:
        cols = int(spec.get("cols") or 0)
    except (TypeError, ValueError):
        cols = 0
    rail_counts = {}
    for rail in spec.get("rails") or []:
        if not isinstance(rail, dict):
            continue
        try:
            rail_counts[str(rail["id"])] = int(rail["count"])
        except (KeyError, TypeError, ValueError):
            continue
    rows = TERMINAL_ROWS[: int(spec.get("rows") or len(TERMINAL_ROWS))]
    for hole in board["holes"]:
        if not isinstance(hole, dict):
            continue
        old = hole.get("id")
        new = old
        if report["mirror"]:
            new = mirror_hole_id(new, cols, rail_counts)
        if report["half_turn"]:
            new = half_turn_hole_id(new, rows)
        if new != old:
            hole["id"] = new
            report["renamed"] += 1
    board["id_frame"] = report
    return report
