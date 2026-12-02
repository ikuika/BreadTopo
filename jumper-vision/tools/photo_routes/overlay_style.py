"""Shared overlay and trace rendering parameters for the photo routes.

Pure helpers over a request dict: no GUI state, server or ML dependencies, so
they can be unit-tested and reused without importing the photo_gui server.
"""

from __future__ import annotations

import re

DEFAULT_COLORS = {
    "hole": "#00dc00",
    "label": "#ffff00",
    "endpoint": "#00c800",
    "endpoint_unpaired": "#a0a0a0",
    "exit": "#0080ff",
    "entrance": "#ff0000",
}
DEFAULT_PALETTE = ["#00ff00", "#ffc800", "#ff00ff", "#00ffff", "#ff8000", "#00ff80"]
_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def _normalized_color(value, fallback: str) -> str:
    text = str(value or "")
    return text.lower() if _HEX_COLOR.match(text) else fallback


def _hex_to_bgr(text: str):
    return (int(text[5:7], 16), int(text[3:5], 16), int(text[1:3], 16))


def _int_option(request: dict, key: str, default: int, low: int, high: int) -> int:
    try:
        value = int(round(float(request.get(key, default))))
    except (TypeError, ValueError):
        value = default
    return min(max(value, low), high)


def _trace_style(request: dict, colors: dict) -> dict:
    """追踪线的粗细、配色与线型；只影响叠加图，不改变配对结果。"""
    mode = str(request.get("trace_color_mode") or "palette")
    return {
        "thickness": _int_option(request, "trace_thickness", 3, 1, 10),
        "dash": bool(request.get("trace_dash", False)),
        "reverse": bool(request.get("trace_reverse", True)),
        "reverse_dash": bool(request.get("trace_reverse_dash", True)),
        "failed_dash": bool(request.get("failed_dash", True)),
        "halo": bool(request.get("trace_halo", True)),
        "dash_on": _int_option(request, "trace_dash_on", 6, 1, 40),
        "dash_off": _int_option(request, "trace_dash_off", 4, 1, 40),
        "single": None if mode != "single" else _normalized_color(
            request.get("trace_color"), "#00ff00"),
        "failed_color": _normalized_color(request.get("failed_color"), "#a0a0a0"),
    }


def _overlay_style(request: dict) -> dict:
    """校验前端配色；非法值回退默认，保证渲染与 JSON 记录一致。"""
    raw = request.get("colors")
    raw = raw if isinstance(raw, dict) else {}
    colors = {
        key: _normalized_color(raw.get(key), default)
        for key, default in DEFAULT_COLORS.items()
    }
    palette = request.get("palette")
    palette = palette if isinstance(palette, list) else []
    palette = [
        _normalized_color(value, DEFAULT_PALETTE[index % len(DEFAULT_PALETTE)])
        for index, value in enumerate(palette[:8])
    ]
    if not palette:
        palette = list(DEFAULT_PALETTE)
    try:
        marker = float(request.get("marker_scale", 1.0))
    except (TypeError, ValueError):
        marker = 1.0
    return {
        "colors": colors,
        "palette": palette,
        "marker_scale": min(max(marker, 0.3), 3.0),
        "show_stats": bool(request.get("show_stats", True)),
        "trace": _trace_style(request, colors),
    }