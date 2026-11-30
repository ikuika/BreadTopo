#!/usr/bin/env python3
"""照片识别图形界面：上传自拍照片，查看孔位、端点与配对叠加图。

只使用 Python 标准库的 HTTP 服务，不引入 gradio/flask。识别链路复用仓库现有
模块：board-map 自动孔位 → pose 模型端点 → 分割掩膜配对（seg 路线，加载分割模型）
或 BC/DAgger 策略闭环追踪（bc 路线，复用 bc.tracking 控制器）→
叠加图与孔对 JSON。基础识别路线和可选插件共用照片推理组合与 overlay hooks。
bc 路线的叠加图沿策略实际追踪路径画线，正向、反向以及
未达终点的失败尝试都可单独开关，追踪线的粗细、配色与实线/虚线可在侧栏设置，
叠加选项改动即时重绘。页面按视口高度排版：左侧栏分成“设置滚动区 + 底部固定操作栏”
（开始识别与状态始终可见），结果表在视口下方独立滚动，不需要上下滚整页。board 路线只做孔位识别，不加载端点/分割/策略权重。
侧栏提供 Auto/GPU/CPU 单次推理设备选项；GPU 优先使用 CUDA，也可使用 Intel XPU 后端。
不可用的 GPU 会置灰；--device 只决定默认档位。

“诊断 JSON”按钮导出不含图像的单文件 JSON：上传照片的 SHA-256、本轮实际参数
（含 BC 控制器取值）、逐线轨迹点位与每步得分/朝向/动作、停止原因和未配对端点，
可直接交给 Agent 复核。

模型候选按 registry/model-catalog.json 中显式登记的任务列出。权重路径取自 run，
别名取自 baselines.json；基础路线权重可用 --seg/--pose/--policy 追加，扩展路线由各自插件注册 CLI 参数。

侧栏选项（识别路线、模型、设备、控制器参数、叠加开关、配色）改动后自动存
--prefs 指定的 JSON（默认 ~/.config/mv-photo-gui/prefs.json），重开页面或重启服务
按上次的值回填；“照片倒置”和“方向已确认”是针对当前照片的判断，不保存。权重路径
或设备选项失效时回退到默认值，不会写回配置。

    .venv-xpu/bin/python jumper-vision/tools/photo_gui.py --port 7860

浏览器打开 http://127.0.0.1:7860，拖入照片即可。BC 策略在合成图上训练，
真实照片结果仅供诊断参考。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import os
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
for _path in (TOOLS, ROOT, ROOT / "board-map"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import photo_pipeline  # noqa: E402
import public_models  # noqa: E402
from photo_routes import bc_gui  # noqa: E402
from photo_routes.i18n import PUBLIC_ZH_EN, ZH_EN  # noqa: E402
from photo_pipeline import (  # noqa: E402
    DEFAULT_SEG_IOU, DEVICE_CHOICES, available_devices, resolve_device, round_value,
)
from vision.endpoints import block_pitches  # noqa: E402

_PHOTO_MODELS = None

DEFAULT_COLORS = {
    "hole": "#00dc00",
    "label": "#ffff00",
    "endpoint": "#00c800",
    "endpoint_unpaired": "#a0a0a0",
    "exit": "#0080ff",
    "entrance": "#ff0000",
}
DEFAULT_PALETTE = ["#00ff00", "#ffc800", "#ff00ff", "#00ffff", "#ff8000", "#00ff80"]
_BASE_ROUTES = ("seg", "bc", "board")
_ROUTE_PLUGINS = None
_STATE = {"seg": [], "pose": [], "policy": [], "route_models": {}, "device": "cpu",
          "device_pref": "auto", "auto_device": "cpu", "devices": [], "seg_upright": False,
          "seg_iou": DEFAULT_SEG_IOU, "public_mode": False,
          "routes": _BASE_ROUTES}
# 页面选项持久化。单人本地工具，一份文件供所有浏览器共用，后写覆盖先写；
# 路径在 main() 里由 --prefs 或用户配置目录决定。
_PREFS_PATH = Path.home() / ".config" / "mv-photo-gui" / "prefs.json"
_PREFS_LOCK = threading.Lock()
_PREFS_LIMIT = 8 * 1024
_PIPELINE_LOCK = threading.Lock()
# 最近一次识别的中间结果，供叠加图即时重绘（只保留最新一份）。
_RENDER_LOCK = threading.Lock()
_RENDER_STATE: dict = {"token": None, "data": None}
_HOLE_ID = re.compile(r"^([A-Z]+)(\d+)$")
_HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


def _route_plugins():
    """Load development route extensions only outside the public GUI profile."""
    if _STATE["public_mode"]:
        return ()
    global _ROUTE_PLUGINS
    if not _ROUTE_PLUGINS:
        _ROUTE_PLUGINS = _development_route_plugins()
    return _ROUTE_PLUGINS


def _routes_for(plugins) -> tuple[str, ...]:
    return _BASE_ROUTES + tuple(
        route for plugin in plugins for route in getattr(plugin, "ROUTES", ())
    )


def _route_plugin_for(route: str):
    return next((plugin for plugin in _route_plugins()
                 if route in getattr(plugin, "ROUTES", ())), None)


def _model_api_payload() -> dict:
    payload = {
        "seg": _STATE["seg"], "pose": _STATE["pose"], "policy": _STATE["policy"],
    }
    for plugin in _route_plugins():
        payload.update(plugin.api_models(_STATE))
    return payload


def _allowed_model_paths() -> dict[str, set[str]]:
    allowed = {
        "seg": {item["path"] for item in _STATE["seg"]},
        "pose": {item["path"] for item in _STATE["pose"]},
        "policy": {item["path"] for item in _STATE["policy"]},
    }
    for plugin in _route_plugins():
        allowed.update(plugin.allowed_models(_STATE))
    return allowed


def _profile_prefs(prefs: dict) -> dict:
    if not _STATE["public_mode"]:
        return prefs
    if prefs.get("route") not in _STATE["routes"]:
        prefs["route"] = "seg"
    # Keep only controls present in the base template; this also drops stale
    # preferences from any development-only route without importing its plugin.
    visible_keys = set(re.findall(r'\bid="([^"]+)"', INDEX_HTML)) | {"route"}
    return {key: value for key, value in prefs.items() if key in visible_keys}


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


def _validate_models(route: str, request: dict, allowed: dict, *, routes=None,
                     require_bc_identity: bool = False):
    """请求所需权重必须来自候选列表；board 不加载权重，bc 只在 6 通道时用分割。"""
    if routes is not None and route not in routes:
        raise ValueError("当前 GUI 模式未启用此识别路线")
    if route == "board":
        return
    plugin = _route_plugin_for(route)
    if plugin is not None:
        plugin.validate_model(request, allowed)
        return
    if route == "seg" and request.get("seg_model") not in allowed["seg"]:
        raise ValueError("分割模型不在可选列表内")
    if request.get("pose_model") not in allowed["pose"]:
        raise ValueError("端点模型不在可选列表内")
    if route == "bc":
        bc_gui.validate_models(request, allowed, require_identity=require_bc_identity)


def _default_prefs_path() -> Path:
    """页面选项默认落在用户配置目录（遵循 XDG），不写进仓库。"""
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "mv-photo-gui" / "prefs.json"


def _read_prefs() -> dict:
    try:
        data = json.loads(_PREFS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _clean_prefs(raw) -> dict:
    """只接受扁平标量键值：配置文件不该成为任意 JSON 的落点。"""
    if not isinstance(raw, dict):
        raise ValueError("选项必须是 JSON 对象")
    cleaned: dict = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not key or len(key) > 64:
            raise ValueError(f"选项名不合法：{key!r}")
        if value is None:
            continue
        if not isinstance(value, (str, bool, int, float)):
            raise ValueError(f"选项 {key} 的取值类型不支持")
        cleaned[key] = value
    size = len(json.dumps(cleaned, ensure_ascii=False).encode("utf-8"))
    if size > _PREFS_LIMIT:
        raise ValueError(f"选项内容过大（{size} 字节，上限 {_PREFS_LIMIT}）")
    return cleaned


def _visible_prefs() -> dict:
    return _profile_prefs(_read_prefs())


def _page_html() -> str:
    fragments = {
        "<!-- ROUTE_PLUGIN_CHOICES -->": "",
        "<!-- ROUTE_PLUGIN_FIELDS -->": "",
        "<!-- ROUTE_PLUGIN_SCRIPT -->": "",
    }
    for plugin in _route_plugins():
        for marker, fragment in plugin.page_fragments().items():
            fragments[marker] += fragment
    page = INDEX_HTML
    for marker in (
        "<!-- ROUTE_PLUGIN_CHOICES -->",
        "<!-- ROUTE_PLUGIN_FIELDS -->",
        "<!-- ROUTE_PLUGIN_SCRIPT -->",
    ):
        if marker not in page:
            raise RuntimeError(f"页面缺少扩展挂载点：{marker}")
        page = page.replace(marker, fragments.get(marker, ""), 1)
    translations_map = PUBLIC_ZH_EN if _STATE["public_mode"] else ZH_EN
    translations = json.dumps(translations_map, ensure_ascii=False).replace("</", "<\\/")
    page = page.replace("/* UI_TRANSLATIONS */", translations, 1)
    if _STATE["public_mode"]:
        page = page.replace("<body>", '<body class="public-mode">', 1)
    return _translate_static_markup(page, translations_map)


def _translate_static_markup(page: str, translations_map: dict[str, str] = ZH_EN) -> str:
    """Translate static HTML before it reaches the browser; leave CSS and JS intact."""
    protected = re.compile(r"(<script\b[^>]*>.*?</script\s*>|<style\b[^>]*>.*?</style\s*>)", re.I | re.S)
    attribute = re.compile(
        r'(?P<prefix>\b(?:title|aria-label|alt|placeholder|data-tip)\s*=\s*)'
        r'(?P<quote>[\"\'])(?P<value>.*?)(?P=quote)', re.I | re.S,
    )
    output = []
    for section in protected.split(page):
        if not section or protected.fullmatch(section):
            output.append(section)
            continue
        tokens = re.split(r"(<[^>]+>)", section)
        for index, token in enumerate(tokens):
            if token.startswith("<"):
                def translate_attribute(match):
                    source = html.unescape(match.group("value"))
                    translated = translations_map.get(source)
                    if translated is None:
                        return match.group(0)
                    return (match.group("prefix") + match.group("quote")
                            + html.escape(translated, quote=True) + match.group("quote"))
                tokens[index] = attribute.sub(translate_attribute, token)
                continue
            leading = token[:len(token) - len(token.lstrip())]
            trailing = token[len(token.rstrip()):]
            source = html.unescape(token.strip())
            translated = translations_map.get(source)
            if translated is not None:
                tokens[index] = leading + html.escape(translated, quote=False) + trailing
        output.append("".join(tokens))
    return "".join(output)


def _internal_photo_models():
    """Load development run discovery only when the internal GUI profile is used."""
    global _PHOTO_MODELS
    if _PHOTO_MODELS is None:
        import photo_models

        _PHOTO_MODELS = photo_models
    return _PHOTO_MODELS


def _write_prefs(prefs: dict):
    """原子替换：写到临时文件再 os.replace，避免中断留下半个 JSON。"""
    path = _PREFS_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(
        json.dumps(prefs, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _image_sha256(data_url: str) -> dict:
    """上传照片原始字节的 SHA-256 和长度，导出 JSON 用它对齐图像与结果。"""
    payload = data_url.split(",", 1)[1] if "," in str(data_url) else str(data_url or "")
    if not payload:
        return {"sha256": None, "bytes": None}
    try:
        raw = base64.b64decode(payload, validate=False)
    except Exception:
        return {"sha256": None, "bytes": None}
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def _decode_image(data_url: str):
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url, validate=False)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("无法解码上传的图片，请换 JPG/PNG/WEBP")
    if image.shape[0] < 32 or image.shape[1] < 32:
        raise ValueError("图片尺寸过小")
    return image


def _should_label(hole_id: str) -> bool:
    match = _HOLE_ID.match(str(hole_id))
    if not match:
        return False
    block, column = match.group(1), int(match.group(2))
    if block in ("A", "J") and column % 10 == 0:
        return True
    return block in ("TP", "BP", "TI", "BI") and column in (1, 50)


# Preserve helper imports used by existing callers.
_draw_arrowhead = bc_gui._draw_arrowhead
_draw_polyline = bc_gui._draw_polyline


def _render_overlay(image, board, masks, endpoints, pairs, show: dict,
                    style: dict, route: str = "seg", traces: list | None = None,
                    bc_scale: float = 1.0, failed: list | None = None,
                    visible_pairs: list | None = None,
                    visible_failed: list | None = None,
                    rotation_deg: int = 0, resistors: list | None = None):
    canvas = image.copy()
    height, width = canvas.shape[:2]
    scale = max(0.45, min(1.1, width / 1600.0)) * style["marker_scale"]
    # 大图按宽度再放大线宽：叠加图在浏览器里整体缩小显示，细线会看不见。
    line_scale = max(scale, width / 900.0)
    colors = {key: _hex_to_bgr(value) for key, value in style["colors"].items()}
    palette = [_hex_to_bgr(value) for value in style["palette"]]

    if show.get("masks"):
        for index, mask in enumerate(masks):
            color = palette[index % len(palette)]
            tint = canvas.copy()
            tint[mask] = color
            canvas = cv2.addWeighted(tint, 0.38, canvas, 0.62, 0)

    holes = board["holes"] if board else []
    if show.get("holes") and holes:
        pitches = block_pitches(holes)
        pitch = float(np.median(list(pitches.values()))) if pitches else 12.0
        radius = int(max(2, min(6, round(pitch * 0.13 * style["marker_scale"]))))
        for hole in holes:
            u, v = float(hole["u"]), float(hole["v"])
            if not (0 <= u < width and 0 <= v < height):
                continue
            cv2.circle(canvas, (int(u), int(v)), radius, colors["hole"], -1)
            if show.get("hole_labels") and _should_label(hole["id"]):
                cv2.putText(
                    canvas, str(hole["id"]), (int(u) + radius + 2, int(v) - radius),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * scale, colors["label"], 1, cv2.LINE_AA,
                )

    pair_index = {}
    for order, (first, second) in enumerate(pairs, start=1):
        pair_index[id(first)] = (order, first, second)
        pair_index[id(second)] = (order, first, second)

    for endpoint in endpoints:
        x0, y0, x1, y1 = [int(round(float(value))) for value in endpoint["box"]]
        marked = id(endpoint) in pair_index
        color = colors["endpoint"] if marked else colors["endpoint_unpaired"]
        if show.get("endpoints"):
            cv2.rectangle(canvas, (x0, y0), (x1, y1), color, max(1, int(2 * scale)))
            label = f"E{pair_index[id(endpoint)][0]}" if marked else "E?"
            cv2.putText(
                canvas, label, (x0, max(12, y0 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color, max(1, int(2 * scale)), cv2.LINE_AA,
            )
            if endpoint.get("exit_u") is not None:
                cv2.circle(
                    canvas,
                    (int(endpoint["exit_u"]), int(endpoint["exit_v"])),
                    int(4 * scale), colors["exit"], -1,
                )
            if endpoint.get("u") is not None:
                cv2.circle(
                    canvas, (int(endpoint["u"]), int(endpoint["v"])),
                    int(4 * scale), colors["entrance"], -1,
                )
    if show.get("hole_labels"):
        for endpoint in endpoints:
            if endpoint.get("hole"):
                cv2.putText(
                    canvas, str(endpoint["hole"]),
                    (int(endpoint["u"]) + 6, int(endpoint["v"]) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, colors["label"],
                    max(1, int(2 * scale)), cv2.LINE_AA,
                )

    trace_style = style["trace"]
    if show.get("pairs"):
        for order, (first, second) in enumerate(pairs, start=1):
            if visible_pairs is not None and order - 1 < len(visible_pairs) \
                    and not visible_pairs[order - 1]:
                continue
            single = trace_style["single"] if route == "bc" else None
            color = _hex_to_bgr(single) if single else palette[(order - 1) % len(palette)]
            trace = traces[order - 1] if traces and order - 1 < len(traces) else None
            points = trace["path"] if trace else []
            if route == "bc" and len(points) >= 2:
                label_x, label_y = bc_gui.draw_selected(
                    canvas, trace, color, trace_style, line_scale,
                )
            else:
                start = (int(first["u"]), int(first["v"]))
                end = (int(second["u"]), int(second["v"]))
                cv2.line(canvas, start, end, color, max(1, int(3 * scale)), cv2.LINE_AA)
                label_x = int((start[0] + end[0]) / 2)
                label_y = int((start[1] + end[1]) / 2)
            text = f"W{order} {first.get('hole') or '?'} - {second.get('hole') or '?'}"
            cv2.putText(
                canvas, text, (int(label_x) + 4, int(label_y) - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, color,
                max(1, int(2 * scale)), cv2.LINE_AA,
            )

    if resistors:
        route_plugin = _route_plugin_for(route)
        if route_plugin is not None:
            route_plugin.draw_overlay(canvas, resistors, show, colors, palette, scale)

    if route == "bc" and failed:
        bc_gui.draw_failed(canvas, failed, visible_failed, trace_style,
                           scale, line_scale, _hex_to_bgr)

    method = board["auto"].get("method") if board else "none"
    if route == "board":
        lines = [f"holes {len(holes)} ({method})"]
        if board:
            lines.append(f"align {round_value(board['auto'].get('alignment_score'), 3)}")
            lines.append("needs review" if board.get("needs_review") else "review ok")
    elif _route_plugin_for(route) is not None:
        lines = _route_plugin_for(route).stats_lines(resistors or [], holes, method)
    else:
        lines = [
            f"holes {len(holes)} ({method})",
            f"endpoints {len(endpoints)}",
        ]
        if route == "bc":
            lines.append(f"trace pts {sum(len(trace['path']) for trace in traces or [])}")
            if failed:
                visible_failed_count = sum(
                    1 for index in range(len(failed))
                    if visible_failed is None or index >= len(visible_failed)
                    or visible_failed[index]
                )
                lines.append(f"failed {visible_failed_count}/{len(failed)}")
            if abs(bc_scale - 1.0) > 1e-3:
                lines.append(f"bc scale {bc_scale:.2f}")
        else:
            lines.append(f"masks {len(masks)}")
        lines.append(f"pairs {len(pairs)}")
    if rotation_deg:
        lines.append(f"rotate {rotation_deg:+d}°")
    if style["show_stats"]:
        pad = int(8 * scale)
        box_height = int(18 * scale * len(lines) + 10 * scale)
        overlay = canvas.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + int(190 * scale), pad + box_height),
                      (0, 0, 0), -1)
        canvas = cv2.addWeighted(overlay, 0.55, canvas, 0.45, 0)
        for index, line in enumerate(lines):
            cv2.putText(
                canvas, line, (pad + int(6 * scale), pad + int((index + 1) * 17 * scale)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48 * scale, (255, 255, 255),
                max(1, int(1.5 * scale)), cv2.LINE_AA,
            )
    return canvas


def _encode_png(image) -> str:
    ok, buffer = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("叠加图编码失败")
    return "data:image/png;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def _show_flags(request: dict) -> dict:
    return {
        "holes": bool(request.get("show_holes", True)),
        "hole_labels": bool(request.get("show_labels", True)),
        "endpoints": bool(request.get("show_endpoints", True)),
        "pairs": bool(request.get("show_pairs", True)),
        "masks": bool(request.get("show_masks", False)),
    }


def _bool_list(value):
    if not isinstance(value, list):
        return None
    return [bool(item) for item in value]


def _cache_render(data: dict) -> str:
    token = uuid.uuid4().hex
    with _RENDER_LOCK:
        _RENDER_STATE["token"] = token
        _RENDER_STATE["data"] = data
    return token


def _render_cached(request: dict) -> dict:
    """用缓存的识别结果按当前叠加选项重绘，不再跑模型。"""
    token = str(request.get("render_id") or "")
    with _RENDER_LOCK:
        data = _RENDER_STATE["data"]
        if not token or token != _RENDER_STATE["token"] or data is None:
            raise ValueError("识别结果已过期，请重新识别")
    show = _show_flags(request)
    style = _overlay_style(request)
    overlay = _render_overlay(
        data["image"], data["board"], data["masks"], data["endpoints"],
        data["pairs"], show, style, data["route"], traces=data["traces"],
        bc_scale=data["bc_scale"], failed=data["failed"],
        visible_pairs=_bool_list(request.get("visible_pairs")),
        visible_failed=_bool_list(request.get("visible_failed")),
        rotation_deg=data.get("rotation_deg", 0),
        resistors=data.get("resistors", []),
    )
    return {"ok": True, "overlay": _encode_png(overlay), "overlay_style": style}


def __getattr__(name: str):
    """Keep legacy helper imports working while callers migrate to their owner modules."""
    if name == "photo_models":
        return _internal_photo_models()
    if hasattr(photo_pipeline, name):
        return getattr(photo_pipeline, name)
    return getattr(_internal_photo_models(), name)


def _requested_device(request: dict) -> str:
    return photo_pipeline.requested_device(request, _STATE["device"])


def _seg_iou(request: dict) -> float:
    return photo_pipeline.seg_iou(request, _STATE["seg_iou"])


def recognize(image, request: dict, cache: dict | None = None) -> dict:
    started = time.time()
    render_data = {} if cache is None else cache
    if request.get("seg_upright") is True:
        if _STATE["public_mode"]:
            upright_checkpoint = next(
                (item["path"] for item in _STATE["seg"]
                 if item.get("model_id") == "jumper-seg-b1-v1"), None,
            )
        else:
            upright_checkpoint = _internal_photo_models().run_checkpoint("seg4k-s1280")
    else:
        upright_checkpoint = None
    policy_mask_input = next((item.get("mask_input") for item in _STATE["policy"]
                              if item["path"] == request.get("policy_model")), None)
    result = photo_pipeline.recognize(
        image, request, default_device=_STATE["device"], default_seg_iou=_STATE["seg_iou"],
        upright_seg_checkpoint=upright_checkpoint, render_data=render_data,
        policy_mask_input=policy_mask_input,
    )
    style = _overlay_style(request)
    overlay = _render_overlay(
        image, render_data["board"], render_data["masks"], render_data["endpoints"],
        render_data["pairs"], _show_flags(request), style, render_data["route"],
        traces=render_data["traces"], bc_scale=render_data["bc_scale"],
        failed=render_data["failed"], rotation_deg=render_data["rotation_deg"],
        resistors=render_data["resistors"],
    )
    result["input"].update(_image_sha256(request.get("image") or ""))
    result["overlay"] = _encode_png(overlay)
    result["overlay_style"] = style
    result["stats"]["elapsed_ms"] = int((time.time() - started) * 1000)
    return result


INDEX_HTML = r"""
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MV 跳线识别</title>
<style>
:root{
  --bg:#0b0d12;
  --surface:#12151c;
  --surface-2:#171b24;
  --surface-3:#1e232e;
  --line:#262d3b;
  --line-soft:#1d2330;
  --text:#e8ecf4;
  --muted:#8e99ac;
  --dim:#69738a;
  --accent:#5b8dff;
  --accent-dim:#182541;
  --ok:#37c98a;
  --warn:#e8b04b;
  --err:#ef6a6a;
  --r:9px;
  --r-lg:13px;
}
*,*::before,*::after{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--text);height:100vh;height:100dvh;
display:flex;flex-direction:column;overflow:hidden;
font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Noto Sans CJK SC",
"Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}
.hidden{display:none!important}

/* ---------- header ---------- */
header{flex:0 0 auto;display:flex;align-items:center;gap:10px;padding:0 16px;height:50px;
border-bottom:1px solid var(--line);background:linear-gradient(180deg,#141821,#11141b)}
.brand{display:flex;align-items:center;gap:10px;min-width:0}
.logo{width:26px;height:26px;flex:0 0 auto;display:grid;place-items:center;border-radius:7px;
background:var(--accent-dim);border:1px solid #2b3d63;color:#9dbaff}
.logo svg{width:15px;height:15px}
header h1{margin:0;font-size:14px;font-weight:650;letter-spacing:.01em;white-space:nowrap}
.pill{font-size:10.5px;line-height:1;padding:3px 7px;border-radius:999px;color:#9fb6dc;
background:#182237;border:1px solid #26344e;white-space:nowrap}
.language-picker{display:flex;align-items:center;gap:7px;margin-left:auto;color:var(--dim);font-size:11px}
.language-picker select{background:var(--surface-2);color:var(--text);border:1px solid var(--line);
border-radius:7px;padding:5px 8px;font:inherit;color-scheme:dark}

/* ---------- layout ---------- */
main{flex:1 1 auto;min-height:0;display:grid;grid-template-columns:340px minmax(0,1fr);
grid-template-rows:minmax(0,1fr);gap:12px;padding:12px 16px 14px;width:100%;
max-width:1780px;margin:0 auto}
@media(max-width:1220px){main{grid-template-columns:300px minmax(0,1fr)}}

/* ---------- sidebar ---------- */
.panel{display:flex;flex-direction:column;min-height:0;background:var(--surface);
border:1px solid var(--line);border-radius:var(--r-lg);overflow:hidden}
.panel-scroll{flex:1 1 auto;min-height:0;overflow-y:scroll;overscroll-behavior:contain;
padding:14px 11px 16px 14px;scrollbar-width:thin;scrollbar-color:#46536d transparent}
.panel-scroll::-webkit-scrollbar{width:11px}
.panel-scroll::-webkit-scrollbar-track{background:transparent}
.panel-scroll::-webkit-scrollbar-thumb{background:#46536d;border-radius:9px;
border:3px solid var(--surface);min-height:36px}
.panel-scroll::-webkit-scrollbar-thumb:hover{background:#5c6b88}
.panel-foot{flex:0 0 auto;padding:12px 14px 13px;border-top:1px solid var(--line);
background:linear-gradient(180deg,#141821,#101319)}

.sec{padding-top:12px;margin-top:12px;border-top:1px solid var(--line-soft)}
.sec:first-child{padding-top:0;margin-top:0;border-top:0}
.sec-h{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0 0 9px;
font-size:11px;font-weight:650;letter-spacing:.07em;color:var(--dim)}

/* ---------- subview (侧栏二级页) ---------- */
.nav-list{display:flex;flex-direction:column;gap:4px;margin-top:10px}
.nav-row{display:flex;align-items:center;justify-content:space-between;gap:8px;width:100%;
padding:7px 10px;border:1px solid var(--line-soft);border-radius:8px;background:var(--surface-2);
color:var(--text);font-family:inherit;font-size:12px;text-align:left;cursor:pointer;transition:.14s}
.nav-row:hover{background:#1a1f2a;border-color:#333d50}
.nav-row .nav-go{color:var(--dim);font-size:15px;line-height:1;flex:0 0 auto}
.nav-row:hover .nav-go{color:var(--text)}
.subview{display:flex;flex-direction:column;min-height:0}
.subview.hidden{display:none}
.subview-h{display:flex;align-items:center;gap:9px;margin:0 0 12px}
.subview-h .back{display:inline-flex;align-items:center;gap:2px;padding:4px 9px 4px 7px;
border:1px solid var(--line);border-radius:7px;background:var(--surface-2);color:var(--muted);
font-family:inherit;font-size:11.5px;cursor:pointer;transition:.14s;flex:0 0 auto}
.subview-h .back:hover{color:var(--text);background:var(--surface-3);border-color:#3a465c}
.subview-h span{font-size:12.5px;font-weight:650;letter-spacing:.02em;min-width:0;
overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.subview-body{flex:1 1 auto;min-height:0}

/* ---------- 参数说明 ---------- */
.info{display:inline-flex;align-items:center;justify-content:center;width:13px;height:13px;
margin-left:5px;border:1px solid #4a5570;border-radius:50%;color:#8e99ac;
font-size:9px;font-style:normal;font-weight:700;line-height:1;cursor:help;
vertical-align:-1px;flex:0 0 auto;user-select:none;transition:.14s}
.info:hover,.info:focus-visible{border-color:var(--accent);color:#c3d6ff;
background:#182541;outline:none}
.tip{position:fixed;z-index:80;width:max-content;max-width:238px;padding:8px 10px;
border:1px solid #38425a;border-radius:8px;background:#1b2130;color:#dbe3f0;
font-size:11.5px;line-height:1.55;letter-spacing:.01em;text-align:left;
box-shadow:0 12px 32px -14px rgba(0,0,0,.95);pointer-events:none}
.tip[hidden]{display:none}

/* ---------- segmented controls ---------- */
.seg{display:grid;gap:6px}
.route{grid-template-columns:repeat(4,1fr)}
body.public-mode .route{grid-template-columns:repeat(3,1fr)}
.device-seg{grid-template-columns:repeat(auto-fit,minmax(0,1fr))}
.seg label{position:relative;display:block;cursor:pointer}
.seg input{position:absolute;inset:0;width:100%;height:100%;opacity:0;margin:0;cursor:pointer}
.seg .rcard{display:flex;flex-direction:column;align-items:center;gap:1px;padding:8px 4px 9px;
border-radius:var(--r);border:1px solid var(--line);background:var(--surface-2);transition:.15s}
.seg .rcard b{font-size:12.5px;font-weight:650;letter-spacing:.02em}
.seg .rcard em{font-style:normal;font-size:10px;color:var(--dim);line-height:1.3;text-align:center}
.seg label:hover .rcard{border-color:#3a465c;background:#1a1f2a}
.seg input:checked + .rcard{border-color:var(--accent);background:var(--accent-dim);
box-shadow:inset 0 0 0 1px rgba(91,141,255,.55)}
.seg input:checked + .rcard em{color:#a8bfe8}
.seg input:focus-visible + .rcard{box-shadow:0 0 0 3px rgba(91,141,255,.3)}
.seg input:disabled + .rcard{opacity:.4;border-style:dashed;cursor:not-allowed}
.seg input:disabled + .rcard em{color:#b98b8b}
.seg label:has(input:disabled):hover .rcard{border-color:var(--line);background:var(--surface-2)}

/* ---------- form bits ---------- */
.cond{margin-top:8px}
.flabel{display:block;font-size:11.5px;color:var(--dim);margin-bottom:5px;line-height:1.35}
.hintline{font-size:10.5px;color:var(--dim);margin-top:5px;line-height:1.4}
.sel{position:relative}
.sel select{width:100%;appearance:none;-webkit-appearance:none;font-family:inherit;
background:var(--surface-2);color:var(--text);border:1px solid var(--line);border-radius:8px;
padding:7px 28px 7px 9px;font-size:12.5px;cursor:pointer;transition:.15s;color-scheme:dark;
text-overflow:ellipsis}
.sel select optgroup{background:#151a23;color:var(--dim);font-size:11.5px;font-style:normal}
.sel select option{background:#151a23;color:var(--text);font-size:12.5px;padding:4px 6px}
.sel select:hover{border-color:#3a465c}
.sel::after{content:"";position:absolute;right:10px;top:50%;width:6px;height:6px;pointer-events:none;
border-right:1.5px solid var(--dim);border-bottom:1.5px solid var(--dim);
transform:translateY(-70%) rotate(45deg)}
.sel.sm{width:112px;flex:0 0 auto}
select:focus-visible,input:focus-visible,button:focus-visible,a:focus-visible{
outline:2px solid rgba(91,141,255,.75);outline-offset:1px}
select:focus-visible{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(91,141,255,.18)}

.field{margin:0 0 11px}
.field:last-child{margin-bottom:0}
.field-top{display:flex;align-items:baseline;justify-content:space-between;gap:8px;margin-bottom:4px}
.field-top label,.field-top span.lbl{font-size:11.5px;color:var(--muted)}
.val{font-size:11px;color:var(--text);background:var(--surface-3);border:1px solid var(--line-soft);
border-radius:5px;padding:1px 6px;min-width:40px;text-align:center;font-variant-numeric:tabular-nums}

input[type=range]{width:100%;height:16px;margin:0;background:transparent;cursor:pointer;
-webkit-appearance:none;appearance:none}
input[type=range]::-webkit-slider-runnable-track{height:4px;border-radius:999px;
background:linear-gradient(90deg,#2f3b52,#232b3a)}
input[type=range]::-webkit-slider-thumb{-webkit-appearance:none;width:14px;height:14px;margin-top:-5px;
border-radius:50%;background:#dee6f5;border:1px solid #93a2bc;box-shadow:0 1px 3px rgba(0,0,0,.55);
transition:.12s}
input[type=range]:hover::-webkit-slider-thumb{background:#fff}
input[type=range]:active::-webkit-slider-thumb{transform:scale(1.08)}
input[type=range]:focus-visible::-webkit-slider-thumb{box-shadow:0 0 0 4px rgba(91,141,255,.35)}
input[type=range]::-moz-range-track{height:4px;border-radius:999px;background:#2a3344}
input[type=range]::-moz-range-thumb{width:13px;height:13px;border-radius:50%;background:#dee6f5;
border:1px solid #93a2bc}

input[type=checkbox]{-webkit-appearance:none;appearance:none;flex:0 0 auto;width:15px;height:15px;
margin:0;border:1px solid #3a4459;border-radius:4px;background:var(--surface-3);cursor:pointer;
transition:.14s}
input[type=checkbox]:hover{border-color:#4c5a75}
input[type=checkbox]:checked{background-color:var(--accent);border-color:var(--accent);
background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 16 16' fill='none' stroke='%23ffffff' stroke-width='2.4' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M3.6 8.4l3 3 5.8-6.6'/%3E%3C/svg%3E");
background-size:11px 11px;background-position:center;background-repeat:no-repeat}
input[type=checkbox]:focus-visible{outline:2px solid rgba(91,141,255,.6);outline-offset:1px}

input[type=color]{-webkit-appearance:none;appearance:none;width:30px;height:22px;padding:0;
border:1px solid var(--line);border-radius:6px;background:var(--surface-3);cursor:pointer}
input[type=color]::-webkit-color-swatch-wrapper{padding:2px}
input[type=color]::-webkit-color-swatch{border:0;border-radius:4px}
input[type=color]::-moz-color-swatch{border:0;border-radius:4px}

.num{width:46px;background:var(--surface-2);color:var(--text);border:1px solid var(--line);
border-radius:6px;padding:3px 5px;font-size:11.5px;font-family:inherit;text-align:center;
font-variant-numeric:tabular-nums}
.num:focus{outline:none;border-color:var(--accent)}

.check{display:flex;align-items:center;gap:7px;font-size:12px;color:var(--text);margin:7px 0;cursor:pointer}
.check .note{font-size:11px;color:var(--dim);margin-left:auto;text-align:right}
.row{display:flex;align-items:center;justify-content:space-between;gap:8px;font-size:11.5px;
color:var(--muted);margin:9px 0}
.row:first-child{margin-top:0}

.box-body{padding:10px}

/* ---------- toggles ---------- */
.tg-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px}
/* 主界面的六个图层开关走三列，1366×768 下整栏才能一屏放下 */
.tg-grid.tg-3{grid-template-columns:repeat(3,1fr)}
.tg-grid.tg-3 .tg{padding:6px 6px;gap:5px}
.tg-grid.tg-3 .tg span{font-size:11.5px}
.tg{display:flex;align-items:center;gap:7px;padding:6px 8px;border-radius:8px;
border:1px solid var(--line-soft);background:var(--surface-2);font-size:12px;cursor:pointer;
transition:.14s;user-select:none;min-width:0}
.tg span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.tg:hover{background:#1a1f2a;border-color:#333d50}
.tg:has(input:checked){background:#182338;border-color:#2f4a7d}
.tg input:not(:checked) ~ span{color:var(--muted)}
.sw{width:8px;height:8px;border-radius:2px;flex:0 0 auto;box-shadow:0 0 0 1px rgba(255,255,255,.14) inset}

.color-grid{display:grid;grid-template-columns:1fr 1fr;gap:5px 10px;margin-bottom:10px}
.color-grid label{display:flex;align-items:center;justify-content:space-between;gap:8px;
font-size:11.5px;color:var(--muted)}
.palette-row{display:flex;gap:6px;flex-wrap:wrap;margin:6px 0 4px}

button{font-family:inherit}
#run{width:100%;padding:10px 12px;border:0;border-radius:10px;color:#fff;font-size:13.5px;
font-weight:650;letter-spacing:.02em;cursor:pointer;
background:linear-gradient(180deg,#6d99ff,#4a7cf0);
box-shadow:inset 0 1px 0 rgba(255,255,255,.2),0 6px 16px -8px rgba(91,141,255,.95);
transition:.15s}
#run:hover:not(:disabled){filter:brightness(1.06);transform:translateY(-1px)}
#run:active:not(:disabled){transform:none;filter:brightness(.96)}
#run:disabled{opacity:.5;cursor:not-allowed;box-shadow:none;transform:none}
.mini{width:auto;margin-top:9px;padding:5px 10px;border-radius:7px;border:1px solid var(--line);
background:var(--surface-2);color:var(--muted);font-size:11.5px;cursor:pointer;transition:.14s}
.mini:hover{color:var(--text);background:var(--surface-3);border-color:#3a465c}

.status{display:flex;align-items:flex-start;gap:7px;margin:9px 0 0;font-size:11.5px;
line-height:1.45;color:var(--dim);word-break:break-word}
.status::before{content:"";flex:0 0 auto;width:6px;height:6px;border-radius:50%;margin-top:5px;
background:var(--dim);transition:.2s}
.status[data-kind=ok]{color:#8fc9ac}
.status[data-kind=ok]::before{background:var(--ok);box-shadow:0 0 6px rgba(55,201,138,.7)}
.status[data-kind=err]{color:#f0a0a0}
.status[data-kind=err]::before{background:var(--err);box-shadow:0 0 6px rgba(239,106,106,.7)}
.status[data-kind=busy]{color:#a8bfe8}
.status[data-kind=busy]::before{background:var(--accent);animation:pulse 1.1s ease-in-out infinite}
@keyframes pulse{50%{opacity:.25}}

/* ---------- viewer ---------- */
.viewer{display:flex;flex-direction:column;gap:8px;min-width:0;min-height:0;overflow:hidden}
.stage{position:relative;flex:1 1 auto;min-height:220px;display:flex;align-items:center;
justify-content:center;overflow:hidden;border:1px solid var(--line);border-radius:var(--r-lg);
background:
 linear-gradient(rgba(255,255,255,.018) 1px,transparent 1px) 0 0/32px 32px,
 linear-gradient(90deg,rgba(255,255,255,.018) 1px,transparent 1px) 0 0/32px 32px,
 radial-gradient(circle at 50% 42%,rgba(91,141,255,.055),transparent 62%),#0a0c11}
.stage img{max-width:100%;max-height:100%;display:none;transform-origin:0 0;
cursor:grab;user-select:none;-webkit-user-drag:none;will-change:transform;
box-shadow:0 18px 50px -20px rgba(0,0,0,.9)}
.stage img.visible{display:block}
.stage img:active{cursor:grabbing}

.zoom-tools{position:absolute;right:10px;top:10px;z-index:3;display:flex;align-items:center;gap:2px;
background:rgba(12,15,21,.82);border:1px solid var(--line);border-radius:9px;padding:3px;
font-size:11.5px;color:var(--muted);user-select:none;backdrop-filter:blur(6px);
box-shadow:0 6px 18px -10px rgba(0,0,0,.9)}
.zoom-tools button{width:26px;height:24px;margin:0;padding:0;border:0;border-radius:6px;
background:transparent;color:var(--text);font-size:14px;font-weight:600;line-height:1;cursor:pointer;
transition:.12s}
.zoom-tools button:hover{background:var(--surface-3)}
.zoom-tools #zoomReset{width:auto;padding:0 7px;font-size:11.5px;color:var(--muted)}
.zoom-tools #zoomReset:hover{color:var(--text)}
.zoom-tools #pickPhoto,.zoom-tools #toggleRaw{width:auto;display:inline-flex;align-items:center;
gap:5px;padding:0 9px 0 7px;font-size:11.5px;font-weight:500;color:#9dbaff}
.zoom-tools #pickPhoto svg,.zoom-tools #toggleRaw svg{width:13px;height:13px;flex:0 0 auto}
.zoom-tools #pickPhoto:hover,.zoom-tools #toggleRaw:hover{background:#1e3255;color:#c3d6ff}
/* 正在看原图时按钮保持高亮，避免忘了自己看的是哪一层 */
.zoom-tools #toggleRaw.on{background:#233457;color:#cfe0ff;
box-shadow:inset 0 0 0 1px rgba(91,141,255,.55)}
.zoom-tools .zoom-label{min-width:40px;text-align:center;color:var(--text);
font-variant-numeric:tabular-nums}
.zoom-tools .zoom-pos{min-width:62px;padding-right:5px;text-align:right;color:var(--dim);
font-variant-numeric:tabular-nums}
.zoom-sep{width:1px;height:14px;background:var(--line);margin:0 3px}

.placeholder{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
justify-content:center;gap:7px;padding:24px;text-align:center;cursor:pointer}
.ph-ico{width:40px;height:40px;color:#2f394b;transition:.16s}
.ph-title{font-size:13px;color:#6b7688;font-weight:500}
.ph-sub{font-size:11.5px;color:#4d5666;max-width:320px;line-height:1.5}
.ph-cta{pointer-events:none;margin-top:6px;padding:6px 16px;border-radius:8px;
border:1px solid #2b3d63;background:var(--accent-dim);color:#9dbaff;font-size:12px;font-weight:600}
/* 空态画布本身就是上传目标，拖文件经过时整块高亮 */
.stage.drop-ready{border-color:var(--accent);box-shadow:inset 0 0 0 1px rgba(91,141,255,.5)}
.stage.drop-ready .ph-ico{color:var(--accent)}
.stage.drop-ready .ph-cta{background:#1e3255;border-color:#3a5cad;color:#c3d6ff}
/* 已经有图时拖入：左侧虚线框删掉后没有别的提示，这里盖一层说清楚松手会发生什么 */
.stage:has(img.visible).drop-ready::after{content:"松手替换照片";position:absolute;inset:0;z-index:2;
display:flex;align-items:center;justify-content:center;pointer-events:none;
background:rgba(9,11,16,.58);backdrop-filter:blur(2px);border-radius:var(--r-lg);
color:#c3d6ff;font-size:13px;font-weight:600;letter-spacing:.02em}

.busy{position:absolute;inset:0;z-index:4;display:flex;flex-direction:column;align-items:center;
justify-content:center;gap:12px;background:rgba(9,11,16,.72);backdrop-filter:blur(3px);
font-size:12px;color:#a8bfe8}
.ring{width:34px;height:34px;border-radius:50%;border:3px solid #262d3b;border-top-color:var(--accent);
animation:spin .85s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
@media(prefers-reduced-motion:reduce){
 .ring{animation-duration:2.4s}
 .status[data-kind=busy]::before{animation:none}
 #run{transition:none}
}

/* ---------- dock ---------- */
.dock{flex:0 0 auto;display:flex;flex-direction:column;gap:6px;min-width:0}
.dock-row{display:flex;align-items:center;gap:8px;min-width:0}
.stats{display:flex;gap:5px;flex:1 1 auto;min-width:0;overflow-x:auto;scrollbar-width:none;
padding-bottom:1px}
.stats::-webkit-scrollbar{height:0}
.stat{flex:0 0 auto;display:inline-flex;align-items:baseline;gap:5px;background:var(--surface);
border:1px solid var(--line-soft);border-radius:7px;padding:3px 8px;font-size:10.5px;
color:var(--dim);white-space:nowrap}
.stat b{font-size:11.5px;font-weight:600;color:var(--text);font-variant-numeric:tabular-nums}
.actions{display:flex;gap:6px;flex:0 0 auto;margin-left:auto}
.ghost{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border-radius:8px;
border:1px solid var(--line);background:var(--surface);color:var(--text);font-size:11.5px;
text-decoration:none;cursor:pointer;white-space:nowrap;transition:.14s}
.ghost:hover{background:var(--surface-3);border-color:#3a465c}
.ghost svg{width:12px;height:12px;opacity:.75;flex:0 0 auto}
.ghost.disabled{opacity:.35;pointer-events:none}
.warnings:empty{display:none}
.warn-item{display:flex;gap:7px;background:#221b0f;border:1px solid #46381a;color:#e5c07e;
border-radius:8px;padding:6px 10px;font-size:11.5px;line-height:1.45;margin-top:5px}
.warn-item::before{content:"!";font-weight:700;flex:0 0 auto;opacity:.8}

/* ---------- results ---------- */
.results{flex:0 0 auto;display:flex;flex-direction:column;min-height:0;background:var(--surface);
border:1px solid var(--line);border-radius:var(--r-lg);overflow:hidden;
height:clamp(150px,30vh,300px)}
/* 空态不占位：没有结果时整块收起，画布吃满，避免首屏出现空表壳 */
.results:not(.has-results){display:none}
/* 收起时只留 tab 行，高度不被 clamp 撑开 */
.results.collapsed{height:auto}
.tabs{flex:0 0 auto;display:flex;align-items:center;gap:4px;padding:7px 10px;
border-bottom:1px solid var(--line-soft);background:var(--surface)}
.tabs button{display:inline-flex;align-items:center;gap:6px;padding:5px 9px;border:1px solid transparent;
border-radius:7px;background:transparent;color:var(--muted);font-size:11.5px;font-weight:500;
cursor:pointer;transition:.14s;white-space:nowrap}
.tabs button:hover{background:var(--surface-2);color:var(--text)}
.tabs button.on{background:var(--surface-3);border-color:var(--line);color:var(--text)}
.tabs #toggleResults{margin-left:auto;color:var(--dim);font-weight:400}
.tabs #toggleResults:hover{color:var(--text);background:transparent}
.tab-count{font-size:10px;min-width:16px;padding:0 4px;line-height:15px;text-align:center;
border-radius:999px;background:var(--surface-3);color:var(--dim);font-variant-numeric:tabular-nums}
.tab-count.zero{display:none}
.tabs button.on .tab-count{background:#233457;color:#a8bfe8}
/* 结果区高度固定，行数变化只在内部滚动，不改画布高度 */
.results-body{flex:1 1 auto;min-height:0;overflow:auto;overscroll-behavior:contain}
.results.collapsed .results-body{display:none}
.results-body::-webkit-scrollbar{width:11px;height:11px}
.results-body::-webkit-scrollbar-track{background:transparent}
.results-body::-webkit-scrollbar-thumb{background:#46536d;border-radius:9px;
border:3px solid var(--surface)}
.results-body{scrollbar-width:thin;scrollbar-color:#46536d transparent}
table{width:100%;border-collapse:separate;border-spacing:0;font-size:12px}
th,td{text-align:left;padding:7px 12px;border-bottom:1px solid var(--line-soft);vertical-align:middle}
th{position:sticky;top:0;z-index:1;background:var(--surface-2);color:var(--dim);font-weight:600;
font-size:10.5px;letter-spacing:.04em;white-space:nowrap}
td{font-variant-numeric:tabular-nums}
tbody tr:hover td{background:rgba(91,141,255,.055)}
tbody tr:last-child td{border-bottom:0}
td .vis{margin:0}
.dot{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:7px;
vertical-align:baseline;box-shadow:0 0 0 1px rgba(255,255,255,.16) inset}
.muted{color:var(--dim)}
.bad{color:var(--warn)}

/* ---------- responsive ---------- */
@media(max-width:1080px){
 body{height:auto;overflow:auto}
 main{grid-template-columns:1fr;padding:10px 12px 18px;gap:10px}
 .viewer{order:-1}
 .stage{flex:0 0 auto;height:52vh;min-height:300px}
 .panel{overflow:visible;max-height:none}
 .panel-scroll{overflow:visible;max-height:none}
 .panel-foot{position:sticky;bottom:0;z-index:5;backdrop-filter:blur(8px)}
 /* 单列时整页可滚，结果表不必再限高，让它自然展开 */
 .results{height:auto}
 .results-body{overflow:visible}
 .actions{margin-left:0}
 .dock-row{flex-wrap:wrap}
}
@media(max-width:520px){
 .language-picker span{display:none}
 .language-picker select{max-width:82px;padding:4px 5px}
 .brand{gap:6px}
 .route{grid-template-columns:repeat(2,1fr)}
 .route .rcard em{display:none}
 .tg-grid{grid-template-columns:1fr}
 .ghost span{display:none}
 .ghost{padding:6px 8px}
}
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="logo" aria-hidden="true">
      <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
           stroke-linecap="round" stroke-linejoin="round">
        <circle cx="6" cy="6" r="2.3"/><circle cx="18" cy="18" r="2.3"/>
        <path d="M8.1 7.7c3.9 1.3 3.8 6.9 7.8 8.6"/>
      </svg>
    </span>
    <h1>MV 跳线识别</h1>
    <span class="pill">本地推理</span>
  </div>
  <label class="language-picker" for="language"><span>Language</span>
    <select id="language" aria-label="Language">
      <option value="en" selected>English</option>
      <option value="zh">中文</option>
    </select>
  </label>
</header>
<main>
  <aside class="panel">
    <div class="panel-scroll">
      <div id="panelMain">
      <section class="sec">
        <div class="sec-h">识别路线</div>
        <div class="seg route" id="routeSeg" role="radiogroup" aria-label="识别路线">
          <label>
            <input type="radio" name="route" value="seg" checked>
            <span class="rcard"><b>seg</b><em>分割掩膜配对</em></span>
          </label>
          <label>
            <input type="radio" name="route" value="bc">
            <span class="rcard"><b>bc</b><em>策略闭环追踪</em></span>
          </label>
          <label>
            <input type="radio" name="route" value="board">
            <span class="rcard"><b>board</b><em>仅孔位识别</em></span>
          </label>
          <!-- ROUTE_PLUGIN_CHOICES -->
        </div>

        <div id="deviceGroup" class="cond">
          <span class="flabel">推理设备</span>
          <div class="seg device-seg" id="deviceSeg" role="radiogroup" aria-label="推理设备"></div>
          <div class="hintline" id="deviceHint">自动按可用性选择</div>
        </div>

        <div id="segGroup" class="cond">
          <label class="flabel" for="segModel">分割模型（掩膜叠加 / seg 配对证据）</label>
          <div class="sel"><select id="segModel"></select></div>
        </div>
        <div id="poseGroup" class="cond">
          <label class="flabel" for="poseModel">端点模型</label>
          <div class="sel"><select id="poseModel"></select></div>
        </div>
        <!-- ROUTE_PLUGIN_FIELDS -->
<!-- BC_MODEL_FIELDS -->
        <div id="pairModeGroup" class="cond">
          <label class="flabel" for="pairMode">配对方式</label>
          <div class="sel"><select id="pairMode">
            <option value="evidence">综合匹配：每个掩膜最多关联两个端点，并参考连线贴合度配对</option>
            <option value="nearest">最近掩膜：按端点与掩膜的距离进行分配</option>
          </select></div>
        </div>

        <div class="nav-list">
          <button class="nav-row" type="button" data-view="bc" id="navBc">
            <span>BC 追踪参数</span><span class="nav-go">&rsaquo;</span></button>
          <button class="nav-row" type="button" data-view="params" id="navParams">
            <span>识别参数</span><span class="nav-go">&rsaquo;</span></button>
          <button class="nav-row" type="button" data-view="trace" id="navTrace">
            <span>追踪线样式</span><span class="nav-go">&rsaquo;</span></button>
          <button class="nav-row" type="button" data-view="style" id="navStyle">
            <span>颜色与调试</span><span class="nav-go">&rsaquo;</span></button>
        </div>
      </section>

      <section class="sec">
        <div class="sec-h">叠加显示</div>
        <div class="tg-grid tg-3">
          <label class="tg"><input id="showHoles" type="checkbox" checked>
            <i class="sw" data-swatch="hole"></i><span>孔位</span></label>
          <label class="tg"><input id="showLabels" type="checkbox" checked>
            <i class="sw" data-swatch="label"></i><span>孔号</span></label>
          <label class="tg"><input id="showEndpoints" type="checkbox" checked>
            <i class="sw" data-swatch="endpoint"></i><span id="showEndpointsText">端点</span></label>
          <label class="tg" id="maskLayer"><input id="showMasks" type="checkbox">
            <i class="sw" data-swatch="mask"></i><span>掩膜</span></label>
          <label class="tg" id="pairLayer"><input id="showPairs" type="checkbox" checked>
            <i class="sw" data-swatch="pair"></i><span id="pairLayerText">配对线</span></label>
          <label class="tg"><input id="showStats" type="checkbox" checked>
            <i class="sw" data-swatch="stats"></i><span>统计框</span></label>
        </div>
      </section>
      </div>
<!-- BC_CONTROLLER_PANEL -->
      <div class="subview hidden" id="viewParams">
        <div class="subview-h">
          <button class="back" type="button" aria-label="返回主界面">&lsaquo; 返回</button>
          <span>识别参数</span>
        </div>
        <div class="subview-body">
            <div id="modelParams">
              <div class="field" id="confField">
                <div class="field-top">
                  <label for="conf" id="confLabel"><span id="confLabelText">端点置信度</span><i class="info" tabindex="0" data-tip="检测结果至少要达到此置信度才会保留。调低可能找回较暗或不明显的目标，但也可能增加误检。">i</i></label>
                  <span class="val" id="confVal">0.25</span>
                </div>
                <input id="conf" type="range" min="0.05" max="0.9" step="0.05" value="0.25">
              </div>
              <div class="field" id="segConfField">
                <div class="field-top">
                  <label for="segConf">分割置信度<i class="info" tabindex="0" data-tip="线掩膜至少要达到此置信度才会保留。调低可能找回较细或较暗的线路，也可能增加误检；板面纹理被识别成线路时可调高。">i</i></label>
                  <span class="val" id="segConfVal">0.25</span>
                </div>
                <input id="segConf" type="range" min="0.05" max="0.9" step="0.05" value="0.25">
                <label class="check"><input id="segUpright" type="checkbox"><span>自动纠正 B1 分割方向<i class="info" tabindex="0" data-tip="B1 分割模型按横向摆放的面包板训练。若照片中的孔列接近竖直，会先临时旋转图像再分割，并将结果映射回原图。仅适用于 seg4k-s1280，且需要使用 lattice 孔位识别并确认列锚点。">i</i></span></label>
              </div>
              <div class="field">
                <div class="field-top">
                  <label for="imgsz">推理尺寸<i class="info" tabindex="0" data-tip="推理时将图像最长边缩放到此尺寸。增大可保留更多细节，但会增加耗时和显存占用；模型训练尺度为 1280。">i</i></label>
                  <span class="val" id="imgszVal">1280</span>
                </div>
                <input id="imgsz" type="range" min="640" max="1600" step="160" value="1280">
              </div>
              <div class="field" id="radiusField">
                <div class="field-top">
                  <label for="radius">掩膜搜索半径<i class="info" tabindex="0" data-tip="在端点周围此半径内查找对应的线路掩膜。端点定位偏差较大时可调大；若容易关联到相邻线路，可调小。">i</i></label>
                  <span class="val" id="radiusVal">25 px</span>
                </div>
                <input id="radius" type="range" min="10" max="80" step="5" value="25">
              </div>
            </div>
            <label class="check"><input id="flip" type="checkbox">板面 A 端位于照片右侧</label>
            <label class="check"><input id="confirm" type="checkbox" checked>已确认板面方向（A 端在左侧）</label>
            <div class="field">
              <div class="field-top">
                <label for="orientation">孔号方向<i class="info" tabindex="0" data-tip="设置孔号在面包板上的排列方向。自动模式会参考板面端标和端点分布；如果孔号起始端判断错误，可在此手动调整方向。">i</i></label>
              </div>
              <div class="sel"><select id="orientation">
                <option value="auto" selected>自动判断（参考端标）</option>
                <option value="natural">保持当前方向</option>
                <option value="mirror">左右镜像</option>
                <option value="half-turn">上下翻转</option>
                <option value="mirror+half-turn">旋转 180°</option>
              </select></div>
            </div>
            <div class="field">
              <div class="field-top">
                <label for="columnShift">孔号列偏移<i class="info" tabindex="0" data-tip="将整组孔号列相对识别出的板孔列统一平移。若孔号整体错开，可调整此值；正数使列号增大，负数使列号减小。">i</i></label>
                <span class="val" id="columnShiftVal">0 列</span>
              </div>
              <input id="columnShift" type="range" min="-3" max="3" step="1" value="0">
            </div>

        </div>
      </div>
<!-- BC_TRACE_PANEL -->
      <div class="subview hidden" id="viewStyle">
        <div class="subview-h">
          <button class="back" type="button" aria-label="返回主界面">&lsaquo; 返回</button>
          <span>颜色与调试</span>
        </div>
        <div class="subview-body">
            <div class="color-grid">
              <label>孔位 <input id="colorHole" type="color" value="#00dc00"></label>
              <label>孔号 <input id="colorLabel" type="color" value="#ffff00"></label>
              <label>端点 <input id="colorEndpoint" type="color" value="#00c800"></label>
              <label>未配对 <input id="colorUnpaired" type="color" value="#a0a0a0"></label>
              <label><span>出线点<i class="info" tabindex="0" data-tip="端点模型预测的电线与端子连接处位置；追踪从这里开始。">i</i></span> <input id="colorExit" type="color" value="#0080ff"></label>
              <label><span>估计孔心<i class="info" tabindex="0" data-tip="根据端子外壳框和出线点反推出的孔中心位置，用于判断端子对应的孔号。">i</i></span> <input id="colorEntrance" type="color" value="#ff0000"></label>
            </div>
            <label class="flabel" id="paletteLabel" for="paletteRow">配对线 / 掩膜配色</label>
            <div class="palette-row" id="paletteRow"></div>
            <div class="field" style="margin-top:10px">
              <div class="field-top">
                <label for="markerScale">标记倍率</label>
                <span class="val" id="markerVal">1.0×</span>
              </div>
              <input id="markerScale" type="range" min="0.5" max="2.5" step="0.1" value="1">
            </div>
            <button id="resetStyle" type="button" class="mini">恢复默认配色</button>

        </div>
      </div>
    </div>
    <div class="panel-foot">
      <button id="run">开始识别</button>
      <p id="status" class="status" data-kind="idle">等待上传照片</p>
    </div>
  </aside>

  <section class="viewer">
    <div class="stage" id="stage">
      <img id="overlay" alt="识别叠加图" draggable="false">
      <input id="file" type="file" accept="image/*" hidden>
      <div class="zoom-tools" id="zoomTools">
        <button id="pickPhoto" type="button" class="pick"
                title="打开照片；也可以直接把文件拖到画布上">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
               stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M12 4.5v9"/><path d="M8.5 8L12 4.5 15.5 8"/>
            <path d="M4.5 14.5v3a2 2 0 0 0 2 2h11a2 2 0 0 0 2-2v-3"/>
          </svg>
          <span>打开照片</span>
        </button>
        <button id="toggleRaw" type="button" class="pick hidden"
                title="看未叠加的原始照片">
          <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
               stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
            <path d="M2.6 12S6 5.5 12 5.5 21.4 12 21.4 12 18 18.5 12 18.5 2.6 12 2.6 12z"/>
            <circle cx="12" cy="12" r="2.8"/>
          </svg>
          <span id="toggleRawText">原图</span>
        </button>
        <span class="zoom-sep"></span>
        <button id="zoomOut" type="button" title="缩小">−</button>
        <span class="zoom-label" id="zoomLabel">100%</span>
        <button id="zoomIn" type="button" title="放大">+</button>
        <span class="zoom-sep"></span>
        <button id="zoomReset" type="button" title="重置视图（或双击图片）">复位</button>
        <span class="zoom-pos" id="cursorPos"></span>
      </div>
      <div id="placeholder" class="placeholder">
        <svg class="ph-ico" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.3"
             stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <rect x="2.5" y="4" width="19" height="16" rx="2.5" stroke-dasharray="3 3"/>
          <path d="M6 15.5l3.8-3.8 3.2 2.8 2.6-2.2 3.4 3.2"/>
        </svg>
        <div class="ph-title">还没有照片</div>
        <div class="ph-sub">把面包板照片拖到这里，或点击选择文件；识别后叠加图会显示在这块画布上</div>
        <div class="ph-cta">选择照片</div>
      </div>
      <div id="spinner" class="busy hidden">
        <div class="ring"></div>
        <span>识别中，首次加载权重会慢一些…</span>
      </div>
    </div>
    <div class="dock">
      <div class="dock-row">
        <div class="stats" id="stats"></div>
        <div class="actions">
          <a id="downloadImg" class="ghost disabled">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
                 stroke-linecap="round" stroke-linejoin="round"><path d="M12 3.5v11"/>
              <path d="M7.5 10.5L12 15l4.5-4.5"/><path d="M4.5 19.5h15"/></svg>
            <span>叠加图</span>
          </a>
          <a id="downloadJson" class="ghost disabled"
             title="单个 JSON：参数、逐线轨迹与每步得分、失败原因、图像哈希（不含图像）">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
                 stroke-linecap="round" stroke-linejoin="round">
              <path d="M13.5 3.5H7a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V9z"/>
              <path d="M13.5 3.5V9H19"/></svg>
            <span>诊断 JSON</span>
          </a>
          <a id="copyJson" class="ghost disabled">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
                 stroke-linecap="round" stroke-linejoin="round">
              <rect x="9" y="9" width="11" height="11" rx="2"/>
              <path d="M15 6.5V5a2 2 0 0 0-2-2H5.5a2 2 0 0 0-2 2V13a2 2 0 0 0 2 2H7"/></svg>
            <span>复制</span>
          </a>
        </div>
      </div>
      <div class="warnings" id="warnings"></div>
    </div>

    <div class="results">
      <div class="tabs" id="tabs">
        <button type="button" data-tab="wires" class="on">
          <span>孔对结果</span><span class="tab-count zero">0</span></button>
        <button type="button" data-tab="unpaired">
          <span>未配对端点</span><span class="tab-count zero">0</span></button>
        <button type="button" data-tab="failed" class="hidden">
          <span>失败追踪</span><span class="tab-count zero">0</span></button>
        <button type="button" id="toggleResults" title="收起结果表，把空间让给叠加图">收起</button>
      </div>
      <div class="results-body">
        <table id="wires">
          <thead><tr><th>#</th><th>孔 A</th><th>孔 B</th><th>置信度</th><th>状态</th><th>显示</th></tr></thead>
          <tbody><tr><td colspan="6" class="muted">尚未识别</td></tr></tbody>
        </table>
        <table id="unpaired" class="hidden">
          <thead><tr><th>孔号</th><th>出线关键点</th><th>置信度</th><th>孔位来源</th></tr></thead>
          <tbody><tr><td colspan="4" class="muted">—</td></tr></tbody>
        </table>
        <table id="failed" class="hidden">
          <thead><tr><th>#</th><th>起点孔号</th><th>步数</th><th>分数</th><th>原因</th><th>显示</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>
</main>
<!-- ROUTE_PLUGIN_SCRIPT -->
<script>
const UI_TRANSLATIONS = /* UI_TRANSLATIONS */;
const reverseUiTranslations = (() => {
  const counts = new Map();
  for (const value of Object.values(UI_TRANSLATIONS)) counts.set(value, (counts.get(value) || 0) + 1);
  return Object.fromEntries(Object.entries(UI_TRANSLATIONS)
    .filter(([, value]) => counts.get(value) === 1).map(([key, value]) => [value, key]));
})();
let uiLanguage = "en";
const uiTextSources = new WeakMap();
const uiAttributeSources = new WeakMap();

function displayDevice(device) {
  const value = String(device || "cpu").toLowerCase();
  if (value === "cpu") return "CPU";
  if (value === "auto") return uiLanguage === "zh" ? "自动" : "Auto";
  return (value === "gpu" || value === "xpu" || value.startsWith("cuda")) ? "GPU" : value.toUpperCase();
}

function englishUiText(source) {
  if (Object.prototype.hasOwnProperty.call(UI_TRANSLATIONS, source)) return UI_TRANSLATIONS[source];
  for (const [template, translated] of Object.entries(UI_TRANSLATIONS)) {
    const parts = template.split(/(\{[a-zA-Z0-9_]+\})/g);
    const names = [];
    const expression = parts.map((part) => {
      const placeholder = part.match(/^\{([a-zA-Z0-9_]+)\}$/);
      if (placeholder) { names.push(placeholder[1]); return "(.*?)"; }
      return part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
    }).join("");
    const values = source.match(new RegExp("^" + expression + "$"));
    if (values) {
      const replacements = Object.fromEntries(names.map((name, index) => [name, values[index + 1]]));
      return translated.replace(/\{([a-zA-Z0-9_]+)\}/g, (_all, name) => replacements[name] || "");
    }
  }
  let match = source.match(/^自动：当前解析为 (.+)$/);
  if (match) return `Auto: currently using ${displayDevice(match[1])}`;
  match = source.match(/^固定 (.+)；不可用时退回 CPU 并给出警告$/);
  if (match) return `Fixed ${displayDevice(match[1])}; falls back to CPU with a warning if unavailable`;
  match = source.match(/^设备已切换，点击「开始识别」重新运行$/);
  if (match) return "Device changed. Run recognition again to apply it.";
  match = source.match(/^路线已切换，点击“开始识别”重新运行$/);
  if (match) return "Route changed. Run recognition again to apply it.";
  match = source.match(/^读取模型列表失败：(.*)$/);
  if (match) return `Failed to load model list: ${match[1]}`;
  match = source.match(/^重绘失败：(.*)$/);
  if (match) return `Overlay redraw failed: ${match[1]}`;
  match = source.match(/^复制失败：(.*)$/);
  if (match) return `Copy failed: ${match[1]}`;
  match = source.match(/^不支持的文件类型：(.*)$/);
  if (match) return `Unsupported file type: ${match[1] === "未知" ? "unknown" : match[1]}`;
  match = source.match(/^已选择 (.+)（(.+) MB）$/);
  if (match) return `Selected ${match[1]} (${match[2]} MB)`;
  match = source.match(/^完成：识别 (\d+) 个孔位（(.+)）(，需复核)?$/);
  if (match) return `Complete: detected ${match[1]} holes (${match[2]})${match[3] ? "; review needed" : ""}`;
  match = source.match(/^完成：(\d+) 对，(\d+) 对有完整孔号$/);
  if (match) return `Complete: ${match[1]} pairs, ${match[2]} with both hole IDs`;
  match = source.match(/^当前环境不可用$/);
  if (match) return "Not available on this system";
  return source.replace(/\b(?:XPU|CUDA(?::\d+)?)\b/gi, "GPU");
}

function localizedUiText(source, language = uiLanguage) {
  if (language === "zh") return reverseUiTranslations[source] || source;
  return englishUiText(source);
}

function translateTextNode(node) {
  if (!node.parentElement || node.parentElement.closest("script,style")) return;
  const current = node.nodeValue || "";
  let source = uiTextSources.get(node);
  if (source === undefined) {
    source = current;
  } else if (current !== source && current !== localizedUiText(source, "en")
      && current !== localizedUiText(source, "zh")) {
    source = current;
  }
  uiTextSources.set(node, source);
  const translated = localizedUiText(source);
  if (translated !== current) node.nodeValue = translated;
}

function translateAttribute(element, name) {
  const current = element.getAttribute(name);
  if (current == null) return;
  let sources = uiAttributeSources.get(element);
  if (!sources) { sources = new Map(); uiAttributeSources.set(element, sources); }
  let source = sources.get(name);
  if (source === undefined) {
    source = current;
  } else if (current !== source && current !== localizedUiText(source, "en")
      && current !== localizedUiText(source, "zh")) {
    source = current;
  }
  sources.set(name, source);
  const translated = localizedUiText(source);
  if (translated !== current) element.setAttribute(name, translated);
}

function translateUiSubtree(root) {
  if (root.nodeType === Node.TEXT_NODE) { translateTextNode(root); return; }
  if (root.nodeType !== Node.ELEMENT_NODE && root !== document) return;
  const attributes = ["title", "aria-label", "alt", "placeholder", "data-tip"];
  if (root.nodeType === Node.ELEMENT_NODE) attributes.forEach((name) => translateAttribute(root, name));
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  while (walker.nextNode()) translateTextNode(walker.currentNode);
}

function setUiLanguage(language) {
  uiLanguage = language === "zh" ? "zh" : "en";
  document.documentElement.lang = uiLanguage === "zh" ? "zh-CN" : "en";
  translateUiSubtree(document.documentElement);
}

const uiObserver = new MutationObserver((records) => {
  for (const record of records) {
    if (record.type === "childList") record.addedNodes.forEach(translateUiSubtree);
    else if (record.type === "characterData") translateTextNode(record.target);
    else if (record.type === "attributes") translateAttribute(record.target, record.attributeName);
  }
});
uiObserver.observe(document.documentElement, {
  subtree: true, childList: true, characterData: true, attributes: true,
  attributeFilter: ["title", "aria-label", "alt", "placeholder", "data-tip"],
});

const $ = (id) => document.getElementById(id);
setUiLanguage($("language").value);
$("language").addEventListener("change", () => {
  setUiLanguage($("language").value);
  updateDeviceHint();
  if (deviceChoices.length) buildDevices(deviceChoices, deviceValue(), autoDevice);
});
const routePlugins = window.MVPhotoGuiRoutePlugins || [];
const routePluginFor = (route) => routePlugins.find(
  (plugin) => plugin.routes && plugin.routes.includes(route));
const routeValue = () => {
  const picked = document.querySelector('input[name="route"]:checked');
  return picked ? picked.value : "seg";
};
const deviceValue = () => {
  const picked = document.querySelector('input[name="device"]:checked');
  return picked ? picked.value : "auto";
};
const defaultPalette = ["#00ff00", "#ffc800", "#ff00ff", "#00ffff", "#ff8000", "#00ff80"];
const defaults = {
  hole: "#00dc00", label: "#ffff00", endpoint: "#00c800",
  endpoint_unpaired: "#a0a0a0", exit: "#0080ff", entrance: "#ff0000",
};
let fileData = null;
let lastResult = null;
let lastClean = null;
let showOriginal = false;   // 画布上显示原图而不是叠加图
let wireVis = [];
let failedVis = [];
let renderTimer = null;
let deviceChoices = [];
let autoDevice = "cpu";

function updateDeviceHint() {
  const hint = $("deviceHint");
  if (!hint) return;
  const picked = deviceValue();
  hint.textContent = picked === "auto"
    ? (uiLanguage === "zh"
      ? `自动：当前解析为 ${displayDevice(autoDevice)}`
      : `Auto: currently using ${displayDevice(autoDevice)}`)
    : (uiLanguage === "zh"
      ? `固定 ${displayDevice(picked)}；不可用时退回 CPU 并给出警告`
      : `Fixed ${displayDevice(picked)}; falls back to CPU with a warning if unavailable`);
}

function buildDevices(items, current, autoPick) {
  const seg = $("deviceSeg");
  if (!seg) return;
  deviceChoices = (items && items.length) ? items : [
    {value: "gpu", label: "GPU", available: false},
    {value: "cpu", label: "CPU", available: true},
  ];
  if (autoPick) autoDevice = autoPick;
  if (current === "xpu" || current === "cuda" || String(current).startsWith("cuda:")) current = "gpu";
  const rows = [{value: "auto", label: "Auto", available: true}].concat(deviceChoices);
  // 首选设备若不可用，退回「自动」，避免停在无法提交的选中态。
  const usable = (value) => rows.some(
    (item) => item.value === value && item.available !== false);
  const selected = usable(current) ? current : "auto";
  seg.innerHTML = "";
  rows.forEach((item) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.type = "radio";
    input.name = "device";
    input.value = item.value;
    input.checked = item.value === selected;
    if (item.available === false) {
      input.disabled = true;
      label.title = uiLanguage === "zh" ? "当前环境不可用" : "Not available on this system";
    }
    const card = document.createElement("span");
    card.className = "rcard";
    const title = document.createElement("b");
    title.textContent = item.label || item.value;
    const note = document.createElement("em");
    if (item.available === false) note.textContent = uiLanguage === "zh" ? "不可用" : "Unavailable";
    else if (item.value === "auto") note.textContent = "→ " + displayDevice(autoDevice);
    else note.textContent = uiLanguage === "zh" ? "可用" : "Available";
    card.appendChild(title);
    card.appendChild(note);
    label.appendChild(input);
    label.appendChild(card);
    seg.appendChild(label);
  });
  updateDeviceHint();
}
buildDevices(null, "auto", "cpu");
$("deviceSeg").addEventListener("change", () => {
  updateDeviceHint();
  if (lastResult) setStatus(uiLanguage === "zh"
    ? "设备已切换，点击「开始识别」重新运行"
    : "Device changed. Run recognition again to apply it.");
});

function bindSlider(id, label, suffix) {
  const input = $(id), out = $(label);
  const sync = () => { out.textContent = input.value + (suffix || ""); };
  input.addEventListener("input", sync); sync();
}
bindSlider("conf", "confVal");
bindSlider("segConf", "segConfVal");
bindSlider("imgsz", "imgszVal");
bindSlider("radius", "radiusVal", " px");
bindSlider("threshold", "thresholdVal");
bindSlider("singleThreshold", "singleThresholdVal");
bindSlider("arrival", "arrivalVal", " px");
bindSlider("arrivalAngle", "arrivalAngleVal", "°");
bindSlider("maxSteps", "maxStepsVal");
bindSlider("hypotheses", "hypothesesVal");
bindSlider("headingSmooth", "headingSmoothVal");
bindSlider("probeCount", "probeCountVal");
bindSlider("probeStep", "probeStepVal", " px");
bindSlider("probeSteps", "probeStepsVal");
bindSlider("colorWeight", "colorWeightVal");
bindSlider("markerScale", "markerVal", "×");
bindSlider("columnShift", "columnShiftVal", " 列");
bindSlider("traceWidth", "traceWidthVal", "");

function buildPalette() {
  const row = $("paletteRow");
  row.innerHTML = "";
  defaultPalette.forEach((value, index) => {
    const input = document.createElement("input");
    input.type = "color";
    input.id = "pairColor" + index;
    input.value = value;
    input.title = "配对色 " + (index + 1);
    row.appendChild(input);
  });
}
function pairPalette() {
  return defaultPalette.map((_, index) => $("pairColor" + index).value);
}
function resetStyle() {
  $("colorHole").value = defaults.hole;
  $("colorLabel").value = defaults.label;
  $("colorEndpoint").value = defaults.endpoint;
  $("colorUnpaired").value = defaults.endpoint_unpaired;
  $("colorExit").value = defaults.exit;
  $("colorEntrance").value = defaults.entrance;
  defaultPalette.forEach((value, index) => { $("pairColor" + index).value = value; });
  $("markerScale").value = "1";
  $("markerVal").textContent = "1×";
  $("showStats").checked = true;
  $("traceWidth").value = "3"; $("traceWidthVal").textContent = "3";
  $("traceDash").checked = false;
  $("traceReverse").checked = true;
  $("traceReverseDash").checked = true;
  $("traceHalo").checked = true;
  $("failedDash").checked = true;
  $("traceColorMode").value = "palette";
  $("traceColor").value = "#00ff00";
  $("failedColor").value = defaults.endpoint_unpaired;
  $("dashOn").value = "6"; $("dashOff").value = "4";
  syncRoute();
  syncSwatches();
  scheduleRender();
  savePrefsSoon();  // 按钮点击不会触发 input/change，这里补一次写回
}
buildPalette();
function swatchOf(key) { return document.querySelector('[data-swatch="' + key + '"]'); }
function syncSwatches() {
  const paint = (key, value) => { const el = swatchOf(key); if (el) el.style.background = value; };
  paint("hole", $("colorHole").value);
  paint("label", $("colorLabel").value);
  paint("endpoint", $("colorEndpoint").value);
  paint("mask", $("pairColor0").value);
  paint("pair", $("pairColor0").value);
  paint("stats", "#5b8dff");
}
syncSwatches();
$("resetStyle").addEventListener("click", resetStyle);

/* ---------- 侧栏二级页 ---------- */
// 四组参数展开后会把下面的控件全挤出视口，改成同一栏内替换：
// 主界面点入口行进入，页头「返回」回主界面，底栏的识别按钮和状态行始终可见。
const SUBVIEWS = {
  bc:     {el: "viewBc",     route: "bc"},
  params: {el: "viewParams", route: null},
  trace:  {el: "viewTrace",  route: "bc"},
  style:  {el: "viewStyle",  route: null},
};
let panelView = "main";
let mainScrollTop = 0;
const panelScrollEl = document.querySelector(".panel-scroll");

function openView(name) {
  const item = SUBVIEWS[name];
  if (!item) return;
  if (panelView === "main") mainScrollTop = panelScrollEl.scrollTop;
  Object.values(SUBVIEWS).forEach((view) => $(view.el).classList.add("hidden"));
  $("panelMain").classList.add("hidden");
  $(item.el).classList.remove("hidden");
  panelView = name;
  panelScrollEl.scrollTop = 0;
}
function closeView() {
  if (panelView === "main") return;
  Object.values(SUBVIEWS).forEach((view) => $(view.el).classList.add("hidden"));
  $("panelMain").classList.remove("hidden");
  panelView = "main";
  panelScrollEl.scrollTop = mainScrollTop;
}
// 路线切走会让当前二级页失去意义（停在「追踪线样式」时切到 seg），直接退回主界面。
function syncViewForRoute(route) {
  const item = SUBVIEWS[panelView];
  if (item && item.route && item.route !== route) closeView();
}
document.querySelectorAll(".nav-row").forEach((row) => {
  row.addEventListener("click", () => openView(row.dataset.view));
});
document.querySelectorAll(".subview-h .back").forEach((btn) => {
  btn.addEventListener("click", closeView);
});

/* ---------- 参数说明浮层 ---------- */
// 侧栏是 overflow 容器，纯 CSS 浮层会被裁在栏内，所以挂到 body 上用 fixed 定位，
// 再按图标的实时位置夹进视口。一个元素服务全部图标，不在 DOM 里铺 <span> 气泡。
const tip = document.createElement("div");
tip.className = "tip";
tip.hidden = true;
document.body.appendChild(tip);

function placeTip(anchor) {
  tip.textContent = anchor.dataset.tip;
  tip.hidden = false;
  const a = anchor.getBoundingClientRect();
  const t = tip.getBoundingClientRect();
  // 优先从图标左侧向右展开，贴右边界时改成右对齐，两头都不出视口
  let left = a.left;
  if (left + t.width > innerWidth - 8) left = a.right - t.width;
  left = Math.max(8, left);
  let top = a.bottom + 7;
  if (top + t.height > innerHeight - 8) top = a.top - t.height - 7;
  tip.style.left = left + "px";
  tip.style.top = Math.max(8, top) + "px";
}
function hideTip() { tip.hidden = true; }
document.addEventListener("mouseover", (event) => {
  const anchor = event.target.closest(".info");
  if (anchor) placeTip(anchor);
});
document.addEventListener("mouseout", (event) => {
  if (event.target.closest(".info")) hideTip();
});
document.addEventListener("focusin", (event) => {
  const anchor = event.target.closest(".info");
  if (anchor) placeTip(anchor);
});
document.addEventListener("focusout", (event) => {
  if (event.target.closest(".info")) hideTip();
});
// 滚动或改窗口尺寸后锚点位置就变了，直接收起，避免气泡挂在半空
window.addEventListener("scroll", hideTip, true);
window.addEventListener("resize", hideTip);

function syncRoute() {
  const route = routeValue();
  const board = route === "board";
  const bc = route === "bc";
  const routePlugin = routePluginFor(route);
  const pluginHidden = new Set(routePlugin && routePlugin.hideGroups || []);
  document.querySelectorAll("[data-route-group]").forEach((el) => el.classList.add("hidden"));
  (routePlugin && routePlugin.showGroups || []).forEach((id) => $(id)?.classList.remove("hidden"));
  $("segGroup").classList.toggle("hidden", board || bc || pluginHidden.has("segGroup"));
  $("poseGroup").classList.toggle("hidden", board || pluginHidden.has("poseGroup"));
  $("policyGroup").classList.toggle("hidden", !bc);
  $("identityGroup").classList.toggle("hidden", !bc);
  $("identityAssignGroup").classList.toggle("hidden", !bc);
  $("navBc").classList.toggle("hidden", !bc);
  $("pairModeGroup").classList.toggle("hidden", bc || board || pluginHidden.has("pairModeGroup"));
  $("modelParams").classList.toggle("hidden", board);
  $("deviceGroup").classList.toggle("hidden", board);
  $("segConfField").classList.toggle("hidden", board || pluginHidden.has("segConfField"));
  $("radiusField").classList.toggle("hidden", board || pluginHidden.has("radiusField"));
  $("maskLayer").classList.toggle("hidden", bc || board || pluginHidden.has("maskLayer"));
  const labels = routePlugin && routePlugin.labels || {};
  $("showEndpointsText").textContent = labels.endpoints || "端点";
  // 只改文字节点，不要用 textContent 覆盖整个 label，否则会把旁边的说明图标一起冲掉
  $("confLabelText").textContent = labels.confidence || "端点置信度";
  $("pairLayerText").textContent = labels.pairLayer || (bc ? "追踪线" : "配对线");
  $("paletteLabel").textContent = labels.palette || (bc ? "追踪线配色" : "配对线 / 掩膜配色");
  $("navTrace").classList.toggle("hidden", !bc);
  $("traceColorRow").classList.toggle("hidden", $("traceColorMode").value !== "single");
  syncViewForRoute(route);
}
$("routeSeg").addEventListener("change", () => {
  syncRoute();
  if (lastResult && lastResult.models.route !== routeValue()) {
    setStatus("路线已切换，点击“开始识别”重新运行");
  }
});
$("traceColorMode").addEventListener("change", () => {
  $("traceColorRow").classList.toggle("hidden", $("traceColorMode").value !== "single");
  scheduleRender();
});
syncRoute();

/* ---------- 选项持久化 ---------- */
// 侧栏控件的值存在后端同一份 JSON 里，重开页面、重启服务、换端口都不丢。
// flip / confirm 是对当前这张照片的断言，不是偏好，刻意不存。
const prefSkip = new Set(["file", "confirm", "flip", "columnShift"]);
let prefs = {};
let prefTimer = null;
let prefTouched = false;   // 回填前用户是否已经动过控件
let prefApplying = false;  // 正在回填，联动事件不算用户改动

function prefValues() {
  const out = {};
  document.querySelectorAll("input, select").forEach((el) => {
    const type = (el.type || "").toLowerCase();
    if (type === "radio") {
      if (el.checked && el.name) out[el.name] = el.value;
      return;
    }
    if (!el.id || prefSkip.has(el.id)) return;
    if (type === "checkbox") { out[el.id] = el.checked; return; }
    if (type === "file") return;
    out[el.id] = el.value;
  });
  return out;
}

function applyPrefs(data) {
  prefs = (data && typeof data === "object") ? data : {};
  // 用户在选项返回前就动了控件，就以他为准，别用旧值盖掉。
  if (prefTouched) return;
  prefApplying = true;
  for (const [id, value] of Object.entries(prefs)) {
    if (id === "route" || id === "device") continue;
    const el = $(id);
    if (!el) continue;
    if (el.tagName === "SELECT") {
      if ([...el.options].some((option) => option.value === String(value))) {
        el.value = String(value);
      }
    } else if (el.type === "checkbox") {
      el.checked = value === true || value === "true";
    } else {
      el.value = String(value);
    }
  }
  setUiLanguage($("language").value);
  if (prefs.route) {
    const radio = document.querySelector('input[name="route"][value="' + prefs.route + '"]');
    if (radio) radio.checked = true;
  }
  // 滑杆的数值徽章只在 input 事件里更新，回填后要补一次。
  document.querySelectorAll('input[type="range"]').forEach(
    (el) => el.dispatchEvent(new Event("input")));
  syncRoute();
  syncSwatches();
  // 回填本身会触发上面这些 input 事件，不能把它当成用户改动写回去：
  // 否则设备不可用、权重已删除这类回退会被固化，覆盖掉用户原本的偏好。
  prefApplying = false;
  clearTimeout(prefTimer);
}

function savePrefsSoon(event) {
  const el = event && event.target;
  // 结果表里的逐行显隐开关没有 id，跳过，避免每次勾选都写一遍配置。
  if (el && el.type !== "radio" && !el.id) return;
  if (prefApplying) return;
  prefTouched = true;
  clearTimeout(prefTimer);
  prefTimer = setTimeout(() => {
    fetch("/api/prefs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(prefValues()),
    }).catch(() => {});
  }, 400);
}
document.addEventListener("input", savePrefsSoon, true);
document.addEventListener("change", savePrefsSoon, true);

async function loadPrefs() {
  try {
    const response = await fetch("/api/prefs");
    if (!response.ok) throw new Error("HTTP " + response.status);
    applyPrefs(await response.json());
  } catch (err) {
    prefs = {};  // 读不到就按页面默认值走，不阻断
  }
}


function setStatus(text, kind) {
  const el = $("status");
  el.textContent = text;
  el.className = "status" + (kind === "err" ? " err" : "");
  el.dataset.kind = kind || "idle";
}
function setBusy(busy) {
  $("run").disabled = busy;
  $("spinner").classList.toggle("hidden", !busy);
  if (busy) $("status").dataset.kind = "busy";
}

const stage = $("stage"), overlayImg = $("overlay");
const view = {scale: 1, tx: 0, ty: 0};
const MAX_ZOOM = 8;

function applyView() {
  overlayImg.style.transform =
    `translate(${view.tx}px, ${view.ty}px) scale(${view.scale})`;
  $("zoomLabel").textContent = Math.round(view.scale * 100) + "%";
}
function resetView() {
  view.scale = 1; view.tx = 0; view.ty = 0;
  applyView();
}
function zoomAt(factor, clientX, clientY) {
  if (!overlayImg.classList.contains("visible")) return;
  const rect = overlayImg.getBoundingClientRect();
  const next = Math.min(MAX_ZOOM, Math.max(1, view.scale * factor));
  const ratio = next / view.scale;
  if (ratio === 1) return;
  view.tx += (clientX - rect.left) * (1 - ratio);
  view.ty += (clientY - rect.top) * (1 - ratio);
  view.scale = next;
  if (view.scale === 1) { view.tx = 0; view.ty = 0; }
  applyView();
}
function zoomCenter(factor) {
  const rect = stage.getBoundingClientRect();
  zoomAt(factor, rect.left + rect.width / 2, rect.top + rect.height / 2);
}
overlayImg.addEventListener("wheel", (event) => {
  if (!overlayImg.classList.contains("visible")) return;
  event.preventDefault();
  const delta = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
  zoomAt(Math.exp(-delta * 0.0015), event.clientX, event.clientY);
}, {passive: false});

let drag = null;
function updateCursor(event) {
  if (!overlayImg.classList.contains("visible")) return;
  const rect = overlayImg.getBoundingClientRect();
  if (event.clientX < rect.left || event.clientX > rect.right ||
      event.clientY < rect.top || event.clientY > rect.bottom) {
    $("cursorPos").textContent = "";
    return;
  }
  const x = Math.round((event.clientX - rect.left) / rect.width * overlayImg.naturalWidth);
  const y = Math.round((event.clientY - rect.top) / rect.height * overlayImg.naturalHeight);
  $("cursorPos").textContent = `${x}, ${y}`;
}
stage.addEventListener("pointerdown", (event) => {
  if (event.button !== 0 || view.scale <= 1) return;
  if (!overlayImg.classList.contains("visible") || event.target.closest(".zoom-tools")) return;
  drag = {x: event.clientX, y: event.clientY};
  try { stage.setPointerCapture(event.pointerId); } catch (err) {}
  event.preventDefault();
});
stage.addEventListener("pointermove", (event) => {
  updateCursor(event);
  if (!drag) return;
  view.tx += event.clientX - drag.x;
  view.ty += event.clientY - drag.y;
  drag = {x: event.clientX, y: event.clientY};
  applyView();
});
function endDrag(event) {
  if (!drag) return;
  drag = null;
  if (stage.hasPointerCapture(event.pointerId)) stage.releasePointerCapture(event.pointerId);
}
stage.addEventListener("pointerup", endDrag);
stage.addEventListener("pointercancel", endDrag);
stage.addEventListener("pointerleave", () => { $("cursorPos").textContent = ""; });
overlayImg.addEventListener("dblclick", resetView);
$("zoomIn").addEventListener("click", () => zoomCenter(1.4));
$("zoomOut").addEventListener("click", () => zoomCenter(1 / 1.4));
$("zoomReset").addEventListener("click", resetView);

async function loadModels() {
  try {
    const data = await (await fetch("/api/models")).json();
    const fill = (id, items, empty) => {
      const el = $(id);
      el.innerHTML = "";
      if (!items.length) {
        el.innerHTML = `<option value="">${empty}</option>`;
        return;
      }
      let host = el, group = null;
      const seen = new Set();
      for (const item of items) {
        if (seen.has(item.path)) continue;
        seen.add(item.path);
        if (item.group && item.group !== group) {
          group = item.group;
          host = document.createElement("optgroup");
          host.label = group;
          el.appendChild(host);
        }
        const option = document.createElement("option");
        option.value = item.path;
        option.textContent = item.label;
        if (item.run_id) option.dataset.runId = item.run_id;
        if (item.channels) option.dataset.channels = String(item.channels);
        host.appendChild(option);
      }
    };
    fill("segModel", data.seg, "未找到分割权重");
    fill("identitySegModel", data.seg, "未找到分割权重");
    fill("poseModel", data.pose, "未找到端点权重");
    fill("policyModel", data.policy || [], "未找到 BC 策略权重");
    // 选项可能指向已删除或已改名的权重，匹配不到就留在默认项。
    const restore = (id) => {
      const want = prefs[id], el = $(id);
      if (!want || !el) return;
      if ([...el.options].some((option) => option.value === want)) el.value = want;
    };
    ["segModel", "poseModel", "policyModel", "identitySegModel"].forEach(restore);
    routePlugins.forEach((plugin) => plugin.loadModels && plugin.loadModels({data, fill, restore}));
    if (prefs.segUpright == null) $("segUpright").checked = data.seg_upright === true;
    buildDevices(data.devices, prefs.device || data.device_pref || data.device,
                 data.auto_device);
  } catch (err) {
    setStatus("读取模型列表失败：" + err.message, "err");
  }
}

const fileInput = $("file");
$("pickPhoto").addEventListener("click", () => fileInput.click());

/* ---------- 原图 / 叠加图切换 ---------- */
// 识别前后画布上是同一张 <img>，识别时被叠加图替换。想核对"这条线配错了没有"
// 就得能随时退回原图看。按钮只在有识别结果后出现，换照片即复位。
const rawBtn = $("toggleRaw");
function syncRawButton() {
  const ready = !!(lastResult && lastResult.overlay && fileData);
  if (!ready) showOriginal = false;
  rawBtn.classList.toggle("hidden", !ready);
  rawBtn.classList.toggle("on", showOriginal);
  $("toggleRawText").textContent = showOriginal ? "叠加" : "原图";
  rawBtn.title = showOriginal ? "回到识别叠加图" : "看未叠加的原始照片";
}
rawBtn.addEventListener("click", () => {
  if (!lastResult || !lastResult.overlay || !fileData) return;
  showOriginal = !showOriginal;
  overlayImg.src = showOriginal ? fileData : lastResult.overlay;
  syncRawButton();
});
syncRawButton();

// 拖放的接收意图必须落在源方 effectAllowed 的范围内，否则浏览器会在 dragover 之后
// 直接丢掉 drop，页面表现就是「拖进去一点反应都没有」。
// 实测：Nemo 拖本地文件时 effectAllowed 是 move，微信导出图片时是 copy；
// 早先这里硬写 dropEffect="copy"，遇到 move 的源就被拒收，于是只有微信能拖。
// 现在按源方给的能力挑一个可接受的值：copy 优先，其次 move，最后 link。
function isFileDrag(event) {
  const types = event.dataTransfer && event.dataTransfer.types;
  return !!types && Array.prototype.indexOf.call(types, "Files") !== -1;
}

function pickDropEffect(event) {
  const dt = event.dataTransfer;
  if (!dt) return;
  const allowed = dt.effectAllowed || "all";
  if (allowed === "all" || allowed === "uninitialized") {
    dt.dropEffect = "copy";
  } else if (allowed.indexOf("copy") !== -1) {
    dt.dropEffect = "copy";
  } else if (allowed.indexOf("move") !== -1) {
    dt.dropEffect = "move";
  } else if (allowed.indexOf("link") !== -1) {
    dt.dropEffect = "link";
  } else {
    // effectAllowed 为 none：源方不允许任何操作，浏览器层面就交不出来。
    dt.dropEffect = "none";
  }
}

function acceptDrag(event) {
  // preventDefault 是前提：不拦截 dragover，drop 永远不会到达。
  event.preventDefault();
  pickDropEffect(event);
  return isFileDrag(event);
}

// 整页兜底：拖到哪儿都不让浏览器打开本地文件，并且照样接收图片。
window.addEventListener("dragover", acceptDrag);
window.addEventListener("dragenter", acceptDrag);
window.addEventListener("drop", (event) => {
  event.preventDefault();
  const file = event.dataTransfer && event.dataTransfer.files[0];
  if (file) useFile(file);
});

// 空态画布本身就是上传目标：点一下就选图，文件拖过来时整块高亮。
// 有图之后画布归缩放/平移用，点击不再弹选择框。
stage.addEventListener("click", (event) => {
  if (overlayImg.classList.contains("visible")) return;
  if (event.target.closest(".zoom-tools")) return;
  fileInput.click();
});
stage.addEventListener("dragenter", (event) => {
  if (acceptDrag(event)) stage.classList.add("drop-ready");
});
stage.addEventListener("dragover", (event) => {
  if (acceptDrag(event)) stage.classList.add("drop-ready");
});
stage.addEventListener("dragleave", (event) => {
  // 进入子元素也会触发 dragleave，只有真正离开画布才取消高亮。
  if (!stage.contains(event.relatedTarget)) stage.classList.remove("drop-ready");
});
stage.addEventListener("drop", (event) => {
  // 文件交给上面的整页兜底处理，这里只负责收起高亮，避免同一张图读两次。
  event.preventDefault();
  stage.classList.remove("drop-ready");
});

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) useFile(fileInput.files[0]);
});

function useFile(file) {
  // 部分文件管理器给出的 type 是空串，退回按扩展名判断。
  const looksImage = (file.type && file.type.indexOf("image/") === 0)
    || /\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name || "");
  if (!looksImage) {
    setStatus(`不支持的文件类型：${file.name || file.type || "未知"}`, "err"); return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    fileData = reader.result;
    // 换了照片，上一张的识别结果和原图/叠加状态都作废
    lastResult = null;
    showOriginal = false;
    $("overlay").src = fileData;
    $("overlay").classList.add("visible");
    $("placeholder").classList.add("hidden");
    $("pickPhoto").title = file.name + " — 点击换一张，也可以直接拖入画布";
    syncRawButton();
    resetView();
    setStatus(`已选择 ${file.name}（${(file.size / 1048576).toFixed(2)} MB）`);
  };
  reader.readAsDataURL(file);
}

<!-- BC_CONTROLLER_SCRIPT -->
function payload() {
  const route = routeValue();
  const request = {
    image: fileData,
    route,
    device: deviceValue(),
    seg_model: route === "seg" ? $("segModel").value : null,
    identity_seg_model: route === "bc" ? ($("identitySegModel").value || null) : null,
    identity_assignment: route === "bc" ? $("identityAssignment").value : null,
    pose_model: $("poseModel").value,
    policy_model: $("policyModel").value,
    pair_mode: $("pairMode").value,
    ...bcControllerPayload(),
    conf: parseFloat($("conf").value),
    seg_conf: parseFloat($("segConf").value),
    seg_upright: $("segUpright").checked,
    imgsz: parseInt($("imgsz").value, 10),
    radius: parseFloat($("radius").value),
    flip: $("flip").checked,
    confirm_orientation: $("confirm").checked,
    orientation: $("orientation").value,
    column_shift: parseInt($("columnShift").value, 10) || 0,
    show_holes: $("showHoles").checked,
    show_labels: $("showLabels").checked,
    show_endpoints: $("showEndpoints").checked,
    show_masks: $("showMasks").checked,
    show_pairs: $("showPairs").checked,
    show_stats: $("showStats").checked,
    marker_scale: parseFloat($("markerScale").value),
    trace_thickness: parseInt($("traceWidth").value, 10),
    trace_dash: $("traceDash").checked,
    trace_reverse: $("traceReverse").checked,
    trace_reverse_dash: $("traceReverseDash").checked,
    trace_halo: $("traceHalo").checked,
    failed_dash: $("failedDash").checked,
    failed_color: $("failedColor").value,
    trace_color_mode: $("traceColorMode").value,
    trace_color: $("traceColor").value,
    trace_dash_on: parseInt($("dashOn").value, 10),
    trace_dash_off: parseInt($("dashOff").value, 10),
    colors: {
      hole: $("colorHole").value,
      label: $("colorLabel").value,
      endpoint: $("colorEndpoint").value,
      endpoint_unpaired: $("colorUnpaired").value,
      exit: $("colorExit").value,
      entrance: $("colorEntrance").value,
    },
    palette: pairPalette(),
  };
  const routePlugin = routePluginFor(route);
  if (routePlugin && routePlugin.payload) Object.assign(request, routePlugin.payload());
  return request;
}

$("run").addEventListener("click", async () => {
  if (!fileData) { setStatus("请先选择一张照片", "err"); return; }
  const route = routeValue();
  const routePlugin = routePluginFor(route);
  if (routePlugin && routePlugin.validate
      && !routePlugin.validate({setStatus})) return;
  if (route === "seg" && (!$("segModel").value || !$("poseModel").value)) {
    setStatus("缺少可用的模型权重", "err"); return;
  }
  if (route === "bc" && (!$("poseModel").value
      || !$("policyModel").value)) {
    setStatus("BC 路线需要端点模型和 BC 策略权重", "err"); return;
  }
  setBusy(true);
  setStatus("识别中，首次加载权重会慢一些…");
  try {
    const response = await fetch("/api/recognize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload()),
    });
    const data = await response.json();
    if (!data.ok) throw new Error(data.error || "识别失败");
    lastResult = data;
    render(data);
  } catch (err) {
    setStatus(err.message, "err");
  } finally {
    setBusy(false);
  }
});

function stat(label, value) {
  return `<div class="stat">${label}<b>${value}</b></div>`;
}

const tabs = [...document.querySelectorAll("#tabs button[data-tab]")];
const tables = {wires: $("wires"), unpaired: $("unpaired"), failed: $("failed")};
const failedTab = tabs.find((tab) => tab.dataset.tab === "failed");
const results = document.querySelector(".results");
let activeTab = "wires";

function showTab(name) {
  if (!tables[name]) return;
  activeTab = name;
  tabs.forEach((tab) => tab.classList.toggle("on", tab.dataset.tab === name));
  Object.entries(tables).forEach(([key, table]) =>
    table.classList.toggle("hidden", key !== name));
}
function updateTabCounts(data) {
  const routePlugin = routePluginFor(data.models && data.models.route);
  const pluginWireCount = routePlugin && routePlugin.wireCount
    ? routePlugin.wireCount(data) : null;
  const counts = {
    wires: pluginWireCount == null ? (data.wires || []).length : pluginWireCount,
    unpaired: (data.unpaired || []).length,
    failed: (data.failed_traces || []).length,
  };
  tabs.forEach((tab) => {
    const badge = tab.querySelector(".tab-count");
    if (!badge) return;
    const n = counts[tab.dataset.tab] || 0;
    badge.textContent = n;
    badge.classList.toggle("zero", n === 0);
  });
}
tabs.forEach((tab) => tab.addEventListener("click", () => showTab(tab.dataset.tab)));
$("toggleResults").addEventListener("click", () => {
  const collapsed = results.classList.toggle("collapsed");
  $("toggleResults").textContent = collapsed ? "展开" : "收起";
});
showTab("wires");

function render(data) {
  // 用户可能正停在原图上；新一轮识别意味着要看新结果，强制切回叠加层。
  showOriginal = false;
  $("overlay").src = data.overlay;
  $("overlay").classList.add("visible");
  $("placeholder").classList.add("hidden");
  syncRawButton();

  // 结果区首次出现时画布会被压缩，先复位视图，避免残留的缩放/平移落到新尺寸上
  if (!results.classList.contains("has-results")) {
    results.classList.add("has-results");
    resetView();
  }

  wireVis = (data.wires || []).map(() => true);
  failedVis = (data.failed_traces || []).map((item) => !!item.default_visible);

  const board = data.board;
  const boardOnly = data.models.route === "board";
  const routePlugin = routePluginFor(data.models.route);
  if (boardOnly) {
    const px = (value) => (value === null || value === undefined) ? "—" : value;
    $("stats").innerHTML =
      stat("孔位", px(board && board.holes)) +
      stat("方法", px(board && board.method)) +
      stat("需复核", board ? (board.needs_review ? "是" : "否") : "未识别") +
      stat("对齐分", px(board && board.alignment_score)) +
      stat("重投影中位", board && board.reprojection_error_median_px != null
        ? board.reprojection_error_median_px + " px" : "—") +
      stat("吸附孔", px(board && board.snapped_holes)) +
      stat("耗时", data.stats.elapsed_ms + " ms") +
      stat("设备", data.models.device);
  } else if (routePlugin && routePlugin.renderStats) {
    $("stats").innerHTML = routePlugin.renderStats(data, stat);
  } else {
    const boardText = board
      ? `${board.holes} 孔 · ${board.method}${board.needs_review ? " · 需复核" : ""}`
      : "未识别";
    const bc = data.models.route === "bc";
    const rejected = data.stats.endpoints_rejected;
    $("stats").innerHTML =
      stat("端点", data.stats.endpoints + (rejected ? `（过滤 ${rejected}）` : "")) +
      stat(bc ? "追踪点" : "掩膜", bc ? data.stats.trace_points : data.stats.masks) +
      (data.params.seg_upright && data.params.seg_rotation_deg != null
        ? stat("分割净旋转", data.params.seg_rotation_deg + "°") : "") +
      stat("配对", data.stats.pairs) +
      (bc && data.stats.bc_scale !== 1 ? stat("缩放", data.stats.bc_scale) : "") +
      stat("完整孔对", data.stats.wires_with_holes) +
      stat("孔位", boardText) +
      stat("耗时", data.stats.elapsed_ms + " ms") +
      stat("设备", data.models.device);
  }

  $("warnings").innerHTML = (data.warnings || [])
    .map((text) => `<div class="warn-item">${text}</div>`).join("");

  const wiresBody = $("wires").querySelector("tbody");
  const pluginRows = routePlugin && routePlugin.renderWires
    ? routePlugin.renderWires(data, pairPalette) : null;
  if (pluginRows != null) {
    wiresBody.innerHTML = pluginRows;
  } else if (!data.wires.length) {
    wiresBody.innerHTML = boardOnly
      ? '<tr><td colspan="6" class="muted">仅孔位识别，未做端点与配对</td></tr>'
      : '<tr><td colspan="6" class="muted">没有配出连线</td></tr>';
  } else {
    const wirePalette = pairPalette();
    wiresBody.innerHTML = data.wires.map((wire, index) => {
      const color = wirePalette[index % wirePalette.length];
      const from = wire.from || "—";
      const to = wire.to || "—";
      const status = wire.hole_ok
        ? '<span class="muted">确定</span>'
        : '<span class="bad">孔号缺失</span>';
      const trace = wire.trace_points
        ? ` <span class="muted">· ${wire.trace_points} 点${
          wire.trace_points_back ? ` / 回 ${wire.trace_points_back}` : ""}</span>` : "";
      const vis = data.models.route === "bc"
        ? `<td><input class="vis" data-kind="wire" data-index="${index}"\
 type="checkbox" ${wireVis[index] ? "checked" : ""}></td>`
        : "<td class=\"muted\">—</td>";
      return `<tr>
        <td><span class="dot" style="background:${color}"></span>${wire.id}</td>
        <td>${from}</td><td>${to}</td>
        <td>${(wire.confidence * 100).toFixed(0)}%${trace}</td>
        <td>${status}</td>${vis}</tr>`;
    }).join("");
  }

  const unpairedBody = $("unpaired").querySelector("tbody");
  if (!data.unpaired.length) {
    unpairedBody.innerHTML = '<tr><td colspan="4" class="muted">无</td></tr>';
  } else {
    unpairedBody.innerHTML = data.unpaired.map((item) => `<tr>
      <td>${item.hole || "—"}</td>
      <td>${item.exit_u === null ? "—" : `${item.exit_u}, ${item.exit_v}`}</td>
      <td>${(item.conf * 100).toFixed(0)}%</td>
      <td class="muted">${item.hole_source || "—"}</td></tr>`).join("");
  }

  const failed = data.failed_traces || [];
  failedTab.classList.toggle("hidden", !failed.length);
  if (!failed.length && activeTab === "failed") showTab("wires");
  if (failed.length) {
    $("failed").querySelector("tbody").innerHTML = failed.map((item, index) => `<tr>
      <td>${item.id}</td>
      <td>${item.hole || "—"}</td>
      <td>${item.steps}</td>
      <td>${item.score}</td>
      <td title="${item.stop || ""}${item.partner_hole ? "，追到 " + item.partner_hole : ""}">\
${item.stop_label || "—"}${item.partner_hole ? `（追到 ${item.partner_hole}）` : ""}</td>
      <td><input class="vis" data-kind="failed" data-index="${index}"\
 type="checkbox" ${failedVis[index] ? "checked" : ""}></td></tr>`).join("");
  }
  updateTabCounts(data);

  const downloadImg = $("downloadImg");
  downloadImg.href = data.overlay;
  downloadImg.download = "overlay.png";
  downloadImg.classList.remove("disabled");

  const downloadJson = $("downloadJson");
  if (downloadJson.href.startsWith("blob:")) URL.revokeObjectURL(downloadJson.href);
  const clean = Object.assign({}, data, {overlay: null, overlay_note: "诊断导出不含图像，叠加图另存 PNG"});
  lastClean = clean;
  const digest = (data.input && data.input.sha256 ? data.input.sha256.slice(0, 8) : "unknown");
  downloadJson.href = URL.createObjectURL(
    new Blob([JSON.stringify(clean, null, 2)], { type: "application/json" }));
  downloadJson.download = `recognition-${data.models.route}-${digest}.json`;
  downloadJson.classList.remove("disabled");
  $("copyJson").classList.remove("disabled");

  const pluginStatus = routePlugin && routePlugin.status ? routePlugin.status(data) : null;
  if (pluginStatus) {
    setStatus(pluginStatus.message, pluginStatus.tone);
  } else if (boardOnly) {
    setStatus(board
      ? `完成：识别 ${board.holes} 个孔位（${board.method}）${board.needs_review ? "，需复核" : ""}`
      : "孔位识别失败，详见警告", board ? "ok" : "err");
  } else {
    setStatus(`完成：${data.stats.pairs} 对，${data.stats.wires_with_holes} 对有完整孔号`, "ok");
  }
}

function scheduleRender() {
  clearTimeout(renderTimer);
  renderTimer = setTimeout(renderNow, 120);
}

async function renderNow() {
  if (!lastResult || !lastResult.render_id) return;
  const token = lastResult.render_id;
  try {
    const response = await fetch("/api/render", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(Object.assign(payload(), {
        render_id: token,
        visible_pairs: wireVis,
        visible_failed: failedVis,
      })),
    });
    const data = await response.json();
    if (!data.ok) throw new Error(data.error || "重绘失败");
    if (!lastResult || lastResult.render_id !== token) return;
    // 停在原图上时不动画布，但把最新叠加图存下来，切回去看到的是改完选项的版本
    if (!showOriginal) $("overlay").src = data.overlay;
    lastResult.overlay = data.overlay;
    $("downloadImg").href = data.overlay;
    lastResult.overlay_style = data.overlay_style;
  } catch (err) {
    if (!lastResult || lastResult.render_id !== token) return;
    setStatus("重绘失败：" + err.message, "err");
  }
}

document.addEventListener("change", (event) => {
  const input = event.target;
  if (!input.classList || !input.classList.contains("vis")) return;
  const index = parseInt(input.dataset.index, 10);
  if (input.dataset.kind === "wire") wireVis[index] = input.checked;
  else failedVis[index] = input.checked;
  scheduleRender();
});

["showHoles", "showLabels", "showEndpoints", "showMasks", "showPairs", "showStats"]
  .forEach((id) => $(id).addEventListener("change", scheduleRender));
$("markerScale").addEventListener("input", scheduleRender);
["traceWidth", "traceDash", "traceReverse", "traceReverseDash", "traceHalo",
 "failedDash", "failedColor", "traceColor", "dashOn", "dashOff"]
  .forEach((id) => $(id).addEventListener("input", scheduleRender));
["colorHole", "colorLabel", "colorEndpoint", "colorUnpaired", "colorExit", "colorEntrance"]
  .forEach((id) => $(id).addEventListener("input", () => { syncSwatches(); scheduleRender(); }));
$("paletteRow").addEventListener("input", () => { syncSwatches(); scheduleRender(); });

$("copyJson").addEventListener("click", async () => {
  if (!lastClean) return;
  try {
    await navigator.clipboard.writeText(JSON.stringify(lastClean, null, 2));
    setStatus("JSON 已复制到剪贴板", "ok");
  } catch (err) {
    setStatus("复制失败：" + err.message, "err");
  }
});

loadPrefs().then(loadModels);
</script>
</body>
</html>
"""

INDEX_HTML = (
    INDEX_HTML.replace("<!-- BC_MODEL_FIELDS -->", bc_gui.MODEL_FIELDS)
    .replace("<!-- BC_CONTROLLER_PANEL -->", bc_gui.CONTROLLER_PANEL)
    .replace("<!-- BC_TRACE_PANEL -->", bc_gui.TRACE_PANEL)
    .replace("<!-- BC_CONTROLLER_SCRIPT -->", bc_gui.CONTROLLER_SCRIPT)
)


class Handler(BaseHTTPRequestHandler):
    server_version = "MVPhotoGUI/1.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("[gui] " + (fmt % args) + "\n")

    def _send(self, status: int, body: bytes, content_type: str):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, _page_html().encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/models":
            payload = _model_api_payload()
            payload.update({
                "public_mode": _STATE["public_mode"],
                "routes": list(_STATE["routes"]),
                "device": _STATE["device"],
                "device_pref": _STATE["device_pref"],
                "auto_device": _STATE["auto_device"],
                "seg_upright": _STATE["seg_upright"],
                "devices": _STATE["devices"],
            })
            self._json(200, payload)
        elif self.path == "/api/prefs":
            self._json(200, _visible_prefs())
        elif self.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            self._json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        if self.path not in ("/api/recognize", "/api/render", "/api/prefs"):
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if length <= 0 or length > 80 * 1024 * 1024:
                raise ValueError("上传内容为空或超过 80 MB")
            request = json.loads(self.rfile.read(length).decode("utf-8"))
            if self.path == "/api/prefs":
                with _PREFS_LOCK:
                    prefs = _profile_prefs(_clean_prefs(request))
                    _write_prefs(prefs)
                self._json(200, {"ok": True, "saved": len(prefs),
                                 "path": str(_PREFS_PATH)})
                return
            if self.path == "/api/render":
                self._json(200, _render_cached(request))
                return
            route = request.get("route", "seg")
            if route not in _STATE["routes"]:
                raise ValueError("未知识别路线")
            allowed = _allowed_model_paths()
            _validate_models(
                route, request, allowed, routes=_STATE["routes"],
                require_bc_identity=_STATE["public_mode"],
            )
            image = _decode_image(request.get("image") or "")
            cache: dict = {}
            with _PIPELINE_LOCK:
                result = recognize(image, request, cache=cache)
            result["render_id"] = _cache_render(cache)
            self._json(200, result)
        except Exception as exc:
            if not isinstance(exc, ValueError):
                traceback.print_exc()
            self._json(400, {"ok": False, "error": str(exc)})


def _build_parser(route_plugins, *, public_mode: bool = False):
    description = (
        "BreadTopo photo recognition GUI. Public mode loads the fixed public "
        "model catalog for jumper segmentation, endpoint pose, and BC tracing."
        if public_mode else __doc__
    )
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--public-models", action="store_true",
                        help="仅加载公开目录中的跳线分割、pose 和 BC 固定版本")
    parser.add_argument("--public-model-catalog", default=str(public_models.DEFAULT_CATALOG),
                        help="公开模型目录 JSON")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，局域网访问用 0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--device", default="auto", help="auto / gpu / cuda:0 / xpu / cpu")
    parser.add_argument("--seg", action="append", default=[], help="额外分割权重，可重复")
    parser.add_argument("--seg-upright", action="store_true",
                        help="页面默认启用 B1 分割方向纠正，仅旋转孔阵列明确竖直的输入")
    parser.add_argument("--seg-iou", type=float, default=DEFAULT_SEG_IOU,
                        help="分割框 NMS 的 IoU 门限，默认 0.7；交叉线的轴对齐框 IoU 常高于 0.5")
    parser.add_argument("--pose", action="append", default=[], help="额外端点权重，可重复")
    parser.add_argument("--policy", action="append", default=[], help="额外 BC 策略权重，可重复")
    parser.add_argument("--prefs", default=None,
                        help="页面选项保存路径，默认 ~/.config/mv-photo-gui/prefs.json")
    for plugin in route_plugins:
        plugin.add_cli_arguments(parser)
    return parser


def _development_route_plugins():
    from photo_routes import development_plugins

    return tuple(development_plugins())


def main(argv=None) -> int:
    profile_parser = argparse.ArgumentParser(add_help=False)
    profile_parser.add_argument("--public-models", action="store_true")
    profile_options, _unknown = profile_parser.parse_known_args(argv)
    route_plugins = () if profile_options.public_models else _development_route_plugins()
    parser = _build_parser(route_plugins, public_mode=profile_options.public_models)
    options = parser.parse_args(argv)

    global _ROUTE_PLUGINS
    _ROUTE_PLUGINS = route_plugins

    global _PREFS_PATH
    _PREFS_PATH = (Path(options.prefs).expanduser().resolve() if options.prefs
                   else _default_prefs_path())
    if options.prefs and _PREFS_PATH.is_dir():
        print(f"--prefs 指向目录：{_PREFS_PATH}", file=sys.stderr)
        return 2
    if not 0 < options.seg_iou <= 1:
        print("--seg-iou 必须大于 0 且不超过 1", file=sys.stderr)
        return 2

    _STATE["public_mode"] = options.public_models
    _STATE["routes"] = _BASE_ROUTES if options.public_models else _routes_for(route_plugins)
    _STATE["route_models"] = {}
    if options.public_models:
        try:
            catalog_path = Path(options.public_model_catalog).expanduser()
            _STATE["seg"] = public_models.public_model_entries(
                "seg", options.seg, catalog_path=catalog_path,
            )
            _STATE["pose"] = public_models.public_model_entries(
                "pose", options.pose, catalog_path=catalog_path,
            )
            _STATE["policy"] = public_models.public_model_entries(
                "policy", options.policy, catalog_path=catalog_path,
            )
        except (OSError, ValueError) as exc:
            print(f"公开模型不可用：{exc}", file=sys.stderr)
            return 2
    else:
        model_entries = _internal_photo_models().model_entries
        _STATE["seg"] = model_entries("seg", options.seg)
        _STATE["pose"] = model_entries("pose", options.pose)
        _STATE["policy"] = model_entries("policy", options.policy)
        for plugin in route_plugins:
            _STATE["route_models"].update(plugin.load_models(options, model_entries))
    _STATE["seg_upright"] = options.seg_upright
    _STATE["seg_iou"] = options.seg_iou
    _STATE["device_pref"] = (
        "gpu" if options.device in {"xpu", "cuda", "cuda:0"}
        else options.device if options.device in DEVICE_CHOICES else "auto"
    )
    _STATE["device"] = resolve_device(options.device)
    _STATE["auto_device"] = resolve_device("auto")
    _STATE["devices"] = available_devices()
    if not _STATE["pose"]:
        print("未找到端点权重：seg/bc 路线不可用，board 路线仍可使用；"
              "可用 --pose 追加权重。", file=sys.stderr)
    elif not _STATE["seg"]:
        print("未找到分割权重：seg 路线不可用（bc 路线只需要端点+策略）；"
              "可用 --seg 追加权重。", file=sys.stderr)
    elif not _STATE["policy"]:
        print("未找到 BC 策略权重：bc 路线不可用；可用 --policy 追加权重。",
              file=sys.stderr)
    for plugin in route_plugins:
        for warning in plugin.model_warnings(_STATE):
            print(warning, file=sys.stderr)

    httpd = ThreadingHTTPServer((options.host, options.port), Handler)
    print(f"MV 照片识别 GUI: http://{options.host}:{options.port}", flush=True)
    usable = " / ".join(
        item["label"] for item in _STATE["devices"] if item["available"]
    ) or "CPU"
    extension_models = ", ".join(
        f"{plugin.MODEL_API_KEY} {len(_STATE['route_models'].get(plugin.MODEL_API_KEY, []))}"
        for plugin in route_plugins
    ) or "无"
    print(f"设备 {_STATE['device']}（auto 解析为 {_STATE['auto_device']}，"
          f"页面可选 {usable}）；分割 {len(_STATE['seg'])} 个，"
          f"端点 {len(_STATE['pose'])} 个，BC 策略 {len(_STATE['policy'])} 个，"
          f"公开模式={_STATE['public_mode']}，扩展路线模型 {extension_models}",
          flush=True)
    print(f"页面选项保存到 {_PREFS_PATH}（已有 {len(_read_prefs())} 项）", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
