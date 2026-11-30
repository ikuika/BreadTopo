"""命令行入口：python -m boardmap --auto --image photo.jpg -o map.json

也可用人工控制点：python -m boardmap --point A1:120,88 --point J63:400,300。
"""

import argparse
import json
import math
import statistics
import sys

from .detect import detect_hole_centroids, load_image, points_in_quad
from .mapping import (
    MappingError,
    build_hole_map,
    load_controls,
    refine_rails,
    snap_holes,
)
from .profile import BoardProfile, ProfileError


LABELED_HOLES = {"A1", "A63", "J1", "J63", "F1", "F63"}


def _parse_quad(text):
    """解析 x1,y1;x2,y2;x3,y3;x4,y4 形式的板壳四角。"""
    import numpy as np

    points = []
    for chunk in text.split(";"):
        values = chunk.strip().split(",")
        if len(values) != 2:
            raise ValueError(f"无法解析板框点: {chunk}")
        points.append([float(values[0]), float(values[1])])
    if len(points) != 4:
        raise ValueError("--quad 需要四个角点")
    return np.array(points, dtype=float)


def image_info(path):
    if not path:
        return {}
    info = {"path": path}
    try:
        from PIL import Image
    except ImportError:
        return info
    try:
        with Image.open(path) as image:
            info["width"], info["height"] = image.size
    except OSError as exc:
        print(f"读取图像尺寸失败: {exc}", file=sys.stderr)
    return info


def _snap_radius(holes, profile):
    """吸附半径随孔的像素间距缩放，避免大图/小图上固定 3.5px 失准。"""
    lookup = {hole["id"]: hole for hole in holes}
    label = profile.terminal_rows[0]
    gaps = []
    for col in range(1, profile.cols):
        first = lookup.get(f"{label}{col}")
        second = lookup.get(f"{label}{col + 1}")
        if first and second:
            gaps.append(math.hypot(second["u"] - first["u"], second["v"] - first["v"]))
    if not gaps:
        return 3.5
    return max(3.5, 0.6 * float(statistics.median(gaps)))


def draw_overlay(image_path, holes, output_path, radius=3):
    """在照片副本上标出孔位，用于人工确认映射是否落在真实孔上。"""
    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:
        raise MappingError("绘制叠加图需要安装 Pillow") from exc

    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    for hole in holes:
        u, v = hole["u"], hole["v"]
        draw.ellipse([u - radius, v - radius, u + radius, v + radius], outline=(255, 0, 0))
        if hole["id"] in LABELED_HOLES:
            draw.text((u + radius + 1, v - radius), hole["id"], fill=(0, 90, 255))
    image.save(output_path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="boardmap",
        description="根据人工控制点建立照片像素坐标与面包板孔位编号的映射",
    )
    parser.add_argument("--profile", help="板型配置 JSON，缺省使用内置 830 标准板")
    parser.add_argument("--controls", help="控制点 JSON 文件")
    parser.add_argument(
        "--point",
        action="append",
        default=[],
        metavar="孔位:u,v",
        help="控制点，例如 A1:120,88，可重复",
    )
    parser.add_argument("--image", help="原始照片路径，用于记录尺寸并检查投影范围")
    parser.add_argument("--auto", action="store_true", help="自动检测板框与孔阵列，替代人工控制点")
    parser.add_argument(
        "--quad",
        help="板壳四角像素（x1,y1;x2,y2;x3,y3;x4,y4），提供后跳过颜色外框检测",
    )
    parser.add_argument("--no-snap", action="store_true", help="自动模式下不把孔位吸附到灰度检测到的孔心")
    parser.add_argument("--flip", action="store_true", help="自动模式下按 180° 倒置解读板子（A 端在右）")
    parser.add_argument(
        "--confirm-orientation",
        action="store_true",
        help="自动模式下显式确认照片方向（默认 A 端在左；与 --flip 同用则确认倒置）",
    )
    parser.add_argument(
        "--column-shift",
        type=int,
        default=0,
        help="列锚点整体错窗口时按整数列修正配准（-10..10）；丝印 A1 被标成 A3 就填 -2",
    )
    parser.add_argument("--draw", help="输出叠加图路径，在照片副本上标出全部孔位")
    parser.add_argument("-o", "--output", help="输出 JSON 路径，缺省打印到标准输出")
    parser.add_argument("--indent", type=int, default=2, help="输出缩进，默认 2")
    args = parser.parse_args(argv)

    try:
        profile = BoardProfile.load(args.profile) if args.profile else BoardProfile.standard_830()
    except (OSError, json.JSONDecodeError, ProfileError) as exc:
        print(f"板型配置无效: {exc}", file=sys.stderr)
        return 2

    auto_info = None
    if args.auto:
        if not args.image:
            print("--auto 需要同时提供 --image", file=sys.stderr)
            return 2
        try:
            from .auto import auto_controls
            from .detect import load_image
        except ImportError as exc:
            print(f"自动模式需要 opencv-python: {exc}", file=sys.stderr)
            return 2
        try:
            outer = _parse_quad(args.quad) if args.quad else None
            auto_info = auto_controls(
                load_image(args.image),
                profile,
                flip=args.flip,
                orientation_confirmed=args.confirm_orientation,
                outer=outer,
                column_shift=args.column_shift,
            )
        except (OSError, MappingError, ValueError) as exc:
            print(f"自动检测失败: {exc}", file=sys.stderr)
            return 2
        controls = auto_info.get("dense_controls") or auto_info["controls"]
    else:
        try:
            controls = load_controls(args.point, args.controls)
        except (OSError, json.JSONDecodeError, MappingError) as exc:
            print(f"控制点无效: {exc}", file=sys.stderr)
            return 2

    try:
        result = build_hole_map(
            profile,
            controls,
            image_info(args.image),
            degree=auto_info.get("mapping_degree", 1) if auto_info else 1,
        )
    except (OSError, json.JSONDecodeError, MappingError) as exc:
        print(f"映射失败: {exc}", file=sys.stderr)
        return 2

    if auto_info and not args.no_snap and args.image:
        centers = detect_hole_centroids(load_image(args.image))
        result["holes"], snapped = snap_holes(
            result["holes"],
            centers,
            radius=_snap_radius(result["holes"], profile),
            profile=profile,
        )
        result["holes"], refined = refine_rails(result["holes"], centers, profile)
        result["stats"]["snapped_holes"] = snapped
        result["stats"]["refined_rail_holes"] = refined

    if auto_info:
        result["auto"] = {
            "quad": [
                [round(float(value), 3) for value in point] for point in auto_info["quad"]
            ],
            "orientation": auto_info["orientation"],
            "method": auto_info["detection"]["method"],
            "mapping_degree": auto_info.get("mapping_degree", 1),
            "frame_homography": [
                [round(float(value), 8) for value in row]
                for row in auto_info["frame_homography"]
            ],
            "area_ratio": round(auto_info["detection"]["area_ratio"], 4),
            "alignment_score": round(auto_info["alignment_score"], 3),
        }
        quality = auto_info.get("quality")
        if quality:
            # 新增字段，旧字段保持不变；覆盖度与编号置信分块输出。
            result["quality"] = quality
            result["needs_review"] = bool(quality["needs_review"])
            for item in quality.get("reasons", []):
                if item.get("blocking"):
                    result["diagnostics"].append(
                        {
                            "level": "warning",
                            "code": item["code"],
                            "message": item["message"],
                        }
                    )
        if auto_info["alignment_score"] < 0.55:
            result["diagnostics"].append(
                {
                    "level": "warning",
                    "code": "AUTO_ALIGNMENT_SUSPECT",
                    "message": (
                        f"仅 {auto_info['alignment_score']:.0%} 的孔位落在暗孔上，"
                        "自动对齐可能整体偏移，请用叠加图确认或改用人工控制点"
                    ),
                }
            )

    if args.draw:
        if not args.image:
            print("--draw 需要同时提供 --image", file=sys.stderr)
            return 2
        try:
            holes = result["holes"]
            if auto_info:
                keep = points_in_quad(
                    [(hole["u"], hole["v"]) for hole in holes], auto_info["quad"]
                )
                holes = [hole for hole, inside in zip(holes, keep) if inside]
            draw_overlay(args.image, holes, args.draw)
        except (OSError, MappingError) as exc:
            print(f"绘制叠加图失败: {exc}", file=sys.stderr)
            return 2

    text = json.dumps(result, ensure_ascii=False, indent=args.indent)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
        print(
            f"已写入 {args.output}：{result['stats']['holes']} 个孔位，"
            f"控制点误差中位数 {result['stats']['reprojection_error_median_px']}px"
            + ("；需复核" if result.get("needs_review") else "")
        )
    else:
        print(text)
    return 0
