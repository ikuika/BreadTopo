"""Blender 批量入口：随机取景和光照，导出跳线和轴向电阻的 RGB 与真值。"""

import argparse
import json
import math
import os
import random
import struct
import sys
import time
import zlib
from importlib.util import find_spec
from itertools import product
from pathlib import Path

import numpy as np

import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from breadboard import build, labels, scene as board_scene  # noqa: E402
from breadboard.geometry import chamfered_prism, rounded_rect  # noqa: E402
from breadboard.materials import _principled  # noqa: E402
from breadboard.params import BoardSpec, DEFAULT_CONFIG, V2_CONFIG  # noqa: E402
from jumper.geometry import COLORS, MAX_JUMPERS, PIN_WIDTH_MM, build_jumpers  # noqa: E402
from mesh_instances import evaluated_mesh  # noqa: E402
JUMPER_PART_NAMES = {
    1: "jacket", 2: "housing_end_1", 3: "housing_end_2",
    4: "contact_end_1", 5: "contact_end_2",
}


class CameraProjection:
    """针孔相机，使用与现有孔位标签一致的 OpenCV 像素中心约定。"""

    def __init__(self, scene, camera):
        render = scene.render
        self.width, self.height = render.resolution_x, render.resolution_y
        frame = [v / -v.z for v in camera.data.view_frame(scene=scene)]
        left, right = min(v.x for v in frame), max(v.x for v in frame)
        bottom, top = min(v.y for v in frame), max(v.y for v in frame)
        self.fx = self.width / (right - left)
        self.fy = self.height / (top - bottom)
        self.cx = -left * self.fx - 0.5
        self.cy = top * self.fy - 0.5
        world_to_blender_camera = camera.matrix_world.inverted()
        self.world_to_cv = Matrix.Diagonal((1, -1, -1, 1)) @ world_to_blender_camera
        self.origin = camera.matrix_world.translation
        axes = camera.matrix_world.to_3x3().col
        self.step_x = axes[0] / self.fx
        self.step_y = -axes[1] / self.fy
        self.first_ray = -axes[2] - self.cx * self.step_x - self.cy * self.step_y

    def project(self, point):
        x, y, depth = self.world_to_cv @ point
        return self.fx * x / depth + self.cx, self.fy * y / depth + self.cy, depth

    def keypoint(self, xyz_mm):
        u, v, depth = self.project(Vector(xyz_mm) / 1000.0)
        return {
            "xyz_mm": [round(value, 5) for value in xyz_mm],
            "u": round(u, 4),
            "v": round(v, 4),
            "depth_m": round(depth, 8),
            "in_frame": depth > 0 and -0.5 <= u < self.width - 0.5 and -0.5 <= v < self.height - 0.5,
        }

    def metadata(self, camera):
        return {
            "location_m": list(self.origin),
            "rotation_quaternion": list(camera.rotation_quaternion),
            "lens_mm": camera.data.lens,
            "sensor_width_mm": camera.data.sensor_width,
            "intrinsics_px": [[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]],
            "world_to_camera_cv": [list(row) for row in self.world_to_cv],
        }


def _bounds(points):
    return [tuple(min(p[i] for p in points) for i in range(3)),
            tuple(max(p[i] for p in points) for i in range(3))]


def _box_corners(points):
    lo, hi = _bounds(points)
    return list(product(*zip(lo, hi)))


def _board_base(spec):
    if spec.base_offset <= 0:
        return
    outline = rounded_rect(spec.length / 1000.0 - 0.0015, spec.width / 1000.0 - 0.0015,
                           spec.corner_radius / 1000.0)
    upper = spec.base_offset / 1000.0
    foam_top = upper * 2 / 3
    for name, z0, z1, color, metallic in (
        ("board-adhesive", -0.0002, foam_top, (0.21, 0.21, 0.19), 0.0),
        ("board-backing", foam_top, upper + 0.00003, (0.47, 0.49, 0.50), 0.65),
    ):
        obj, _ = chamfered_prism(name, outline, z0, z1, 0.00004)
        material, _, _ = _principled(name, color, 0.64, metallic)
        obj.data.materials.append(material)


def _lighting(scene, rng, target, photo_shadow_ratio=0.0, profile="studio"):
    background = rng.choice(("wood", "grey", "white", "dark"))
    table = board_scene.add_table(background)
    table.rotation_euler.z = rng.uniform(0.0, math.pi)
    world_color = [rng.uniform(0.61, 0.80), 0.74, rng.uniform(0.69, 0.87)]
    world_strength = rng.uniform(0.23, 0.50)
    if profile == "indoor-low":
        world_strength *= 0.52
    board_scene.add_world(scene, world_color, world_strength)
    key_azimuth = rng.uniform(-180.0, 180.0)
    setups = [
        (key_azimuth, rng.uniform(32, 72), rng.uniform(0.28, 0.44),
         rng.uniform(5.2, 11.0), rng.uniform(0.08, 0.29)),
        (key_azimuth + rng.uniform(125, 225), rng.uniform(25, 64), rng.uniform(0.28, 0.48),
         rng.uniform(1.1, 4.2), rng.uniform(0.16, 0.40)),
    ]
    photo_shadow = False
    if photo_shadow_ratio > 0 and rng.random() < photo_shadow_ratio:
        # 真实照片的清晰投影来自低角度小光源；默认大面积光阴影几乎不可见。
        setups.append((key_azimuth + rng.uniform(-40, 40), rng.uniform(12, 26),
                       rng.uniform(0.5, 0.9), rng.uniform(0.5, 1.6), rng.uniform(0.03, 0.09)))
        photo_shadow = True
    objects = [table]
    lights = []
    for index, (azimuth, elevation, distance, power, size) in enumerate(setups):
        if profile == "indoor-low":
            if index == 0:
                # 靠近板子的一侧小灯，板上出现可见的距离衰减与局部投影。
                elevation -= 7.0
                distance *= 0.75
                power *= 0.43
                size *= 0.66
            else:
                power *= 0.35 if index == 1 else 0.55
        az, el = math.radians(azimuth), math.radians(elevation)
        direction = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
        location = Vector(target) + distance * direction
        color = (rng.uniform(0.89, 1.0), rng.uniform(0.92, 1.0), rng.uniform(0.86, 1.0))
        objects.append(board_scene._area_light(f"jumper-light-{index}", location, target, power, size, color))
        lights.append({"location_m": list(location), "target_m": list(target),
                       "power_w": power, "size_m": size, "color_linear": list(color)})
    return objects, {
        "background": background, "background_rotation_rad": table.rotation_euler.z,
        "world_color_linear": world_color, "world_strength": world_strength, "lights": lights,
        "photo_shadow": photo_shadow,
    }


def _fits_frame(scene, camera, points, margin=0.01):
    """粗检一批世界坐标是否都落在画面内（留 1% 边距）。"""
    if not points:
        return True
    from bpy_extras.object_utils import world_to_camera_view

    low, high = margin, 1.0 - margin
    for point in points:
        co = world_to_camera_view(scene, camera, Vector(point))
        if co.z <= 0 or not (low <= co.x <= high and low <= co.y <= high):
            return False
    return True


def _camera(scene, rng, bounds, top_z, must_fit=None):
    pose = {
        "azimuth_deg": rng.uniform(-180.0, 180.0),
        "elevation_deg": rng.uniform(41.0, 89.0),
        "roll_deg": rng.uniform(-26.0, 26.0),
        "fill": rng.uniform(0.70, 0.90),
        "lens_mm": rng.uniform(30.0, 63.0),
    }
    limits = (scene.render.resolution_x, scene.render.resolution_y)
    offset_x, offset_y = rng.uniform(-0.035, 0.035), rng.uniform(-0.035, 0.035)
    camera = None
    for attempt in range(8):
        camera = board_scene.place_camera(
            scene, bounds, lens_mm=pose["lens_mm"], azimuth_deg=pose["azimuth_deg"],
            elevation_deg=pose["elevation_deg"], roll_deg=pose["roll_deg"],
            fill=pose["fill"], target_z=top_z,
        )
        camera.data.clip_start = 0.005
        camera.data.clip_end = 10.0
        _, _, cx, cy = board_scene._project_bounds(scene, camera, bounds)
        camera.data.shift_x = (cx - 0.5 - offset_x) * limits[0] / max(limits)
        camera.data.shift_y = (cy - 0.5 - offset_y) * limits[1] / max(limits)
        bpy.context.view_layer.update()
        if _fits_frame(scene, camera, must_fit):
            break
        # 板端必须完整入画：先收回随机偏移，再退一步拉远。
        offset_x *= 0.5
        offset_y *= 0.5
        pose["fill"] *= 0.93
    return camera, {**pose, "offset_fraction": [offset_x, offset_y]}


def _component_surface(components, depsgraph):
    groups = {}
    vertices, triangles, part_ids = [], [], []
    for component in components:
        points, faces, local_ids = evaluated_mesh(component, depsgraph)
        instance_id = component.instance_id
        groups[instance_id] = points
        start = len(vertices)
        vertices.extend(points)
        triangles.extend(tuple(start + i for i in face) for face in faces)
        part_ids.extend((instance_id, part_id) for part_id in local_ids)
    surface = BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
    return groups, surface, part_ids, vertices, triangles


def _png_grayscale(path, width, height, pixels):
    """以 8 位灰度 PNG 写整数 ID，避免颜色管理和抗锯齿修改标签值。"""
    def chunk(kind, payload):
        data = kind + payload
        return struct.pack(">I", len(payload)) + data + struct.pack(">I", zlib.crc32(data))

    scanlines = b"".join(b"\0" + pixels[start:start + width] for start in range(0, len(pixels), width))
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")
    )


def _candidate_pixels(projection, vertices, triangles):
    """投影三角面包围盒并集，得到需要精确求交的像素。

    包围盒包含三角形覆盖的全部像素中心，因此结果与全图逐像素扫描一致。
    """
    width, height = projection.width, projection.height
    candidate = np.zeros((height, width), dtype=bool)
    for a, b, c in triangles:
        points = [projection.project(vertices[index]) for index in (a, b, c)]
        if any(depth <= 0 for _, _, depth in points):
            continue
        xs = [point[0] for point in points]
        ys = [point[1] for point in points]
        x0 = max(0, math.floor(min(xs)))
        x1 = min(width - 1, math.ceil(max(xs)))
        y0 = max(0, math.floor(min(ys)))
        y1 = min(height - 1, math.ceil(max(ys)))
        if x0 <= x1 and y0 <= y1:
            candidate[y0:y1 + 1, x0:x1 + 1] = True
    return candidate


def _masks(projection, groups, surface, part_ids, board_surface, vertices, triangles,
           component_kinds, *, legacy, part_names_by_kind):
    amodal_bounds = {}
    for instance_id, instance_vertices in groups.items():
        projected = [projection.project(v) for v in instance_vertices]
        if any(depth <= 0 for _, _, depth in projected):
            raise RuntimeError("元件几何进入相机后方")
        amodal_bounds[instance_id] = _bounds(projected)
    (left, top, _), (right, bottom, _) = _bounds(
        [corner for bounds in amodal_bounds.values() for corner in bounds]
    )
    width, height = projection.width, projection.height
    x0, x1 = max(0, math.floor(left)), min(width - 1, math.ceil(right))
    y0, y1 = max(0, math.floor(top)), min(height - 1, math.ceil(bottom))
    if x0 > x1 or y0 > y1:
        raise RuntimeError("元件完全位于画外")
    part_pixels = {i: bytearray(width * height) for i in groups}
    instance_pixels = bytearray(width * height)
    part_names = {i: part_names_by_kind[kind] for i, kind in component_kinds.items()}
    counts = {i: dict.fromkeys(part_names[i], 0) for i in groups}
    boxes = {i: [width, height, -1, -1] for i in groups}
    origin, step_x, step_y = projection.origin, projection.step_x, projection.step_y
    first_ray = projection.first_ray
    hit_component, hit_board = surface.ray_cast, board_surface.ray_cast
    if os.environ.get("MASKS_FULL_SCAN"):
        pixels = ((y, x) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1))
    else:
        rows, cols = np.nonzero(_candidate_pixels(projection, vertices, triangles))
        pixels = zip(rows.tolist(), cols.tolist())
    for y, x in pixels:
        direction = (first_ray + x * step_x + y * step_y).normalized()
        _, _, face, depth = hit_component(origin, direction)
        if face is None or hit_board(origin, direction, depth)[2] is not None:
            continue
        instance_id, part_id = part_ids[face]
        pixel = y * width + x
        instance_pixels[pixel] = instance_id
        part_pixels[instance_id][pixel] = part_id
        counts[instance_id][part_id] += 1
        x_min, y_min, x_max, y_max = boxes[instance_id]
        boxes[instance_id] = [min(x_min, x), min(y_min, y), max(x_max, x), max(y_max, y)]
    if legacy and len(groups) == 1 and not all(counts[1][part_id] for part_id in (1, 2, 3)):
        raise RuntimeError("当前视图中线身或接头没有可见像素，请提高分辨率或更改种子")
    annotations = {}
    for instance_id, ((left, top, _), (right, bottom, _)) in amodal_bounds.items():
        pixels = sum(counts[instance_id].values())
        x0, y0, x1, y1 = boxes[instance_id]
        annotations[instance_id] = {
            "visible_bbox_xywh": [x0, y0, x1 - x0 + 1, y1 - y0 + 1] if pixels else None,
            "amodal_bbox_xywh": [round(v, 4) for v in (left, top, right - left, bottom - top)],
            "visible_pixels": pixels,
            "parts": {part_id: {"name": name, "visible_pixels": counts[instance_id][part_id]}
                      for part_id, name in part_names[instance_id].items()},
            "truncated": left < -0.5 or top < -0.5 or right > width - 0.5 or bottom > height - 0.5,
        }
    return annotations, instance_pixels, part_pixels


def _annotate_holes(data, components, projection, surface, part_ids, board_surface,
                    component_kinds, *, legacy):
    connected = {
        end.hole_id: (component.instance_id, i)
        for component in components for i, end in enumerate(component.endpoints, start=1)
    }
    for hole in data["holes"]:
        occluding_id = None
        if hole["in_frame"] and surface is not None:
            ray = Vector(hole["xyz_mm"]) / 1000.0 - projection.origin
            direction = ray.normalized()
            _, _, face, depth = surface.ray_cast(projection.origin, direction, ray.length - 1e-7)
            if face is not None and (legacy or board_surface.ray_cast(projection.origin, direction, depth)[2] is None):
                occluding_id = part_ids[face][0]
        occluders = ["board"] if hole["occluded"] else []
        if occluding_id is not None:
            occluders.append(component_kinds[occluding_id])
        instance_id, endpoint = connected.get(hole["id"], (None, None))
        hole["occupied"] = instance_id is not None
        if legacy:
            hole["jumper_endpoint"] = endpoint
        hole.update(
            occluded_by=occluders,
            occluded=bool(occluders),
            visible=hole["in_frame"] and not occluders,
        )
        if legacy:
            if len(components) > 1:
                hole["jumper_instance_id"] = instance_id
                hole["occluding_jumper_instance_id"] = occluding_id
        else:
            hole["occupied_by"] = ({"instance_id": instance_id, "endpoint": endpoint}
                                   if instance_id is not None else None)
            hole["occluding_instance_id"] = occluding_id
    visible = [hole for hole in data["holes"] if hole["visible"]]
    pitches = sorted(hole["pitch_px"] for hole in visible if hole["pitch_px"])
    data["stats"].update(
        visible=len(visible), occluded=sum(hole["occluded"] for hole in data["holes"]),
        median_pitch_px=pitches[len(pitches) // 2] if pitches else None,
        occupied=len(connected),
    )
    return {hole["id"]: hole for hole in data["holes"]}


def _annotate_jumper(jumper, projection, holes_by_id):
    ends = []
    for i, end in enumerate(jumper.endpoints, start=1):
        hole = holes_by_id[end.hole_id]
        ends.append({
            "index": i, "hole_id": end.hole_id, "region": end.region, "yaw_deg": end.yaw_deg,
            "insertion_depth_mm": round(end.mouth_mm[2] - end.pin_tip_mm[2], 5),
            "hole_mouth": {**projection.keypoint(end.mouth_mm),
                           "visible": hole["visible"], "occluded_by": hole["occluded_by"]},
            "housing_base": projection.keypoint(end.housing_base_mm),
            "wire_exit": projection.keypoint(end.wire_exit_mm),
            "pin_tip": projection.keypoint(end.pin_tip_mm),
            "housing_part_id": i + 1, "contact_part_id": i + 3,
        })
    item = {
        "instance_id": jumper.instance_id, "category": "dupont_male_male",
        "color": jumper.color, "jacket_srgb_hex": "#" + COLORS[jumper.color],
        "wire_diameter_mm": round(jumper.diameter_mm, 5), "pin_width_mm": PIN_WIDTH_MM,
        "housing_width_mm": round(jumper.housing_width_mm, 5),
        "free_wire_length_mm": round(jumper.length_mm, 5),
        "min_bend_radius_mm": round(jumper.min_bend_radius_mm, 5),
        "hairpin_loop": round(jumper.loop, 4),
        "endpoints": ends,
        "centerline": [projection.keypoint(p) for p in jumper.centerline_mm],
    }
    if jumper.nominal_length_mm is not None:
        item["nominal_wire_length_mm"] = jumper.nominal_length_mm
    return item


def _exit_visibility(jumper, projection, surface, part_ids, board_surface):
    """多线样本：检查出线中心的视线是否先命中本线的护套。"""
    result = []
    for end in jumper.endpoints:
        point = Vector(end.wire_exit_mm) / 1000.0
        ray = point - projection.origin
        distance = ray.length
        direction = ray.normalized()
        location, _, face, depth = surface.ray_cast(projection.origin, direction, distance + 0.01)
        visible = False
        if face is not None:
            instance_id, part_id = part_ids[face]
            visible = (instance_id == jumper.instance_id and part_id == 1
                       and (location - point).length <= 0.02)
        if visible and board_surface is not None:
            visible = board_surface.ray_cast(projection.origin, direction, depth)[2] is None
        result.append(visible)
    return result


def _write_masks(out, name, projection, instance_pixels, part_pixels, annotations,
                 component_kinds, *, legacy):
    width, height = projection.width, projection.height
    indexed = not legacy or len(annotations) > 1
    binary_lut = bytes([0] + [255] * 255)
    for instance_id, pixels in part_pixels.items():
        prefix = "j" if component_kinds[instance_id] == "jumper" else "r"
        stem = f"{name}_{prefix}{instance_id:03d}" if indexed else name
        mask, part_mask = f"masks/{stem}.png", f"part_masks/{stem}.png"
        _png_grayscale(out / mask, width, height, pixels.translate(binary_lut))
        _png_grayscale(out / part_mask, width, height, pixels)
        annotations[instance_id].update(mask=mask, mask_foreground_value=255, part_mask=part_mask)
    if indexed:
        directory = out / "instance_masks"
        directory.mkdir(exist_ok=True)
        path = directory / f"{name}.png"
        _png_grayscale(path, width, height, instance_pixels)
        return path.relative_to(out).as_posix()
    return None


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    mode = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    mode.add_argument("--jumpers-only", action="store_true")
    mode_options, _ = mode.parse_known_args(argv)
    resistor_cli = None
    if not mode_options.jumpers_only and find_spec("resistor") is not None:
        from resistor import render_adapter

        resistor_cli = render_adapter
    parser = argparse.ArgumentParser(description=__doc__, parents=[mode])
    if resistor_cli is not None:
        resistor_cli.add_arguments(parser)
    parser.add_argument("--out", type=Path, help="输出目录，跳线场景缺省使用 out/jumpers")
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1,
                        help="相邻样本的索引间隔；用冻结清单的场景组步长可直接复现其索引")
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument("--resolution", type=int, nargs=2, default=(1440, 1080), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--jumpers", type=int, nargs="+", metavar="N",
                        help="每张的跳线数量：一个值为固定数量，两个值为闭区间抽样")
    parser.add_argument("--holes", type=str, nargs=2, action="append", metavar=("HOLE_1", "HOLE_2"),
                        help="指定一根线的孔对，可重复；重复顺序即实例顺序")
    parser.add_argument("--wire-lengths", type=float, nargs="+", metavar="MM",
                        help="名义自由线长档位；缺省沿用 50、75、100、150 mm 及旧跨距筛选")
    parser.add_argument("--placement-order", choices=("auto", "jumpers-first"), default="auto",
                        help="auto 时随机混合场景先放电阻；jumpers-first 先放跳线再避让电阻，便于固定跳线布局做对照")
    parser.add_argument("--framing", choices=("components", "board"), default="components",
                        help="取景包含全部元件（默认）或只按板面取景；后者让混合场景与纯跳线场景机位一致")
    parser.add_argument("--groups", type=int, default=1,
                        help="场景分组数；大于 1 时同组共用背景与灯光")
    parser.add_argument("--noise", action="store_true", help="关闭降噪并随机降低采样数，模拟相机噪声")
    parser.add_argument("--same-color-ratio", type=float, default=0.0,
                        help="复用已出现颜色的概率（制造同色跳线）")
    parser.add_argument("--crossing-ratio", type=float, default=0.0,
                        help="构造板面投影相交孔对的概率（制造交叉跳线）")
    parser.add_argument("--hairpin-ratio", type=float, default=0.0,
                        help="发夹弯走线概率：出线先背离对端绕环再折返，弯曲半径门槛放松到 2.8mm")
    parser.add_argument("--min-bend-radius", type=float, default=None, metavar="MM",
                        help="覆盖默认 5mm 最小弯曲半径（发夹族默认 2.8mm）")
    parser.add_argument("--photo-shadow-ratio", type=float, default=0.0,
                        help="追加低 elevation 小面积主光的概率，制造照片样清晰投影阴影")
    parser.add_argument("--lighting", choices=("studio", "indoor-low"), default="studio",
                        help="indoor-low 使用靠近板侧的小灯和弱补光，模拟较暗、不均匀的室内照明")
    parser.add_argument("--focus-fstop", type=float, default=None, metavar="F",
                        help="启用景深，指定光圈 f 值；默认关闭")
    parser.add_argument("--focus-height", type=float, default=0.0, metavar="MM",
                        help="对焦平面相对板面高度（毫米）")
    parser.add_argument("--light-warmth", type=float, default=0.0, metavar="W",
                        help="灯光暖色偏移，范围 -1 到 1，默认 0")
    parser.add_argument("--denoise", action=argparse.BooleanOptionalAction, default=False,
                        help="是否启用降噪；实测降噪每张多耗 2.2 s 且画面无可见差异，默认关闭")
    parser.add_argument("--board-model", choices=("v1", "v2"), default="v2")
    parser.add_argument("--board-finish", choices=build.BOARD_FINISHES, default="standard",
                        help="v2 实拍参考饰面；photo-funnel 含立体漏斗孔口和孔内夹片")
    parser.add_argument("--board-config", type=Path)
    parser.add_argument("--texture", type=Path)
    parser.add_argument("--save-blend", action="store_true")
    options = parser.parse_args(argv)
    if options.focus_fstop is not None and options.focus_fstop <= 0:
        parser.error("--focus-fstop 必须大于 0")
    if not -1 <= options.light_warmth <= 1:
        parser.error("--light-warmth 必须在 -1 到 1 之间")
    if options.wire_lengths is not None and (
        any(not math.isfinite(length) or length <= 6 for length in options.wire_lengths)
        or len(set(options.wire_lengths)) != len(options.wire_lengths)
    ):
        parser.error("--wire-lengths 须为大于 6 mm 的互异有限值")
    if options.board_finish != "standard" and options.board_model != "v2":
        parser.error("实拍参考饰面仅支持 --board-model v2")
    if options.stride < 1:
        parser.error("stride 必须为正数")
    if min(options.resolution) < 256 or options.samples < 1 or options.count < 1 or options.start_index < 0:
        parser.error("宽和高至少 256，samples 和 count 必须为正数，start-index 必须非负")
    if not 0 <= options.hairpin_ratio <= 1 or not 0 <= options.photo_shadow_ratio <= 1:
        parser.error("--hairpin-ratio 与 --photo-shadow-ratio 必须在 0 到 1 之间")
    if options.min_bend_radius is not None and options.min_bend_radius <= 0.7:
        parser.error("--min-bend-radius 必须大于线径的一半（0.7mm）")
    if options.groups < 1:
        parser.error("--groups 必须为正数")
    if options.jumpers is not None and (
        len(options.jumpers) not in (1, 2)
        or not 0 <= options.jumpers[0] <= options.jumpers[-1] <= MAX_JUMPERS
    ):
        parser.error(f"--jumpers 接受 0 至 {MAX_JUMPERS} 的单个数量或按升序排列的两个数量")
    if options.holes and options.jumpers is not None:
        if len(options.jumpers) > 1 or options.jumpers[0] != len(options.holes):
            parser.error("指定 --holes 时 --jumpers 须省略或等于孔对数量")
    options.component_adapter = None
    options.component_schema = False
    if resistor_cli is not None and resistor_cli.configure(options, parser):
        options.component_adapter = resistor_cli
        options.component_schema = True
    if options.out is None:
        folder = options.component_adapter.output_folder(options) if options.component_schema else "jumpers"
        options.out = ROOT / "out" / folder
    if options.board_config is None:
        options.board_config = V2_CONFIG if options.board_model == "v2" else DEFAULT_CONFIG
    if options.texture is None:
        legend = "legend_830_v2.png" if options.board_model == "v2" else "legend_830.png"
        options.texture = ROOT / "assets" / legend
    if not options.texture.is_file():
        parser.error(f"找不到板面贴图 {options.texture}")
    return options


def _sample_count(options, index):
    """返回本张的跳线数量和指定孔对；数量受种子和索引控制，可复现。"""
    if options.holes:
        return len(options.holes), [tuple(pair) for pair in options.holes]
    values = options.jumpers or [0 if options.component_schema else 1]
    return _sample_range(values, f"dupont-v1/{options.seed}/{index}/count"), None


def _sample_range(values, seed):
    return values[0] if len(values) == 1 else random.Random(seed).randint(*values)


def _build_components(options, spec, index, board_surface, jumper_seed):
    count, holes = _sample_count(options, index)
    jumper_kwargs = {
        "board_surface": board_surface, "same_color_ratio": options.same_color_ratio,
        "crossing_ratio": options.crossing_ratio,
        "hairpin_ratio": options.hairpin_ratio,
        "min_bend_radius_mm": options.min_bend_radius,
        "wire_lengths_mm": options.wire_lengths,
    }
    if options.component_adapter is not None:
        return options.component_adapter.build_components(
            options, spec, index, count, holes, jumper_seed, jumper_kwargs, _sample_range,
        )
    return build_jumpers(spec, random.Random(jumper_seed), count, holes, **jumper_kwargs), []


def _capture(options, scene, spec, board, world_holes, board_corners, board_surface, out, index):
    legacy = not options.component_schema
    prefix = "jumper" if legacy else "resistor"
    name = f"{prefix}_{options.seed}_{index:06d}"
    label_path = out / "labels" / f"{name}.json"
    if label_path.exists():
        raise FileExistsError(f"样本 {name} 已存在，请选择其他 --out 或 --start-index")
    seeds = {kind: random.Random(f"dupont-v1/{options.seed}/{index}/{kind}").getrandbits(32)
             for kind in ("geometry", "scene", "cycles")}
    rng = random.Random(seeds["scene"])
    profile = bool(os.environ.get("PROFILE_PHASES"))
    stamps = []

    def stamp(label):
        if profile:
            stamps.append((label, time.perf_counter()))

    stamp("start")
    jumpers, resistors = _build_components(options, spec, index, board_surface, seeds["geometry"])
    components = [*jumpers, *resistors]
    kinds = {item.instance_id: kind for kind, items in (("jumper", jumpers), ("resistor", resistors))
             for item in items}
    stamp("jumpers")
    exposure = rng.uniform(-0.62, -0.08)
    group = index % options.groups if options.groups > 1 else 0
    scene_rng = random.Random(f"dupont-v1/{options.seed}/{group}/scene") if group else rng
    samples = options.samples
    if options.noise:
        noise_rng = random.Random(f"dupont-v1/{options.seed}/{index}/noise")
        samples = noise_rng.randint(max(4, options.samples // 16), max(6, options.samples // 6))
    board_scene.setup_render(scene, options.resolution, samples, exposure, "AgX")
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.cycles.seed = seeds["cycles"] % 2_147_483_647
    if options.noise or not options.denoise:
        scene.cycles.use_denoising = False
    stamp("scene")

    bpy.context.view_layer.update()
    if components:
        groups, surface, part_ids, surface_vertices, surface_triangles = _component_surface(
            components, bpy.context.evaluated_depsgraph_get()
        )
    else:
        # 空板负样本：没有跳线几何，跳过表面构建与掩膜。
        groups, surface, part_ids, surface_vertices, surface_triangles = {}, None, {}, [], []
    top_z = (spec.thickness + spec.base_offset) / 1000.0
    objects, lighting = _lighting(scene, scene_rng, (0.0, 0.0, top_z), options.photo_shadow_ratio,
                                  options.lighting)
    if options.lighting != "studio":
        lighting["lighting_profile"] = options.lighting
    board_bounds = _box_corners([*board_corners, (0.0, 0.0, 0.0)])
    component_vertices = [vertex for vertices in groups.values() for vertex in vertices]
    bounds = board_bounds
    if options.framing == "components" and component_vertices:
        bounds = board_bounds + _box_corners(component_vertices)
    camera, pose = _camera(scene, rng, bounds, top_z, must_fit=board_bounds)
    if options.focus_fstop is not None:
        camera.data.dof.use_dof = True
        target = Vector((0.0, 0.0, top_z + options.focus_height / 1000.0))
        camera.data.dof.focus_distance = max(0.001, -(camera.matrix_world.inverted() @ target).z)
        camera.data.dof.aperture_fstop = options.focus_fstop
    if options.light_warmth:
        for obj in objects:
            if obj.type == "LIGHT":
                obj.data.color = (1.0, 1.0 - 0.12 * abs(options.light_warmth),
                                  1.0 - 0.25 * max(0.0, options.light_warmth)) if options.light_warmth > 0 else (1.0 + 0.25 * options.light_warmth, 1.0 + 0.12 * options.light_warmth, 1.0)
    projection = CameraProjection(scene, camera)
    image_path = out / "images" / f"{name}.png"
    meta = {
        "image_path": str(image_path.relative_to(out)), "camera": projection.metadata(camera),
        "pose": pose, "render": {"engine": "CYCLES", "samples": samples, "noise": options.noise,
                                 "seed": scene.cycles.seed, "view_transform": "AgX",
                                 "look": scene.view_settings.look, "exposure": exposure,
                                 "hairpin_ratio": options.hairpin_ratio,
                                 "min_bend_radius_mm": options.min_bend_radius, **lighting},
        "post": {"focus_fstop": options.focus_fstop, "focus_height_mm": options.focus_height,
                 "light_warmth": options.light_warmth},
    }
    if options.wire_lengths is not None:
        meta["render"]["wire_lengths_mm"] = options.wire_lengths
    data = labels.build_labels(scene, camera, board, spec, world_holes, board_corners, meta)
    stamp("labels")
    data["board"]["model"] = options.board_model
    if options.board_finish != "standard":
        data["board"]["finish"] = options.board_finish
    if options.board_finish == "photo-funnel":
        mouth_mm, throat_mm, depth_mm = spec.funnel_entry_mm()
        data["board"].update(hole_mouth_mm=mouth_mm, hole_throat_mm=throat_mm, hole_countersink_mm=depth_mm)
    data["group"] = group
    holes_by_id = _annotate_holes(data, components, projection, surface, part_ids, board_surface,
                                 kinds, legacy=legacy)
    if components:
        part_names = {"jumper": JUMPER_PART_NAMES}
        if not legacy:
            part_names["resistor"] = options.component_adapter.part_names()
        annotations, instance_pixels, part_pixels = _masks(
            projection, groups, surface, part_ids, board_surface,
            surface_vertices, surface_triangles, kinds, legacy=legacy, part_names_by_kind=part_names,
        )
    else:
        annotations, instance_pixels, part_pixels = {}, b"", {}
        if not legacy:
            instance_pixels = bytes(projection.width * projection.height)
    instance_mask = _write_masks(
        out, name, projection, instance_pixels, part_pixels, annotations, kinds, legacy=legacy,
    )
    stamp("masks")
    jumper_labels = []
    for jumper in jumpers:
        item = _annotate_jumper(jumper, projection, holes_by_id)
        if not legacy or len(jumpers) > 1:
            visibility = _exit_visibility(jumper, projection, surface, part_ids, board_surface)
            for endpoint, visible in zip(item["endpoints"], visibility):
                endpoint["wire_exit"]["visible"] = visible
        item.update(annotations[jumper.instance_id])
        jumper_labels.append(item)
    resistor_labels = []
    if not legacy:
        resistor_labels = options.component_adapter.annotate_scene(
            data, options, index, jumpers=jumper_labels, resistors=resistors,
            projection=projection, holes_by_id=holes_by_id, annotations=annotations,
            instance_mask=instance_mask,
        )
    elif len(jumpers) == 1:
        data.update(schema_version=1, jumper=jumper_labels[0])
    elif not jumpers:
        data.update(schema_version=2, jumpers=[])
    else:
        data.update(schema_version=2, jumpers=jumper_labels, instance_mask=instance_mask)

    scene.render.filepath = str(image_path)
    result = bpy.ops.render.render(write_still=True)
    stamp("render")
    if "FINISHED" not in result or not image_path.is_file():
        raise RuntimeError(f"Blender 没有写出 {image_path}")
    if options.save_blend:
        bpy.ops.file.pack_all()
        bpy.ops.wm.save_as_mainfile(filepath=str(out / "blend" / f"{name}.blend"), copy=True)
    pending = label_path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    pending.replace(label_path)
    stamp("write")
    if profile:
        marks = " ".join(
            f"{label}={b - a:.2f}" for (_, a), (label, b) in zip(stamps, stamps[1:])
        )
        print(f"[phase] {name} {marks}", flush=True)
    parts = [obj for component in components for obj in component.parts.values()]
    for obj in [*objects, camera, *parts]:
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)
    return name, [*jumper_labels, *resistor_labels]


def _cleanup(board_objects):
    """清掉失败样本的灯光、相机和元件，保留静态板体和底层。"""
    for obj in list(bpy.data.objects):
        if obj not in board_objects:
            bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.orphans_purge(do_recursive=True)


def main():
    options = _args()
    started = time.monotonic()
    out = options.out.resolve()
    for folder in ("images", "labels", "masks", "part_masks"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    if options.save_blend:
        (out / "blend").mkdir(parents=True, exist_ok=True)

    scene = board_scene.reset()
    if options.save_blend:
        bpy.context.preferences.filepaths.file_preview_type = "NONE"
    spec = BoardSpec(options.board_config)
    world_holes = spec.world_holes()
    board = build.build_board(
        spec, options.texture.resolve(), model=options.board_model, finish=options.board_finish,
    )
    if options.board_model == "v1":
        _board_base(spec)
    board_objects = set(bpy.data.objects)
    board_corners = [tuple(v / 1000.0 for v in corner) for corner in spec.corners()]
    bpy.context.view_layer.update()
    board_surface = BVHTree.FromObject(board, bpy.context.evaluated_depsgraph_get())
    failures = []
    skipped = 0
    for index in range(options.start_index, options.start_index + options.count * options.stride,
                      options.stride):
        try:
            name, instances = _capture(
                options, scene, spec, board, world_holes, board_corners, board_surface, out, index
            )
        except FileExistsError as error:
            skipped += 1
            print(f"[skip] {index}: {error}", flush=True)
            continue
        except Exception as error:  # 单张失败不终止整批，但最后会以非零码退出
            failures.append((index, f"{type(error).__name__}: {error}"))
            print(f"[failed] {index}: {failures[-1][1]}", flush=True)
            _cleanup(board_objects)
            continue
        holes = " / ".join(
            " — ".join(end["hole_id"] for end in instance["endpoints"]) for instance in instances
        )
        pixels = sum(instance["visible_pixels"] for instance in instances)
        unit = "个实例" if options.component_schema else "根"
        print(f"[{name}] {len(instances)} {unit} {holes}, {pixels} px", flush=True)
    done = options.count - skipped - len(failures)
    print(
        f"[done] 成功 {done} 张，跳过 {skipped} 张，失败 {len(failures)} 张，"
        f"{time.monotonic() - started:.1f}s，{out}",
        flush=True,
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
