"""在面包板孔位中放置双公头杜邦线，不依赖相机或灯光。"""

import math
import re
from dataclasses import dataclass

import bpy
from mathutils import Vector

from breadboard import geometry as mesh
from breadboard.materials import _principled
from jumper import routing
from mesh_instances import collision_surface, discard_instance, loft, srgb_linear

PIN_WIDTH_MM = 0.64
MIN_BEND_RADIUS_MM = 5.0
MAX_JUMPERS = 16
FREE_LENGTHS_MM = (50.0, 75.0, 100.0, 150.0)
COLORS = {
    "black": "202124", "brown": "78462E", "red": "C51D29", "orange": "EA7722",
    "yellow": "EFC533", "green": "278846", "blue": "265FB6", "violet": "814799",
    "gray": "85858D", "white": "E7E4DE",
}

# 统一用毫米做几何求解，只有生成 Blender 网格时才换算为米。
ARC_STEPS = 128
ARC = tuple(
    (math.sin(math.pi * i / ARC_STEPS), math.cos(math.pi * i / ARC_STEPS))
    for i in range(ARC_STEPS + 1)
)


@dataclass(frozen=True)
class Endpoint:
    hole_id: str
    region: str
    mouth_mm: tuple
    housing_base_mm: tuple
    wire_exit_mm: tuple
    pin_tip_mm: tuple
    yaw_deg: float


@dataclass
class Jumper:
    endpoints: tuple
    centerline_mm: list
    length_mm: float
    min_bend_radius_mm: float
    diameter_mm: float
    color: str
    housing_width_mm: float
    parts: dict
    instance_id: int = 1
    loop: float = 0.0
    nominal_length_mm: float | None = None


def _length(points):
    return sum((b - a).length for a, b in zip(points, points[1:]))


def _min_bend_radius(points):
    # 连续三点的外接圆半径。直线段没有有限曲率半径。
    radius = math.inf
    for a, b, c in zip(points, points[1:], points[2:]):
        ab, bc = b - a, c - b
        cross = ab.cross(bc).length
        if cross > 1e-10:
            radius = min(radius, ab.length * bc.length * (c - a).length / (2.0 * cross))
    return radius


def _fit_arc(start, end, length, side, skew, height_bias, min_radius_mm=None):
    """带横向弯曲的半椭圆，接头处保持竖直出线，按弧长反解拱高。"""
    start, end = Vector(start), Vector(end)
    chord = end - start
    across = Vector((-chord.y, chord.x, 0)).normalized()
    base = [start + chord * ((1.0 - c) / 2.0) + across * (s * s * (side + skew * c))
            for s, c in ARC]
    lift = [s * (1.0 + height_bias * c) for s, c in ARC]

    def points(height):
        return [point + Vector((0, 0, height * h)) for point, h in zip(base, lift)]

    low, high = 5.0, 62.0
    if not _length(points(low)) <= length <= _length(points(high)):
        return None
    for _ in range(18):
        middle = (low + high) / 2.0
        if _length(points(middle)) < length:
            low = middle
        else:
            high = middle
    route = points((low + high) / 2.0)
    route[0], route[-1] = start, end
    radius = _min_bend_radius(route)
    # 给离散曲率估算保留余量，尤其是靠近接头的第一段。
    limit = MIN_BEND_RADIUS_MM if min_radius_mm is None else min_radius_mm
    if radius < limit + 0.2:
        return None
    return route, radius


def _endpoint(hole, mouth, rng, height, width, spec, rail_recess):
    gap = rng.uniform(0.04, 0.16)
    insertion = rng.uniform(4.8, 5.6)
    available = mouth[2] - (spec.base_offset + spec.hole_floor)
    if available <= insertion:
        raise ValueError(f"{hole.id} 的盲孔深度不足以插入公针")
    max_yaw = 7.0
    if hole.region == "rail" and rail_recess and spec.rail_recess_depth > gap:
        if width / 2 >= spec.rail_recess_margin:
            raise ValueError(f"{hole.id} 的电源轨槽无法容纳杜邦壳")
        max_yaw = min(max_yaw, 3.0,
                      math.degrees(spec.rail_recess_margin / (width / 2.0) - 1.0))
    x, y, z = mouth
    return Endpoint(hole.id, hole.region, mouth, (x, y, z + gap),
                    (x, y, z + gap + height), (x, y, z - insertion),
                    90.0 * rng.randrange(4) + rng.uniform(-max_yaw, max_yaw))


def _choose_route(spec, world_holes, hole_ids, rng, height, width, rail_recess,
                  hairpin_ratio=0.0, min_bend_radius_mm=None, wire_lengths_mm=None):
    fixed = None
    if hole_ids is not None:
        if len(hole_ids) != 2 or hole_ids[0] == hole_ids[1]:
            raise ValueError("跳线必须连接两个不同的孔")
        by_id = {hole.id: (hole, mouth) for hole, mouth in world_holes}
        try:
            fixed = [by_id[hole_id] for hole_id in hole_ids]
        except KeyError as error:
            raise ValueError(f"未知孔位 {error.args[0]}") from error
    stock = FREE_LENGTHS_MM if wire_lengths_mm is None else wire_lengths_mm
    slack_limit = 3.3 if wire_lengths_mm is None else None
    for _ in range(250):
        pair = fixed if fixed is not None else rng.sample(world_holes, 2)
        span = math.dist(pair[0][1][:2], pair[1][1][:2])
        lengths = routing.eligible_wire_lengths(span, stock, max_slack_ratio=slack_limit)
        if not lengths:
            if fixed is not None:
                break
            continue
        endpoints = tuple(_endpoint(hole, mouth, rng, height, width, spec, rail_recess)
                          for hole, mouth in pair)
        nominal_length = rng.choice(lengths)
        length = nominal_length * rng.uniform(0.985, 1.015)
        loop = 0.0
        if hairpin_ratio > 0 and rng.random() < hairpin_ratio:
            # 发夹族：先背离对端绕环再折返，半径门槛放松到照片量级。
            loop = rng.uniform(0.35, 0.8)
            result = routing.fit_loop(
                endpoints[0].wire_exit_mm, endpoints[1].wire_exit_mm, length,
                rng.uniform(-1.0, 1.0) * min(0.45 * span, 30.0),
                rng.uniform(-1.0, 1.0) * min(0.30 * span, 19.0),
                rng.uniform(-0.26, 0.26),
                loop,
                2.8 if min_bend_radius_mm is None else min_bend_radius_mm,
            )
            if result is not None:
                # routing 是纯 Python 求解器，返回 tuple；下游几何按 Vector 运算。
                result = ([Vector(point) for point in result[0]], result[1])
        else:
            result = _fit_arc(
                endpoints[0].wire_exit_mm, endpoints[1].wire_exit_mm, length,
                rng.uniform(-1.0, 1.0) * min(0.27 * span, 24.0),
                rng.uniform(-1.0, 1.0) * min(0.30 * span, 19.0),
                rng.uniform(-0.26, 0.26),
                min_radius_mm=min_bend_radius_mm,
            )
        if result is not None:
            return endpoints, *result, loop, nominal_length
    description = "、".join(hole_ids) if fixed is not None else spec.name
    raise ValueError(f"{description} 无法用当前线长和弯曲半径约束生成跳线")


def _jacket(route, diameter, material):
    chord = route[-1] - route[0]
    across = Vector((-chord.y, chord.x, 0)).normalized()
    stub = Vector((0, 0, 1.65))
    points = [route[0] - stub, *route, route[-1] - stub]
    tangents = [
        Vector((0, 0, 1)), Vector((0, 0, 1)),
        *(points[i + 1] - points[i - 1] for i in range(2, len(points) - 2)),
        Vector((0, 0, -1)), Vector((0, 0, -1)),
    ]
    angles = [math.tau * j / 20 for j in range(20)]
    rings = []
    for point, tangent in zip(points, tangents):
        u = tangent.cross(across).normalized()
        v = tangent.normalized().cross(u)
        rings.append([point + (diameter / 2.0) * (u * math.cos(a) + v * math.sin(a))
                      for a in angles])
    return loft("jumper-jacket", rings, material, smooth=True)


def _box_mm(name, *bounds):
    return mesh.box(name, *(value / 1000.0 for value in bounds))


def _connector(index, endpoint, height, width, housing_material, metal):
    half = width / 2.0
    name = f"jumper-end-{index}"
    housing = _box_mm(name + "-housing", -half, half, -half, half, 0.0, height)
    housing.data.materials.append(housing_material)
    # 两端相通的接触件腔，上方容纳绝缘线，下方只留公针出口。
    for dimensions in (
        (-0.86, 0.86, -0.86, 0.86, 0.55, height + 0.2),
        (-0.43, 0.43, -0.43, 0.43, -0.2, 0.75),
        (0.68, half + 0.2, -0.54, 0.54, 3.8, 5.65),
    ):
        cutter = _box_mm(name + "-cut", *dimensions)
        cutter_mesh = cutter.data
        mesh.apply_boolean(housing, cutter, material_mode="INDEX")
        # apply_boolean 已移除刀具对象。
        bpy.data.meshes.remove(cutter_mesh)
    bevel = housing.modifiers.new("molded edges", "BEVEL")
    bevel.width, bevel.segments = 0.000085, 3
    housing.modifiers.new("face normals", "WEIGHTED_NORMAL")

    tip = endpoint.pin_tip_mm[2] - endpoint.housing_base_mm[2]
    levels = [(tip, 0.21), (tip + 0.58, PIN_WIDTH_MM / 2), (0.61, PIN_WIDTH_MM / 2),
              (0.92, 0.69), (3.8, 0.69), (4.2, 0.80), (5.25, 0.80), (5.52, 0.66),
              (height - 1.64, 0.62)]
    rings = [[(-r, -r, z), (r, -r, z), (r, r, z), (-r, r, z)] for z, r in levels]
    contact = loft(name + "-contact", rings, metal)
    for obj in (housing, contact):
        obj.location = tuple(v / 1000.0 for v in endpoint.housing_base_mm)
        obj.rotation_euler.z = math.radians(endpoint.yaw_deg)
    return housing, contact


def build_jumper(spec, rng, hole_ids=None, *, rail_recess=True):
    """在当前 Blender 场景生成一根线。返回部件对象、孔位和毫米坐标。

    hole_ids 可传两个现有 profile 孔号。省略时从满足插接及弯曲约束的孔对抽样。
    """
    world_holes = spec.world_holes(rail_recess=rail_recess)
    return _build_jumper(spec, rng, world_holes, hole_ids, rail_recess, 1)


def _build_jumper(spec, rng, world_holes, hole_ids, rail_recess, instance_id, *, color=None,
                  height_range=None, hairpin_ratio=0.0, min_bend_radius_mm=None,
                  wire_lengths_mm=None):
    if min(spec.hole_bore, spec.hole_mouth) < 0.76:
        raise ValueError("板型孔径不足以留出旋转后的公针间隙")
    height, width = rng.uniform(*(height_range or (11.8, 12.8))), rng.uniform(2.43, 2.54)
    diameter = rng.uniform(1.08, 1.37)
    endpoints, route, bend_radius, loop, nominal_length = _choose_route(
        spec, world_holes, hole_ids, rng, height, width, rail_recess,
        hairpin_ratio=hairpin_ratio, min_bend_radius_mm=min_bend_radius_mm,
        wire_lengths_mm=wire_lengths_mm,
    )
    color = color or rng.choice(tuple(COLORS))
    jacket_material, jacket_nodes, _ = _principled(
        "jumper-PVC-" + color, srgb_linear(COLORS[color]), rng.uniform(0.39, 0.53)
    )
    jacket_nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.32
    black, housing_nodes, _ = _principled("jumper-molded-plastic", (0.005, 0.0054, 0.006), 0.52)
    housing_nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0.24
    metal, _, _ = _principled("jumper-plated-contact", (0.57, 0.61, 0.65), 0.26, 0.88)
    jacket = _jacket(route, diameter, jacket_material)
    housing_1, contact_1 = _connector(1, endpoints[0], height, width, black, metal)
    housing_2, contact_2 = _connector(2, endpoints[1], height, width, black, metal)
    parts = {1: jacket, 2: housing_1, 3: housing_2, 4: contact_1, 5: contact_2}
    for part_id, obj in parts.items():
        obj["jumper_instance_id"], obj["jumper_part_id"] = instance_id, part_id
    centerline = [endpoints[0].wire_exit_mm, *(tuple(p) for p in route[1:-1]), endpoints[1].wire_exit_mm]
    return Jumper(
        endpoints, centerline, _length(route), bend_radius, diameter, color, width, parts, instance_id,
        loop=loop, nominal_length_mm=nominal_length if wire_lengths_mm is not None else None,
    )


def _crossing_plan(world_holes, count, rng, ratio):
    """构造在板面投影上真实相交的孔对，返回 (孔对列表, 需要抬高的实例序号)。

    两个对角孔对（左上-右下、右上-左下）必然在板面中心交叉。
    """
    positions = {}
    for hole, _ in world_holes:
        parsed = re.match(r"^([A-Z]+)(\d+)$", hole.id)
        if parsed:
            positions[(parsed.group(1), int(parsed.group(2)))] = hole.id
    if len(positions) < 4:
        return [], set()
    letters = sorted({letter for letter, _ in positions})
    numbers = sorted({number for _, number in positions})
    pairs, lifted, taken = [], set(), set()
    for _ in range(count // 2):
        if rng.random() >= ratio:
            continue
        for _ in range(12):
            first, second = rng.sample(letters, 2)
            left, right = rng.sample(numbers, 2)
            if abs(left - right) < 12 or abs(letters.index(first) - letters.index(second)) < 2:
                continue
            corners = [
                positions.get((first, left)), positions.get((first, right)),
                positions.get((second, left)), positions.get((second, right)),
            ]
            if any(corner is None for corner in corners) or taken.intersection(corners):
                continue
            taken.update(corners)
            pairs.append((corners[0], corners[3]))
            pairs.append((corners[1], corners[2]))
            lifted.add(len(pairs) - 1)
            break
    return pairs, lifted


def build_jumpers(spec, rng, count, hole_pairs=None, *, rail_recess=True, board_surface=None,
                  same_color_ratio=0.0, crossing_ratio=0.0, occupied_holes=(), obstacles=(),
                  hairpin_ratio=0.0, min_bend_radius_mm=None, wire_lengths_mm=None):
    """为同一板放置多根线，每个孔只接一个公针。

    hole_pairs 按实例顺序指定孔对。board_surface 可传板体世界坐标 BVH，用于
    额外检查插好的针、壳体及护套与实际板体网格的相交。混合场景还可传入
    其他元件已占用的孔位和世界坐标 BVH。
    """
    world_holes = spec.world_holes(rail_recess=rail_recess)
    if count == 0:
        return []  # 空板负样本
    occupied_holes = set(occupied_holes)
    available_holes = [(hole, mouth) for hole, mouth in world_holes if hole.id not in occupied_holes]
    if not 1 <= count <= MAX_JUMPERS or 2 * count > len(available_holes):
        raise ValueError(f"跳线数量须在 1 至 {min(MAX_JUMPERS, len(available_holes) // 2)} 之间")
    if hole_pairs is None:
        planned, lifted = _crossing_plan(available_holes, count, rng, crossing_ratio) if crossing_ratio > 0 else ([], set())
        hole_pairs = planned + [None] * (count - len(planned))
    else:
        lifted = set()
        if len(hole_pairs) != count or any(len(pair) != 2 for pair in hole_pairs):
            raise ValueError("每根跳线须指定一对孔")
        requested = [hole_id for pair in hole_pairs for hole_id in pair]
        if len(set(requested)) != len(requested):
            raise ValueError("一个面包板孔只能插一根公针，指定孔对里有重复孔")
        if occupied_holes.intersection(requested):
            raise ValueError("跳线指定的孔位已被其他元件占用")
        unknown = set(requested) - {hole.id for hole, _ in world_holes}
        if unknown:
            raise ValueError(f"未知孔位 {', '.join(sorted(unknown))}")

    # 局部换走线失败时重排整组，避免先放置的线长期挡住后面的孔对。
    obstacles = tuple(obstacles)
    for _ in range(4):
        jumpers, surfaces, palette = [], list(obstacles), []
        available = available_holes
        try:
            for instance_id, holes in enumerate(hole_pairs, start=1):
                tone = rng.choice(palette) if palette and rng.random() < same_color_ratio else None
                span = (13.0, 13.8) if instance_id - 1 in lifted else None
                for _ in range(24):
                    candidate = _build_jumper(
                        spec, rng, available, holes, rail_recess, instance_id,
                        color=tone, height_range=span,
                        hairpin_ratio=hairpin_ratio, min_bend_radius_mm=min_bend_radius_mm,
                        wire_lengths_mm=wire_lengths_mm,
                    )
                    surface = collision_surface(candidate)
                    if ((board_surface is not None and surface.overlap(board_surface)) or
                            any(surface.overlap(existing) for existing in surfaces)):
                        discard_instance(candidate)
                        continue
                    jumpers.append(candidate)
                    surfaces.append(surface)
                    palette.append(candidate.color)
                    occupied = {end.hole_id for end in candidate.endpoints}
                    available = [(hole, mouth) for hole, mouth in available if hole.id not in occupied]
                    break
                else:
                    break
            if len(jumpers) == count:
                return jumpers
        finally:
            if len(jumpers) != count:
                for jumper in jumpers:
                    discard_instance(jumper)
    raise ValueError(f"无法为第 {len(jumpers) + 1} 根线找到无相交的走线（目标 {count} 根）")
