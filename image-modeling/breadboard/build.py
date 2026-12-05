"""把板型参数变成 Blender 网格：板壳 + 830 盲孔 + 中央槽 + 轨槽 + 印刷顶面。"""

import bpy

from . import geometry, geometry_v0, materials

# 孔口以下保留白塑料的孔壁高度；再往下才是深色内腔。
HOLE_RIM_MM = 0.2
BOARD_FINISHES = ("standard", "photo", "photo-detail", "photo-funnel")


def _slot_boxes(spec, rail_recess=True, base=0.0):
    """返回 [(kind, box), ...]，坐标为米，box = (x0, x1, y0, y1, z0, z1)。"""
    boxes = []

    def rect_box(y0_mm, y1_mm, z0, z1):
        wx0 = -(spec.length / 2.0) / 1000.0
        wx1 = (spec.length / 2.0) / 1000.0
        wy0 = (spec.center_y - y1_mm) / 1000.0
        wy1 = (spec.center_y - y0_mm) / 1000.0
        return (wx0, wx1, wy0, wy1, (base + z0) / 1000.0, (base + z1) / 1000.0)

    rows = spec.terminal_rows()
    top = spec.thickness
    # 中央槽：E 行与 F 行之间的整条沟。
    center_y = (rows["E"] + rows["F"]) / 2.0
    boxes.append(
        (
            "trench",
            rect_box(
                center_y - spec.trench_width / 2.0,
                center_y + spec.trench_width / 2.0,
                top - spec.trench_depth,
                top + 0.5,
            ),
        )
    )

    if rail_recess and spec.rail_recess_depth > 0:
        rails = spec.rail_rows()
        for outer, inner in (("TP", "TI"), ("BP", "BI")):
            y0 = min(rails[outer], rails[inner]) - spec.rail_recess_margin
            y1 = max(rails[outer], rails[inner]) + spec.rail_recess_margin
            boxes.append(
                (
                    "rail",
                    rect_box(y0, y1, top - spec.rail_recess_depth, top + 0.5),
                )
            )
    return boxes


def build_board(spec, top_texture, name="board", rail_recess=True, model="v1", *, finish="standard"):
    """建一块板。top_texture 是印刷顶面贴图路径；model 选 v0/v1/v2。

    v0 保持旧版：沉孔 + 统一孔口高度 + 板底贴桌。
    v1 用直孔、逐孔孔口高度（轨孔在槽底）、孔口白塑料和板底抬升。
    v2 用分体注塑板壳、过渡圆边和有深浅层次的孔壁。
    """
    if model not in ("v0", "v1", "v2"):
        raise ValueError(f"未知板型 {model!r}，只支持 v0 / v1 / v2")
    if finish not in BOARD_FINISHES or (finish != "standard" and model != "v2"):
        raise ValueError(f"板面饰面 {finish!r} 不适用于 {model}")
    if model == "v2":
        return _build_molded(spec, top_texture, name, rail_recess, finish)
    legacy = model == "v0"
    geo = geometry_v0 if legacy else geometry
    base = 0.0 if legacy else spec.base_offset
    top = base + spec.thickness

    outline = geometry.rounded_rect(
        spec.length / 1000.0, spec.width / 1000.0, spec.corner_radius / 1000.0
    )
    if not legacy and spec.edge_chamfer:
        body, top_index = geo.chamfered_prism(
            name, outline, base / 1000.0, top / 1000.0, spec.edge_chamfer / 1000.0
        )
    else:
        body, top_index = geo.prism(name, outline, base / 1000.0, top / 1000.0)

    plastic = materials.plastic()
    body.data.materials.append(plastic)
    body.data.materials.append(materials.printed_top(top_texture))
    body.data.polygons[top_index].material_index = 1
    boxes = [box for _, box in _slot_boxes(spec, rail_recess=rail_recess, base=base)]
    if boxes:
        cutter = geometry.slot_cutter(f"{name}-slots", boxes)
        # 槽面仍是白色塑料，靠遮挡自然变暗；不要给它内腔材质。
        cutter.data.materials.append(materials.plastic("ABS-slot"))
        slot_material = len(body.data.materials)  # TRANSFER 会把刀具材质追加到末尾
        geometry.apply_boolean(body, cutter)
        if spec.rail_recess_depth > 0:
            _print_recess_floor(body, spec, slot_material, base)

    centers = [
        ((hole.x_mm - spec.center_x) / 1000.0, (spec.center_y - hole.y_mm) / 1000.0)
        for hole in spec.holes
    ]
    if legacy:
        holes = geometry_v0.hole_cutter(
            f"{name}-holes",
            centers,
            spec.hole_mouth / 1000.0,
            spec.hole_bore / 1000.0,
            top / 1000.0,
            spec.hole_countersink / 1000.0,
            spec.hole_floor / 1000.0,
        )
        holes.data.materials.append(materials.cavity())
    else:
        mouths = [
            (
                (hole.x_mm - spec.center_x) / 1000.0,
                (spec.center_y - hole.y_mm) / 1000.0,
                spec.hole_top_z(hole, rail_recess=rail_recess) / 1000.0,
            )
            for hole in spec.holes
        ]
        holes = geometry.hole_cutter(
            f"{name}-holes",
            mouths,
            spec.hole_mouth / 1000.0,
            spec.hole_bore / 1000.0,
            (base + spec.hole_floor) / 1000.0,
            countersink=spec.hole_countersink / 1000.0,
        )
        holes.data.materials.append(materials.cavity())
        geometry.apply_boolean(body, holes)
        # 孔口白塑料单独补：布尔会把共面孔壁合并，靠材质传递会丢掉分界。
        sleeves = geometry.rim_sleeves(
            f"{name}-rims", mouths, spec.hole_bore / 1000.0, HOLE_RIM_MM / 1000.0
        )
        sleeves.data.materials.append(plastic)
        _join(body, sleeves)
    if legacy:
        geometry.apply_boolean(body, holes)
    _uv_top(body, spec)
    return body


def _build_molded(spec, top_texture, name, rail_recess, finish):
    """单个板对象保留三段实际壳体、底板及接缝，供渲染和遮挡射线共用。"""
    length, width, radius = (v / 1000.0 for v in (spec.length, spec.width, spec.corner_radius))
    base = spec.base_offset / 1000.0
    top = (spec.base_offset + spec.thickness) / 1000.0
    funnel = finish == "photo-funnel"
    mouth_mm, throat_mm, entry_mm = (
        spec.funnel_entry_mm() if funnel else (spec.hole_mouth, spec.hole_bore, spec.hole_countersink)
    )
    floor_z = (spec.base_offset + spec.hole_floor) / 1000.0
    rows = spec.terminal_rows()
    first, last = spec.profile.terminal_rows[0], spec.profile.terminal_rows[-1]
    # 端子条宽约 35.5 mm，三条壳体之间留出装配缝。
    upper = (spec.center_y - rows[first] + 1.45 * spec.pitch) / 1000.0
    lower = (spec.center_y - rows[last] - 1.45 * spec.pitch) / 1000.0
    gap = 0.00013  # 每侧留半条缝。
    strips = {
        "terminal": (lower + gap, upper - gap),
        "upper": (upper + gap, width / 2),
        "lower": (-width / 2, lower - gap),
    }
    # 轨槽只挖在轨孔周围，外缘保持板面高度；margin 是槽壁到轨孔中心的外扩量。
    bands = {}
    if rail_recess and spec.rail_recess_depth > 0:
        rails = spec.rail_rows()
        margin = spec.rail_recess_margin / 1000.0
        for part, rail_ids in (("upper", ("TP", "TI")), ("lower", ("BP", "BI"))):
            ys = [(spec.center_y - rails[rail_id]) / 1000.0 for rail_id in rail_ids]
            bands[part] = (min(ys) - margin, max(ys) + margin)
    plastic = materials.molded_abs(finish=finish)
    printed = materials.molded_abs(top_texture, finish=finish)
    if finish != "standard":
        floor_color, wall_color = (0.078, 0.082, 0.080), (0.28, 0.29, 0.27)
    else:
        floor_color, wall_color = (0.061, 0.064, 0.063), (0.24, 0.254, 0.250)
    deep, _, _ = materials._principled("socket-floor", floor_color, 0.76)
    socket, _, _ = materials._principled("socket-interior", wall_color, 0.63)
    slots = (plastic, printed, deep, socket)
    if funnel:
        bevel, _, _ = materials._principled("socket funnel molded ABS", (0.51, 0.53, 0.51), 0.57)
        slots += (bevel,)
    join_radius = min(radius, 0.00046)
    corners = {
        "terminal": (join_radius,) * 4,
        "upper": (radius, radius, join_radius, join_radius),
        "lower": (join_radius, join_radius, radius, radius),
    }
    # 显式 0 关闭圆边；未配置时用注塑件默认值。
    edge = (0.32 if spec.edge_chamfer is None else spec.edge_chamfer) / 1000.0
    mouths = {part: [] for part in strips}
    for hole, (x, y, z) in spec.world_holes(rail_recess=rail_recess):
        part = "terminal" if hole.region == "terminal" else ("upper" if y > 0 else "lower")
        mouths[part].append((x / 1000.0, y / 1000.0, z / 1000.0))

    pieces = []
    for part, (y0, y1) in strips.items():
        obj, top_face = geometry.rounded_prism(
            name + "-" + part, length, y1 - y0, corners[part], (y0 + y1) / 2,
            base, top, edge,
        )
        for material in slots:
            obj.data.materials.append(material)
        obj.data.polygons[top_face].material_index = 1
        if part in bands:
            _cut_rail_recess(
                obj, name + "-recess-" + part, length, bands[part],
                top - spec.rail_recess_depth / 1000.0, top, slots,
            )
        if part == "terminal":
            trench_y = (spec.center_y - (rows["E"] + rows["F"]) / 2) / 1000.0
            cutter = geometry.rounded_trench_cutter(
                name + "-trench", length / 2 + 0.001, trench_y, spec.trench_width / 1000.0,
                top - spec.trench_depth / 1000.0, top, 0.00058,
            )
            cutter.data.materials.append(plastic)
            geometry.apply_boolean(obj, cutter, material_mode="INDEX")
        if part == "lower":
            _add_molded_tabs(obj, plastic, length, width, base, top)
        if mouths[part]:
            args = (name + "-sockets", mouths[part], mouth_mm / 1000.0,
                    spec.hole_bore / 1000.0, floor_z, entry_mm / 1000.0)
            cutter = (geometry.funnel_hole_cutter(*args, throat=throat_mm / 1000.0)
                      if funnel else geometry.hole_cutter(*args))
            for material in slots:
                cutter.data.materials.append(material)
            for face in cutter.data.polygons:
                if face.normal.z < -0.99:
                    face.material_index = 2
                elif abs(face.normal.z) < 1e-5:
                    face.material_index = 3
                elif funnel and face.normal.z < 0:
                    face.material_index = 4
            geometry.apply_boolean(obj, cutter, material_mode="INDEX")
        pieces.append(obj)

    body, *rails = pieces
    body.name = name
    for rail in rails:
        _join(body, rail)
    _add_molded_backing(body, length, width, radius, base)
    if finish in ("photo-detail", "photo-funnel"):
        contact_recess_mm = entry_mm + 0.12 if funnel else entry_mm
        contacts = geometry.socket_contacts(
            name + "-spring-contacts",
            ((x, y, z, part != "terminal") for part, holes in mouths.items() for x, y, z in holes),
            spec.hole_bore / 1000.0, contact_recess_mm / 1000.0, floor_z,
        )
        contacts.data.materials.append(materials.socket_contact_metal())
        _join(body, contacts)
    _uv_top(body, spec)
    return body


def _cut_rail_recess(obj, name, length, band, floor, top, slots):
    """在轨条上按 margin 挖出浅槽，槽底保留印刷面，槽壁是塑料。"""
    cutter = geometry.box(
        name, -length / 2, length / 2, band[0], band[1], floor, top + 0.0005
    )
    for material in slots:
        cutter.data.materials.append(material)
    for face in cutter.data.polygons:
        if face.normal.z < -0.99:
            face.material_index = 1  # INDEX 传递后槽底仍是印刷材质
    geometry.apply_boolean(obj, cutter, material_mode="INDEX")


def _add_molded_tabs(rail, plastic, length, width, base, top):
    """在一侧装配三个低位卡扣，供相邻板条拼接。"""
    for x in (-0.36 * length, 0.0, 0.36 * length):
        tab, _ = geometry.rounded_prism(
            rail.name + "-snap", 0.0032, 0.0010, (0.00029,) * 4, -width / 2 - 0.00012,
            base + 0.13 * (top - base), base + 0.44 * (top - base), 0.00016,
        )
        tab.location.x = x
        tab.data.materials.append(plastic)
        geometry.apply_boolean(rail, tab, material_mode="INDEX", operation="UNION")


def _add_molded_backing(body, length, width, radius, base):
    if base <= 0:
        return
    metal, _, _ = materials._principled("aluminum backing", (0.34, 0.36, 0.37), 0.44, 0.76)
    adhesive, _, _ = materials._principled("foam tape", (0.075, 0.074, 0.071), 0.83)
    foam_top = base * 2 / 3
    for label, z0, z1, material in (
        ("foam", -0.00019, foam_top, adhesive),
        ("plate", foam_top, base, metal),
    ):
        outline = geometry.rounded_rect(length - 0.0011, width - 0.0026, radius)
        obj, _ = geometry.chamfered_prism(body.name + "-" + label, outline, z0, z1, 0.00004)
        obj.data.materials.append(material)
        _join(body, obj)


def _join(target, part):
    for obj in bpy.context.selected_objects:
        obj.select_set(False)
    target.select_set(True)
    part.select_set(True)
    bpy.context.view_layer.objects.active = target
    bpy.ops.object.join()
    target.select_set(False)


def _print_recess_floor(body, spec, slot_material, base=0.0):
    """轨槽底面在实物上是印刷面：把槽底的水平面改回印刷材质，红蓝线才能显示。"""
    mesh = body.data
    target_z = (base + spec.thickness - spec.rail_recess_depth) / 1000.0
    changed = 0
    for polygon in mesh.polygons:
        if polygon.material_index != slot_material or polygon.normal.z < 0.9:
            continue
        mean_z = sum(mesh.vertices[i].co.z for i in polygon.vertices) / len(polygon.vertices)
        if abs(mean_z - target_z) > 5e-5:
            continue
        polygon.material_index = 1
        changed += 1
    return changed


def _uv_top(body, spec):
    """给印刷顶面的所有面片写 UV：板长/宽归一化到 0..1。

    布尔运算后顶面会被切成大量面片（含带孔的大 n-gon），用 Generated 坐标
    依赖包围盒、不好控制，直接按顶点坐标写 UV 最稳。
    """
    mesh = body.data
    uv_layer = mesh.uv_layers.new(name="UVMap")
    half_x = spec.length / 2000.0
    half_y = spec.width / 2000.0
    for polygon in mesh.polygons:
        if polygon.material_index != 1:
            continue
        for loop_index in polygon.loop_indices:
            co = mesh.vertices[mesh.loops[loop_index].vertex_index].co
            uv_layer.data[loop_index].uv = (
                (co.x + half_x) / (2.0 * half_x),
                (co.y + half_y) / (2.0 * half_y),
            )
