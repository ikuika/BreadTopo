"""几何构建：板壳、孔、槽。全部用 bmesh 之外的原生 mesh 接口，便于控制材质槽。"""

import math

import bpy


def _mesh_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.validate()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


def rounded_rect(length, width, radius, segments=8):
    """逆时针轮廓，圆角可从右上角起按顺序逐个指定。"""
    hx, hy = length / 2.0, width / 2.0
    radii = (radius,) * 4 if isinstance(radius, (int, float)) else radius
    corners = ((1, 1, 0.0), (-1, 1, 90.0), (-1, -1, 180.0), (1, -1, 270.0))
    points = []
    for (sx, sy, start), r in zip(corners, radii):
        r = min(r, hx, hy)
        cx, cy = sx * (hx - r), sy * (hy - r)
        if r == 0:
            points.append((cx, cy))
            continue
        for k in range(segments + 1):
            angle = math.radians(start + 90.0 * k / segments)
            points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))
    return points


def prism(name, outline, z0, z1):
    """由二维轮廓挤出成闭合棱柱，返回 (object, 顶面多边形下标)。"""
    n = len(outline)
    verts = [(x, y, z0) for x, y in outline] + [(x, y, z1) for x, y in outline]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces.append((i, j, j + n, i + n))
    faces.append(tuple(range(n - 1, -1, -1)))
    faces.append(tuple(range(n, 2 * n)))
    obj = _mesh_object(name, verts, faces)
    return obj, len(faces) - 1


def chamfered_prism(name, outline, z0, z1, chamfer):
    """顶底边缘带小倒角的棱柱，只作视觉改进，返回 (object, 顶面多边形下标)。

    倒角宽度按工程图比例取 0.2–0.3 mm；板面因此内缩同样的量，对 830 孔位
    （离板边 > 3 mm）没有影响。顶面仍是单一 n-gon，印刷 UV 照旧按坐标写。
    """
    n = len(outline)
    hx = max(abs(x) for x, _ in outline)
    hy = max(abs(y) for _, y in outline)
    c = max(1e-6, min(chamfer, (z1 - z0) / 4.0))
    inner = [(x * (1.0 - c / hx), y * (1.0 - c / hy)) for x, y in outline]
    rings = [(z0, inner), (z0 + c, outline), (z1 - c, outline), (z1, inner)]
    verts, faces = [], []
    for z, points in rings:
        verts.extend((x, y, z) for x, y in points)
    for ring in range(len(rings) - 1):
        start = ring * n
        following = start + n
        for i in range(n):
            j = (i + 1) % n
            faces.append((start + i, start + j, following + j, following + i))
    faces.append(tuple(range(n - 1, -1, -1)))
    faces.append(tuple(3 * n + i for i in range(n)))
    obj = _mesh_object(name, verts, faces)
    return obj, len(faces) - 1


def rounded_prism(name, length, width, radii, center_y, z0, z1, edge):
    """带注塑圆边的壳体，长度单位为米，原点仍在板中心。"""
    edge = min(edge, min(radii) * 0.8, (z1 - z0) / 4.0)
    if edge <= 0:
        outline = rounded_rect(length, width, radii)
        return prism(name, [(x, y + center_y) for x, y in outline], z0, z1)
    profiles = []
    for z, direction in ((z0, 1), (z1, -1)):
        angles = range(3, -1, -1) if direction == 1 else range(4)
        for step in angles:
            angle = math.pi * step / 6
            profiles.append((z + direction * edge * (1.0 - math.sin(angle)),
                             edge * (1.0 - math.cos(angle))))

    verts = []
    for z, inset in profiles:
        outline = rounded_rect(length - 2 * inset, width - 2 * inset, tuple(r - inset for r in radii))
        verts.extend((x, y + center_y, z) for x, y in outline)
    n = len(outline)
    faces = [tuple(range(n - 1, -1, -1))]
    for i in range(len(profiles) - 1):
        ring = i * n
        for j in range(n):
            a, b = ring + j, ring + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    faces.append(tuple(range(len(verts) - n, len(verts))))
    return _mesh_object(name, verts, faces), len(faces) - 1


def rounded_trench_cutter(name, half_length, center_y, width, z_floor, z_top, lip):
    """沿 X 贯通的中央槽刀具，槽口上部以数段圆弧过渡。"""
    wall = width / 2.0
    side = [(wall, z_floor), (wall, z_top - lip)]
    for step in range(1, 5):
        angle = math.pi * step / 8.0
        side.append((wall + lip * (1.0 - math.cos(angle)), z_top - lip + lip * math.sin(angle)))
    side.append((wall + lip, z_top + 0.001))
    outline = [(y + center_y, z) for y, z in side]
    outline.extend((-y + center_y, z) for y, z in reversed(side))
    cutter, _ = prism(name, outline, -half_length, half_length)
    for vertex in cutter.data.vertices:
        y, z, x = vertex.co
        vertex.co = (x, y, z)
    cutter.data.update()
    return cutter


def box(name, x0, x1, y0, y1, z0, z1):
    verts = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7),
    ]
    return _mesh_object(name, verts, faces)


def hole_cutter(name, holes, mouth, bore, floor_z, countersink=0.0):
    """直孔刀具：逐孔给定孔口高度。

    holes: [(x, y, top_z), ...]，单位米。每个孔的孔口表面高度可以不同（轨孔
    在槽底）。countersink=0 时就是直壁孔。
    """
    verts, faces = [], []
    for x, y, top_z in holes:
        _square_hole(verts, faces, x, y, mouth, bore, top_z, countersink, floor_z)
    return _mesh_object(name, verts, faces)


def _square_hole(verts, faces, cx, cy, mouth, bore, top_z, countersink, floor_z):
    # 环按 z 升序排列，侧面绕序才朝外。直孔时沉孔段为空。
    rings = [(floor_z, bore)]
    if countersink > 1e-6:
        rings.append((top_z - countersink, bore))
    rings.append((top_z, mouth))
    rings.append((top_z + 1.0, mouth))

    base = len(verts)
    for z, width in rings:
        half = width / 2.0
        verts.extend([
            (cx - half, cy - half, z), (cx + half, cy - half, z),
            (cx + half, cy + half, z), (cx - half, cy + half, z),
        ])
    for ring in range(len(rings) - 1):
        start = base + ring * 4
        following = start + 4
        for k in range(4):
            j = (k + 1) % 4
            faces.append((start + k, start + j, following + j, following + k))
    faces.append((base + 3, base + 2, base + 1, base + 0))
    last = base + (len(rings) - 1) * 4
    faces.append((last + 0, last + 1, last + 2, last + 3))


def rim_sleeves(name, holes, bore, rim_mm, inset=0.00002):
    """孔口白塑料内衬：每孔四片朝内的开口方管，高 rim_mm。

    方管比孔宽小 inset（默认 0.02 mm），避免与孔壁共面产生 z-fighting；
    差值远小于一个像素，不影响观感。
    """
    width = bore - inset
    half = width / 2.0
    verts, faces = [], []
    for x, y, top_z in holes:
        z0, z1 = top_z - rim_mm, top_z
        base = len(verts)
        verts.extend([
            (x - half, y - half, z0), (x + half, y - half, z0),
            (x + half, y + half, z0), (x - half, y + half, z0),
            (x - half, y - half, z1), (x + half, y - half, z1),
            (x + half, y + half, z1), (x - half, y + half, z1),
        ])
        faces.extend([
            (base + 0, base + 4, base + 5, base + 1),
            (base + 1, base + 5, base + 6, base + 2),
            (base + 2, base + 6, base + 7, base + 3),
            (base + 3, base + 7, base + 4, base + 0),
        ])
    return _mesh_object(name, verts, faces)


def slot_cutter(name, boxes):
    """把若干长方体槽合并成一个刀具。boxes: [(x0,x1,y0,y1,z0,z1), ...]"""
    verts, faces = [], []
    for x0, x1, y0, y1, z0, z1 in boxes:
        base = len(verts)
        verts.extend([
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ])
        faces.extend([
            (base + 0, base + 3, base + 2, base + 1),
            (base + 4, base + 5, base + 6, base + 7),
            (base + 0, base + 1, base + 5, base + 4),
            (base + 1, base + 2, base + 6, base + 5),
            (base + 2, base + 3, base + 7, base + 6),
            (base + 3, base + 0, base + 4, base + 7),
        ])
    return _mesh_object(name, verts, faces)


def apply_boolean(target, cutter, material_mode="TRANSFER", operation="DIFFERENCE"):
    modifier = target.modifiers.new(name="cut", type="BOOLEAN")
    modifier.operation = operation
    modifier.solver = "EXACT"
    modifier.material_mode = material_mode
    modifier.object = cutter
    bpy.context.view_layer.objects.active = target
    target.select_set(True)
    bpy.ops.object.modifier_apply(modifier=modifier.name)
    target.select_set(False)
    bpy.data.objects.remove(cutter, do_unlink=True)
    if len(target.data.polygons) == 0:
        raise RuntimeError(f"布尔运算把 {target.name} 算空了，检查刀具是否自相交")
