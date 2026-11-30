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
    """返回逆时针的圆角矩形轮廓点（XY 平面）。"""
    hx, hy = length / 2.0, width / 2.0
    r = min(radius, hx, hy)
    corners = [
        (hx - r, hy - r, 0.0),
        (-hx + r, hy - r, 90.0),
        (-hx + r, -hy + r, 180.0),
        (hx - r, -hy + r, 270.0),
    ]
    points = []
    for cx, cy, start in corners:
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


def hole_cutter(name, centers_mm, mouth, bore, top_z, countersink, floor_z):
    """方孔刀具：一个闭合实体/孔（方沉孔 + 深孔），830 个互不相交，一次布尔完成。

    与现成资产的建模方式一致：孔口是 0.5 mm 深的方沉孔，下面是接近板底的
    深孔。低分辨率下这种结构比圆柱盲孔更暗，也更接近实物的方孔。
    注意刀具内部不能有重叠实体，否则 EXACT 布尔会把整个网格算空。
    """
    verts, faces = [], []
    for x, y in centers_mm:
        _square_hole(verts, faces, x, y, mouth, bore, top_z, countersink, floor_z)
    return _mesh_object(name, verts, faces)


def _square_hole(verts, faces, cx, cy, mouth, bore, top_z, countersink, floor_z):
    # 环按 z 升序排列，侧面绕序才朝外；从下往上：孔底 → 沉孔底 → 板面 → 板面以上。
    rings = [
        (floor_z, bore),
        (top_z - countersink, bore),
        (top_z, mouth),
        (top_z + 1.0, mouth),
    ]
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


def apply_boolean(target, cutter, material_mode="TRANSFER"):
    modifier = target.modifiers.new(name="cut", type="BOOLEAN")
    modifier.operation = "DIFFERENCE"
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
