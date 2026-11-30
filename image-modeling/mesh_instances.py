"""Blender 元件网格、颜色和碰撞检测的共享库。"""

import bpy
from mathutils.bvhtree import BVHTree

from breadboard import geometry as mesh


def loft(name, rings, material, smooth=False):
    """将按统一方向排列的截面连接成封闭网格，输入为毫米。"""
    n = len(rings[0])
    faces = [tuple(reversed(range(n)))]
    for ring in range(len(rings) - 1):
        for j in range(n):
            a, b = ring * n + j, ring * n + (j + 1) % n
            faces.append((a, b, b + n, a + n))
    faces.append(tuple(range((len(rings) - 1) * n, len(rings) * n)))
    obj = mesh._mesh_object(name, [tuple(v * 0.001 for v in p) for ring in rings for p in ring], faces)
    obj.data.materials.append(material)
    if smooth:
        for face in obj.data.polygons:
            face.use_smooth = len(face.vertices) == 4
    return obj


def srgb_linear(hex_color):
    srgb = [int(hex_color[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in srgb)


def evaluated_mesh(instance, depsgraph):
    """返回求值后的世界坐标网格及三角面部件 ID，坐标单位为米。"""
    vertices, triangles, part_ids = [], [], []
    for part_id, obj in instance.parts.items():
        evaluated = obj.evaluated_get(depsgraph)
        data = evaluated.data
        start = len(vertices)
        vertices.extend(evaluated.matrix_world @ vertex.co for vertex in data.vertices)
        triangles.extend(tuple(start + i for i in face.vertices) for face in data.loop_triangles)
        part_ids.extend([part_id] * len(data.loop_triangles))
    return vertices, triangles, part_ids


def discard_instance(instance):
    materials = set()
    for obj in instance.parts.values():
        data = obj.data
        materials.update(material for material in data.materials if material is not None)
        bpy.data.objects.remove(obj, do_unlink=True)
        bpy.data.meshes.remove(data)
    for material in materials:
        if not material.users:
            bpy.data.materials.remove(material)


def collision_surface(instance):
    bpy.context.view_layer.update()
    vertices, triangles, _ = evaluated_mesh(instance, bpy.context.evaluated_depsgraph_get())
    return BVHTree.FromPolygons(vertices, triangles, all_triangles=True)
