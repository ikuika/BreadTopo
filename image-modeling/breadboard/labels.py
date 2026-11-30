"""真值标签：孔口几何中心的投影、可见性、局部孔距。"""

import math

from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector


def _pixel(scene, camera, point):
    projected = world_to_camera_view(scene, camera, Vector(point))
    width = scene.render.resolution_x
    height = scene.render.resolution_y
    # 识别器按像素中心取值（OpenCV 约定），标签也必须是像素中心坐标；
    # 直接乘分辨率得到的是像素边界坐标，会恒定偏半个像素。
    return projected.x * width - 0.5, (1.0 - projected.y) * height - 0.5, projected.z


def project_points(scene, camera, points):
    return [_pixel(scene, camera, point) for point in points]


def _occluded(board, camera_location, point):
    """只测板体本身：板是唯一遮挡物，避免桌子/灯光误判。"""
    origin = Vector(camera_location)
    target = Vector(point)
    offset = target - origin
    distance = offset.length
    if distance < 1e-6:
        return True
    hit, _, _, _ = board.ray_cast(origin, offset.normalized(), distance=distance - 1e-4)
    return bool(hit)


def build_labels(scene, camera, board, spec, world_holes, corners, meta):
    """生成一张图的完整真值。world_holes: [(Hole, (x,y,z) mm)]。"""
    width = scene.render.resolution_x
    height = scene.render.resolution_y

    projected = []
    for hole, position_mm in world_holes:
        point = (position_mm[0] / 1000.0, position_mm[1] / 1000.0, position_mm[2] / 1000.0)
        u, v, depth = _pixel(scene, camera, point)
        projected.append((u, v, depth, point))

    # 同一行的相邻孔求局部孔距（像素）。
    rows = {}
    for index, (hole, _) in enumerate(world_holes):
        rows.setdefault(round(hole.y_mm, 4), []).append(index)

    pitch = [None] * len(world_holes)
    for indices in rows.values():
        indices.sort(key=lambda i: world_holes[i][0].x_mm)
        for position, index in enumerate(indices):
            neighbors = []
            if position > 0:
                neighbors.append(indices[position - 1])
            if position + 1 < len(indices):
                neighbors.append(indices[position + 1])
            distances = [
                math.hypot(projected[index][0] - projected[other][0],
                           projected[index][1] - projected[other][1])
                for other in neighbors
            ]
            pitch[index] = sum(distances) / len(distances) if distances else None

    holes = []
    for index, (hole, position_mm) in enumerate(world_holes):
        u, v, depth, point = projected[index]
        # 与 jumper 相机投影共用像素中心约定：有效范围是 [-0.5, 边长-0.5)。
        in_frame = (
            -0.5 <= u < width - 0.5
            and -0.5 <= v < height - 0.5
            and depth > 0
        )
        # 画外孔不参与遮挡判定，避免统计出「画外且被遮挡」的矛盾标签。
        occluded = bool(in_frame and _occluded(board, camera.location, point))
        holes.append(
            {
                "id": hole.id,
                "region": hole.region,
                "xyz_mm": [round(value, 4) for value in position_mm],
                "u": round(u, 3),
                "v": round(v, 3),
                "in_frame": bool(in_frame),
                "occluded": bool(occluded),
                "visible": bool(in_frame and not occluded),
                "pitch_px": None if pitch[index] is None else round(pitch[index], 3),
            }
        )

    board_quad = [
        [round(u, 3), round(v, 3)]
        for u, v, _ in project_points(scene, camera, corners)
    ]

    visible_pitch = [item["pitch_px"] for item in holes if item["visible"] and item["pitch_px"]]
    visible_pitch.sort()
    median_pitch = visible_pitch[len(visible_pitch) // 2] if visible_pitch else None

    return {
        "image": {"path": meta["image_path"], "width": width, "height": height},
        "board": spec.to_dict(),
        "camera": meta["camera"],
        "pose": meta["pose"],
        "render": meta["render"],
        "post": meta["post"],
        "board_quad": board_quad,
        "holes": holes,
        "stats": {
            "holes": len(holes),
            "visible": sum(1 for item in holes if item["visible"]),
            "in_frame": sum(1 for item in holes if item["in_frame"]),
            "occluded": sum(1 for item in holes if item["occluded"]),
            "median_pitch_px": None if median_pitch is None else round(median_pitch, 3),
        },
    }
