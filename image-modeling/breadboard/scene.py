"""场景：相机取景、灯光、桌面。长度单位统一为米（Blender 默认 1 BU = 1 m）。"""

import math
import os
import time

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Quaternion, Vector

from . import materials


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def _enable_gpu(scene):
    """按 CYCLES_BACKEND 或默认优先级选择 GPU 后端，失败时回退 CPU。"""
    preferences = bpy.context.preferences.addons["cycles"].preferences
    requested = os.environ.get("CYCLES_BACKEND", "").strip().upper()
    for backend in [requested] if requested else ["OPTIX", "CUDA", "ONEAPI"]:
        for attempt in range(4):
            try:
                preferences.compute_device_type = backend
                preferences.refresh_devices()
            except TypeError:
                break
            devices = [device for device in preferences.devices if device.type == backend]
            if devices:
                break
            time.sleep(1.5)  # 多进程同时启动时设备枚举可能瞬时为空
        devices = [device for device in preferences.devices if device.type == backend]
        if not devices:
            continue
        for device in preferences.devices:
            device.use = device.type == backend
        scene.cycles.device = "GPU"
        print(f"[render] Cycles {backend}，设备 {[device.name for device in devices]}", flush=True)
        return
    scene.cycles.device = "CPU"
    print("[render] 未发现可用 GPU，回退 CPU", flush=True)


def setup_render(scene, resolution, samples, exposure=0.0, view_transform="Standard"):
    scene.render.engine = "CYCLES"
    if os.environ.get("CYCLES_DEVICE", "").strip().upper() == "GPU":
        _enable_gpu(scene)
    else:
        scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.use_adaptive_sampling = True
    if os.environ.get("CYCLES_PERSISTENT", "").strip():
        scene.render.use_persistent_data = True
    scene.render.resolution_x, scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.view_settings.view_transform = view_transform
    scene.view_settings.exposure = exposure
    scene.view_settings.gamma = 1.0


def add_table(kind, size=1.4, z=-0.0002):
    mesh = bpy.data.meshes.new("table")
    half = size / 2.0
    mesh.from_pydata(
        [(-half, -half, z), (half, -half, z), (half, half, z), (-half, half, z)],
        [],
        [(0, 1, 2, 3)],
    )
    obj = bpy.data.objects.new("table", mesh)
    obj.data.materials.append(materials.table(kind))
    bpy.context.collection.objects.link(obj)
    return obj


def add_world(scene, color=(0.55, 0.57, 0.60), strength=0.25):
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    background = world.node_tree.nodes.get("Background")
    background.inputs["Color"].default_value = (*color, 1.0)
    background.inputs["Strength"].default_value = strength
    scene.world = world


def _area_light(name, location, target, power, size, color=(1.0, 1.0, 1.0)):
    data = bpy.data.lights.new(name, type="AREA")
    data.energy = power
    data.size = size
    data.color = color
    obj = bpy.data.objects.new(name, data)
    obj.location = location
    bpy.context.collection.objects.link(obj)
    direction = Vector(target) - Vector(location)
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    return obj


def add_lights(preset, target=(0, 0, 0.0085)):
    """按预设放灯光；角度以板中心为参考。"""
    tx, ty, tz = target
    presets = {
        "soft": [(135, 58, 3.6, 0.30), (-40, 32, 1.9, 0.40), (60, 15, 1.1, 0.30)],
        "soft2": [(115, 52, 3.2, 0.28), (-55, 38, 2.2, 0.42), (-120, 25, 0.9, 0.30)],
        "left": [(200, 22, 9.0, 0.16), (20, 60, 1.4, 0.40)],
        "right": [(-20, 22, 9.0, 0.16), (160, 60, 1.4, 0.40)],
        "back": [(95, 18, 6.0, 0.20), (250, 65, 1.0, 0.35)],
        "dim": [(140, 45, 1.2, 0.40), (300, 30, 0.5, 0.35)],
    }
    lights = []
    for index, (azimuth, elevation, power, size) in enumerate(presets.get(preset, presets["soft"])):
        az, el = math.radians(azimuth), math.radians(elevation)
        radius = 0.55
        location = (
            tx + radius * math.cos(el) * math.cos(az),
            ty + radius * math.cos(el) * math.sin(az),
            tz + radius * math.sin(el),
        )
        lights.append(_area_light(f"light-{index}", location, target, power, size))
    return lights


def _project_bounds(scene, camera, points):
    xs, ys = [], []
    for point in points:
        projected = world_to_camera_view(scene, camera, Vector(point))
        xs.append(projected.x)
        ys.append(projected.y)
    return max(xs) - min(xs), max(ys) - min(ys), (min(xs) + max(xs)) / 2.0, (min(ys) + max(ys)) / 2.0


def place_camera(
    scene,
    corners,
    azimuth_deg=0.0,
    elevation_deg=88.0,
    roll_deg=0.0,
    fill=0.78,
    lens_mm=50.0,
    shift=(0.0, 0.0),
    target_z=0.0085,
):
    """按「板面占画幅比例」求解相机距离，并把板中心对准画面中心。"""
    camera_data = bpy.data.cameras.new("camera")
    camera_data.lens = lens_mm
    camera_data.sensor_width = 36.0
    camera_data.sensor_fit = "AUTO"
    camera = bpy.data.objects.new("camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    az, el = math.radians(azimuth_deg), math.radians(elevation_deg)
    direction = Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    target = Vector((0.0, 0.0, target_z))

    # 显式构造相机基：图像水平≈板长边(+X)，图像垂直≈板短边(+Y)。
    # 直接 to_track_quat 在接近正俯拍时会退化成任意朝向。
    z_cam = direction.normalized()
    up_hint = Vector((0.0, 1.0, 0.0))
    y_cam = (up_hint - z_cam * up_hint.dot(z_cam)).normalized()
    x_cam = y_cam.cross(z_cam)
    rotation = Matrix((x_cam, y_cam, z_cam)).transposed().to_quaternion()
    if roll_deg:
        rotation = rotation @ Quaternion((0.0, 0.0, 1.0), math.radians(roll_deg))
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = rotation

    # 距离二分：先满足画幅占比，再按 shift 微调构图。
    low, high = 0.05, 4.0
    for _ in range(36):
        mid = (low + high) / 2.0
        camera.location = target + direction * mid
        bpy.context.view_layer.update()
        span_x, span_y, _, _ = _project_bounds(scene, camera, corners)
        if max(span_x, span_y) > fill:
            low = mid
        else:
            high = mid
    distance = (low + high) / 2.0
    camera.location = target + direction * distance

    # shift 用「画面内的归一化偏移」换算成镜头 shift，保持板始终在画面里。
    camera_data.shift_x = -shift[0]
    camera_data.shift_y = -shift[1]
    bpy.context.view_layer.update()
    return camera
