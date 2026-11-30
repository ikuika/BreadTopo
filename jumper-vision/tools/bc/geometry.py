"""BC 追踪的几何工具：等距重采样、朝向对齐裁剪、带符号方向分桶、遮挡区间。

坐标约定：图像 x 向右、y 向下。

朝向 theta = degrees(atan2(hy, hx))，OpenCV `getRotationMatrix2D` 必须传
angle = 90 + theta 才能把 heading 转到输出图的正上方。旧写法 90 - theta
只在 theta = 0 时碰巧正确（(0,1) 仍朝下、(1,1) 转成朝右），自检覆盖四象限。

动作空间：0..15 为相对朝向的方向桶（22.5 度一档，正值为图像顺时针方向），
16 = jump，17 = terminate。方向桶数可扩为 32（11.25 度一档）：此时桶 0..31，
32 = jump，33 = terminate；jump/terminate 的索引始终等于桶数及其加一。
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import cv2
import numpy as np

ACTION_DIRS = 16
JUMP = ACTION_DIRS
TERMINATE = ACTION_DIRS + 1
ACTIONS = TERMINATE + 1
BIN_DEG = 360.0 / ACTION_DIRS
CROP_SIZE = 128


def resample(points: Sequence[Sequence[float]], step: float = 4.0) -> list[tuple[float, float]]:
    """按弧长等距重采样，跳过出镜头的点（调用方负责过滤）。"""
    kept = [(float(u), float(v)) for u, v in points]
    if len(kept) < 2:
        return kept
    result = [kept[0]]
    carry = 0.0
    for (u0, v0), (u1, v1) in zip(kept, kept[1:]):
        length = math.hypot(u1 - u0, v1 - v0)
        if length <= 1e-6:
            continue
        travelled = step - carry
        while travelled <= length:
            ratio = travelled / length
            result.append((u0 + (u1 - u0) * ratio, v0 + (v1 - v0) * ratio))
            travelled += step
        carry = length - (travelled - step)
    if result[-1] != kept[-1]:
        result.append(kept[-1])
    return result


def heading_at(points: Sequence[Sequence[float]], index: int, back: int = 2) -> np.ndarray:
    """第 index 点的朝向：用 index-back 指过来的单位向量；首点退化为指向下一点。"""
    if len(points) < 2:
        return np.array([1.0, 0.0])
    if index <= 0:
        vector = np.subtract(points[1], points[0])
    else:
        source = max(0, index - back)
        vector = np.subtract(points[index], points[source])
        if np.linalg.norm(vector) < 1e-6:
            vector = np.subtract(points[min(index + 1, len(points) - 1)], points[index])
    norm = float(np.linalg.norm(vector))
    if norm < 1e-6:
        return np.array([1.0, 0.0])
    return vector / norm


def drifted_history(points: np.ndarray, offset: float, rotation: float,
                    lookback: float = 48.0) -> np.ndarray:
    """逐渐偏移末尾路径，使其终点与扰动位置一致，末端切线也随朝向变化。"""
    if len(points) < 2:
        return points.copy()
    recent = points[-32:]
    delta = np.diff(recent, axis=0)
    distance = np.r_[np.cumsum(np.linalg.norm(delta, axis=1)[::-1])[::-1], 0.0]
    span = min(lookback, float(distance[0]))
    result = points.copy()
    if span <= 1e-6:
        return result
    heading = heading_at(recent, len(recent) - 1)
    normal = np.array([-heading[1], heading[0]])
    t = np.clip(1.0 - distance / span, 0.0, 1.0)
    displacement = t**2 * ((3.0 - 2.0 * t) * offset
                            + (t - 1.0) * span * math.tan(rotation))
    result[-len(recent):] += displacement[:, None] * normal
    return result


def backtrack_history(points: np.ndarray, pos: int, ahead: int) -> np.ndarray:
    """out-and-back 历史：沿真值再前进 ahead 格后折返回 pos，终点即当前位置。

    path 通道因此画出重访尖峰，模拟策略掉头倒走后的已走轨迹；配合反向
    heading 与"转回前进"标签，教模型在重访状态下否决继续倒走。
    """
    end = min(pos + ahead, len(points) - 1)
    outbound = points[: end + 1]
    returning = points[pos: end + 1][::-1]
    return np.concatenate([outbound, returning[1:]], axis=0)


def rotation_angle(heading: Sequence[float]) -> float:
    """OpenCV 需要的旋转角：把 heading 转到正上方。"""
    return 90.0 + math.degrees(math.atan2(float(heading[1]), float(heading[0])))


def crop_matrix(center: Sequence[float], heading: Sequence[float], size: int = CROP_SIZE) -> np.ndarray:
    """把 center 移到输出中心，并把 heading 转到正上方。返回 2x3 仿射矩阵。"""
    matrix = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), rotation_angle(heading), 1.0)
    matrix[0, 2] += size / 2.0 - float(center[0])
    matrix[1, 2] += size / 2.0 - float(center[1])
    return matrix


def transform_points(points: Iterable[Sequence[float]], matrix: np.ndarray) -> np.ndarray:
    array = np.asarray([[float(u), float(v)] for u, v in points], dtype=np.float32)
    if array.size == 0:
        return array.reshape(0, 2)
    ones = np.ones((len(array), 1), dtype=np.float32)
    return array @ matrix[:, :2].T + matrix[:, 2]


def rotate_image(image: np.ndarray, matrix: np.ndarray, size: int = CROP_SIZE,
                 nearest: bool = False) -> np.ndarray:
    flags = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(image, matrix, (size, size), flags=flags, borderMode=cv2.BORDER_REPLICATE)


def rotate_region(image: np.ndarray, matrix: np.ndarray, size: int = CROP_SIZE) -> np.ndarray:
    """先裁出输出窗口对应的源区域再最近邻 warp，结果与 rotate_image(nearest) 逐位一致。

    输出 128 窗口只依赖源图的一小块；整幅 warp 在大掩膜上每步都要付出全图代价。
    线性插值下裁剪会改变定点舍入，故只提供最近邻版本。
    """
    corners = np.array([[0.0, 0.0], [size, 0.0], [0.0, size], [size, size]], dtype=np.float32)
    inverse = cv2.invertAffineTransform(matrix)
    mapped = corners @ inverse[:, :2].T + inverse[:, 2]
    height, width = image.shape[:2]
    x0 = max(int(np.floor(mapped[:, 0].min())) - 1, 0)
    y0 = max(int(np.floor(mapped[:, 1].min())) - 1, 0)
    x1 = min(int(np.ceil(mapped[:, 0].max())) + 1, width)
    y1 = min(int(np.ceil(mapped[:, 1].max())) + 1, height)
    if x0 >= x1 or y0 >= y1:
        return rotate_image(image, matrix, size, nearest=True)
    moved = matrix.copy()
    moved[:, 2] += matrix[:, :2] @ np.array([x0, y0], dtype=np.float32)
    return cv2.warpAffine(image[y0:y1, x0:x1], moved, (size, size),
                          flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REPLICATE)


def direction_bin(step: Sequence[float], heading: Sequence[float],
                  dirs: int = ACTION_DIRS) -> int:
    """带符号相对角 -> 0..dirs-1；0 表示正前方，正值为图像顺时针。"""
    step_deg = math.degrees(math.atan2(float(step[1]), float(step[0])))
    head_deg = math.degrees(math.atan2(float(heading[1]), float(heading[0])))
    relative = (step_deg - head_deg + 180.0) % 360.0 - 180.0
    return int(round(relative / (360.0 / dirs))) % dirs


def direction_vector(bin_index: int, heading: Sequence[float],
                     dirs: int = ACTION_DIRS, residual: float = 0.0) -> np.ndarray:
    """direction_bin 的逆：把 heading 在图像坐标系里旋转 bin*360/dirs 度。"""
    angle = math.radians(bin_index * 360.0 / dirs) + residual
    hx, hy = float(heading[0]), float(heading[1])
    return np.array([hx * math.cos(angle) - hy * math.sin(angle),
                     hx * math.sin(angle) + hy * math.cos(angle)])


def direction_residual(step: Sequence[float], heading: Sequence[float],
                       action: int, bins: int) -> tuple[float, float]:
    """返回专家步进相对该桶中心的 (sin, cos)。"""
    dx, dy = step
    norm = math.hypot(dx, dy)
    if norm == 0:
        return 0.0, 1.0
    x, y = direction_vector(action, heading, bins)
    return (x * dy - y * dx) / norm, (x * dx + y * dy) / norm


def merge_action(action: int, bins: int = ACTION_DIRS,
                 in_dirs: int = ACTION_DIRS) -> int:
    """把 in_dirs 桶方向合并到 bins 桶（jump / terminate 顺延到 bins、bins+1）。

    急转方向在全量数据里只占 0.23%，8 桶能把它们并进相邻类，减少空类。
    """
    if action >= in_dirs:
        return bins + (action - in_dirs)
    return (action * bins // in_dirs) % bins


_GRID_CACHE: tuple[int, np.ndarray, np.ndarray] | None = None


def _grid(size: int) -> tuple[np.ndarray, np.ndarray]:
    global _GRID_CACHE
    if _GRID_CACHE is None or _GRID_CACHE[0] != size:
        axis = np.arange(size, dtype=np.float32)
        _GRID_CACHE = (size, *np.meshgrid(axis, axis))
    return _GRID_CACHE[1], _GRID_CACHE[2]


def hint_map(points: Sequence[Sequence[float]], matrix: np.ndarray,
             size: int = CROP_SIZE, sigma: float = 6.0) -> np.ndarray:
    """候选出口热图：每个候选一个高斯斑，取逐像素最大值。

    训练（GT 出口）与推理（检测出口）必须调用同一个函数，否则输入分布不一致。
    只计算 5σ 邻域；邻域外的值小于 4e-6，对输入的影响可以忽略。
    """
    hint = np.zeros((size, size), dtype=np.float32)
    if len(points) == 0:
        return hint
    transformed = transform_points(points, matrix)
    grid_u, grid_v = _grid(size)
    radius = int(np.ceil(5.0 * sigma))
    for u, v in transformed:
        if not (-radius < u < size + radius and -radius < v < size + radius):
            continue
        x0, x1 = max(0, int(np.floor(u - radius))), min(size, int(np.ceil(u + radius)) + 1)
        y0, y1 = max(0, int(np.floor(v - radius))), min(size, int(np.ceil(v + radius)) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        blob = np.exp(-((grid_u[y0:y1, x0:x1] - u) ** 2
                        + (grid_v[y0:y1, x0:x1] - v) ** 2) / (2 * sigma ** 2))
        np.maximum(hint[y0:y1, x0:x1], blob, out=hint[y0:y1, x0:x1])
    return hint


def runs(flags: Sequence[bool]) -> list[tuple[int, int, bool]]:
    """逐点可见性折叠成闭区间 (start, end, visible)。"""
    result: list[tuple[int, int, bool]] = []
    for index, flag in enumerate(flags):
        if result and result[-1][2] == flag:
            result[-1] = (result[-1][0], index, flag)
        else:
            result.append((index, index, flag))
    return result


def expert_actions(points: Sequence[Sequence[float]], visible: Sequence[bool],
                   step: float = 4.0, dirs: int = ACTION_DIRS) -> list[dict]:
    """把 4px 等距折线展开成专家动作序列。

    每个动作记录：pos（当前点索引）、action、jump_to（跳跃落点索引）。
    遮挡判定用 4px 逐点可见性，因此夹在两个 8px 采样点之间的短遮挡不会漏标。
    dirs 是方向桶数；jump/terminate 记为 dirs/dirs+1，由调用方决定是否合并。
    """
    total = len(points)
    if total < 2:
        return []
    advance = max(1, int(round(8.0 / step)))  # 8px 动作步长对应 4px 网格的格数
    jump_index, terminate_index = dirs, dirs + 1
    actions: list[dict] = []
    position = 0
    while True:
        following = position + advance
        if following >= total:
            actions.append({"pos": position, "action": terminate_index, "jump_to": total - 1})
            break
        gap = [index for index in range(position + 1, following + 1) if not visible[index]]
        if gap:
            landing = following
            while landing < total and not visible[landing]:
                landing += 1
            if landing >= total:
                actions.append({"pos": position, "action": terminate_index,
                                "jump_to": total - 1})
                break
            actions.append({"pos": position, "action": jump_index, "jump_to": landing})
            position = landing
            continue
        heading = heading_at(points, position)
        step_vector = np.subtract(points[following], points[position])
        actions.append({"pos": position, "action": direction_bin(step_vector, heading, dirs),
                        "jump_to": following})
        position = following
    return actions


def segment_hits(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回交点坐标 (k,2)、A 段序号 (k,)、B 段序号 (k,)。"""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2)), np.zeros(0, int), np.zeros(0, int)
    a1, a2 = a[:-1], a[1:]
    b1, b2 = b[:-1], b[1:]
    r = (a2 - a1)[:, None, :]
    s = (b2 - b1)[None, :, :]
    denom = r[..., 0] * s[..., 1] - r[..., 1] * s[..., 0]
    qp = b1[None, :, :] - a1[:, None, :]
    t = (qp[..., 0] * s[..., 1] - qp[..., 1] * s[..., 0]) / np.where(denom == 0, 1e-12, denom)
    u = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / np.where(denom == 0, 1e-12, denom)
    ok = (np.abs(denom) > 1e-9) & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1)
    ia, ib = np.nonzero(ok)
    if len(ia) == 0:
        return np.zeros((0, 2)), ia, ib
    points = a1[ia] + t[ia, ib][:, None] * (a2[ia] - a1[ia])
    return points, ia, ib


def _self_test() -> None:
    # 1. 旋转：8 个朝向经裁剪后都必须朝上
    for degrees in range(0, 360, 45):
        heading = np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])
        image = np.zeros((256, 256, 3), dtype=np.uint8)
        start = (128, 128)
        end = (int(128 + heading[0] * 60), int(128 + heading[1] * 60))
        cv2.line(image, start, end, (255, 255, 255), 3)
        matrix = crop_matrix(start, heading)
        crop = rotate_image(image, matrix)[:, :, 0]
        ys, xs = np.nonzero(crop > 127)
        assert xs.size > 20, f"heading {degrees} 裁剪后没有线"
        centroid_u, centroid_v = xs.mean(), ys.mean()
        assert centroid_v < 64 - 10, f"heading {degrees} 没有转到朝上（v={centroid_v:.1f}）"
        assert abs(centroid_u - 64) < 6, f"heading {degrees} 横向偏移 {centroid_u:.1f}"

    # 2. 分桶是带符号的：正前方两侧必须落在不同桶，且 decode 能还原
    for degrees in range(0, 360, 45):
        heading = np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees))])
        for index in range(ACTION_DIRS):
            vector = direction_vector(index, heading)
            assert direction_bin(vector, heading) == index, (degrees, index)
        left = direction_bin(np.array([-heading[1], heading[0]]), heading)
        right = direction_bin(np.array([heading[1], -heading[0]]), heading)
        assert left != right, f"heading {degrees} 左右转落进同一桶"

    # 3. 重采样等距且保留两端
    line = [(0.0, 0.0), (100.0, 0.0)]
    points = resample(line, 8.0)
    steps = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:])]
    assert all(abs(value - 8.0) < 1e-6 for value in steps[:-1]), steps
    assert points[0] == (0.0, 0.0) and points[-1] == (100.0, 0.0)

    # 4. 遮挡区间是闭区间
    assert runs([True, True, False, False, True]) == [(0, 1, True), (2, 3, False), (4, 4, True)]

    # 5. 落在两个动作采样点之间的短遮挡也要产生 jump
    points = [(index * 4.0, 0.0) for index in range(20)]
    visible = [True] * 20
    visible[5] = False  # 只遮一个 4px 采样点，位于 8px 动作网格之间
    actions = expert_actions(points, visible, 4.0)
    assert any(item["action"] == JUMP for item in actions), actions
    jumped = next(item for item in actions if item["action"] == JUMP)
    assert jumped["pos"] == 4 and jumped["jump_to"] == 6, jumped

    # 6. 扰动轨迹末尾与扰动后的当前位置对齐，保留远处已走历史。
    straight = np.array([(4.0 * index, 0.0) for index in range(30)], dtype=np.float32)
    drifted = drifted_history(straight, offset=8.0, rotation=0.0)
    assert np.array_equal(drifted[:10], straight[:10])
    assert np.allclose(drifted[-1] - straight[-1], [0.0, 8.0])
    assert np.all(straight[:, 1] == 0.0)

    print("geometry self-test passed")


if __name__ == "__main__":
    _self_test()
