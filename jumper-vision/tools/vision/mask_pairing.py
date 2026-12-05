"""Instance-mask conversion and endpoint pairing shared by inference and evaluation."""

from __future__ import annotations

import math
from collections import defaultdict

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _mask_direction(mask):
    ys, xs = np.nonzero(mask)
    if xs.size < 10:
        return None
    values, vectors = np.linalg.eigh(np.cov(np.vstack([xs, ys])))
    return vectors[:, int(values.argmax())]


def _mask_gap(first, second, limit):
    """两掩膜的最近像素距离与连线方向；窗口外直接视为无穷远。

    np.nonzero 返回 (row, col)，这里显式按 (y, x) 解包，保证方向向量与
    `_mask_direction` 的 PCA 主轴在同一坐标系里。
    """
    ys, xs = np.nonzero(first)
    other_ys, other_xs = np.nonzero(second)
    if xs.size == 0 or other_xs.size == 0:
        return math.inf, None
    inside = (
        (other_xs >= xs.min() - limit) & (other_xs <= xs.max() + limit)
        & (other_ys >= ys.min() - limit) & (other_ys <= ys.max() + limit)
    )
    if not inside.any():
        return math.inf, None
    other_xs, other_ys = other_xs[inside], other_ys[inside]
    picks = np.linspace(0, xs.size - 1, min(xs.size, 200)).astype(int)
    distances = np.hypot(
        xs[picks][:, None] - other_xs[None, :], ys[picks][:, None] - other_ys[None, :],
    )
    flat = int(distances.argmin())
    row, column = divmod(flat, distances.shape[1])
    vector = np.array([other_xs[column] - xs[picks[row]], other_ys[column] - ys[picks[row]]], float)
    norm = float(np.linalg.norm(vector))
    return float(distances[row, column]), (vector / norm if norm else None)


def _joinable(directions, masks, first, second, gap, cos_limit):
    """两段是否属于同一根线：缺口够近、主轴共线、缺口连线也顺着走向。"""
    if directions[first] is None or directions[second] is None:
        return False
    if abs(float(directions[first] @ directions[second])) < cos_limit:
        return False
    distance, vector = _mask_gap(masks[first], masks[second], gap)
    if distance > gap or distance < 1.5 or vector is None:
        return False
    # 两段必须首尾相接，而不是并排贴合。
    return abs(float(vector @ directions[first])) >= cos_limit


def _cluster(count, candidates, masks, gap, angle_deg):
    """在候选片段里按几何连续性做并查集分组，返回 根→成员 列表。"""
    parent = {index: index for index in candidates}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    directions = {index: _mask_direction(masks[index]) for index in candidates}
    cos_limit = math.cos(math.radians(angle_deg))
    for position, first in enumerate(candidates):
        for second in candidates[position + 1:]:
            if _joinable(directions, masks, first, second, gap, cos_limit):
                parent[find(second)] = find(first)

    groups: dict[int, list[int]] = defaultdict(list)
    for index in candidates:
        groups[find(index)].append(index)
    return list(groups.values())


def merge_masks(masks, gap, angle_deg):
    """把同一根线被遮挡断开的两段合并：缺口小、两端方向共线、连线也顺着走向。"""
    if len(masks) < 2:
        return masks
    return [
        np.logical_or.reduce([masks[i] for i in members])
        for members in _cluster(len(masks), list(range(len(masks))), masks, gap, angle_deg)
    ]


def stitch_masks(masks, anchors, gap, angle_deg):
    """只合并各自至少落了一个端点的片段，返回 (新掩膜列表, 旧索引→新索引)。

    与 merge_masks 的区别是不碰没有端点的片段，避免把与配对无关的线并进来。
    """
    anchors = sorted({int(index) for index in anchors if 0 <= int(index) < len(masks)})
    mapping = {index: index for index in range(len(masks))}
    if len(anchors) < 2:
        return list(masks), mapping
    new_masks = list(masks)
    for members in _cluster(len(masks), anchors, masks, gap, angle_deg):
        if len(members) < 2:
            continue
        merged_index = len(new_masks)
        new_masks.append(np.logical_or.reduce([masks[i] for i in members]))
        for member in members:
            mapping[member] = merged_index
    return new_masks, mapping


def _assign_to_masks(endpoints, masks, width, height, radius):
    """每个端点取半径内最近掩膜像素所属的实例，返回 掩膜索引→端点索引。"""
    groups: dict[int, list[int]] = defaultdict(list)
    unassigned: list[int] = []
    for index, endpoint in enumerate(endpoints):
        u, v = endpoint["u"], endpoint["v"]
        best_index, best_distance = None, math.inf
        x0, y0 = max(0, int(u - radius)), max(0, int(v - radius))
        x1, y1 = min(width, int(u + radius) + 1), min(height, int(v + radius) + 1)
        for mask_index, mask in enumerate(masks):
            window = mask[y0:y1, x0:x1]
            ys, xs = np.nonzero(window)
            if xs.size == 0:
                continue
            distances = np.hypot(xs + x0 - u, ys + y0 - v)
            pick = int(distances.argmin())
            if distances[pick] < best_distance:
                best_index, best_distance = mask_index, float(distances[pick])
        if best_index is None:
            unassigned.append(index)
        else:
            groups[best_index].append(index)
    return groups, unassigned


def _select_pairs(endpoints, groups, unassigned=()):
    """组内按置信度取前二成对，其余与未归属端点一起退回复核。"""
    pairs = []
    leftovers = list(unassigned)
    for indices in groups.values():
        indices = sorted(indices, key=lambda i: endpoints[i]["conf"], reverse=True)
        if len(indices) >= 2:
            pairs.append((endpoints[indices[0]], endpoints[indices[1]]))
            leftovers.extend(indices[2:])
        elif indices:
            leftovers.append(indices[0])
    return pairs, [endpoints[index] for index in leftovers]


def pair_by_masks(endpoints, masks, width, height, radius):
    """端点落到哪个实例掩膜就归哪根线；同一掩膜内的两个端点成对。"""
    groups, unassigned = _assign_to_masks(endpoints, masks, width, height, radius)
    return _select_pairs(endpoints, groups, unassigned)


def pair_by_masks_stitched(endpoints, masks, width, height, radius, gap, angle_deg):
    """先按掩膜归属端点，再把"只有一端"的片段按几何连续性缝合后配对。

    已含两个端点的实例视为完整，不参与缝合；这是对"同一根线被遮挡切成两段、
    两个端点各落一段"这类漏配的直接补救。
    """
    groups, unassigned = _assign_to_masks(endpoints, masks, width, height, radius)
    # 只缝合"本身不完整"的片段：已经有两个以上端点的实例大概率是完整的线，
    # 再与别段合并会破坏本来正确的配对（val 96 上实测会掉 1~3 个点）。
    anchors = [mask_index for mask_index, indices in groups.items() if len(indices) == 1]
    if gap <= 0 or len(anchors) < 2:
        return _select_pairs(endpoints, groups, unassigned)
    _, mapping = stitch_masks(masks, anchors, gap, angle_deg)
    regrouped: dict[int, list[int]] = defaultdict(list)
    for mask_index, indices in groups.items():
        regrouped[mapping[mask_index]].extend(indices)
    return _select_pairs(endpoints, regrouped, unassigned)


def _nearest_pixel(mask, u, v, radius, height, width):
    """掩膜在 (u,v) 半径窗口内最近的像素，返回 (距离, x, y)。"""
    x0, y0 = max(0, int(u - radius)), max(0, int(v - radius))
    x1, y1 = min(width, int(u + radius) + 1), min(height, int(v + radius) + 1)
    if x1 <= x0 or y1 <= y0:
        return math.inf, None, None
    ys, xs = np.nonzero(mask[y0:y1, x0:x1])
    if xs.size == 0:
        return math.inf, None, None
    xs, ys = xs + x0, ys + y0
    distances = np.hypot(xs - u, ys - v)
    pick = int(distances.argmin())
    return float(distances[pick]), int(xs[pick]), int(ys[pick])


def _endpoint_mask_cost(endpoint, mask, width, height, radius, align_weight):
    u, v = endpoint["u"], endpoint["v"]
    distance, px, py = _nearest_pixel(mask, u, v, radius, height, width)
    direction = endpoint.get("dir")
    if direction is not None and 0 < distance < math.inf:
        vector = np.array([px - u, py - v], float)
        norm = float(np.linalg.norm(vector))
        if float((vector / norm) @ direction) < 0:
            return distance * align_weight
    return distance


def _assign_greedy(endpoints, masks, width, height, radius, capacity, align_weight):
    """按代价升序占位，每个掩膜最多接受 capacity 个端点。"""
    candidates = []
    for index, endpoint in enumerate(endpoints):
        for mask_index, mask in enumerate(masks):
            cost = _endpoint_mask_cost(endpoint, mask, width, height, radius, align_weight)
            if math.isfinite(cost):
                candidates.append((cost, index, mask_index))
    candidates.sort()
    groups: dict[int, list[int]] = defaultdict(list)
    assigned: set[int] = set()
    for _, index, mask_index in candidates:
        if index in assigned or len(groups[mask_index]) >= capacity:
            continue
        assigned.add(index)
        groups[mask_index].append(index)
    return groups, [index for index in range(len(endpoints)) if index not in assigned]


def _exit_ray_mask_cost(endpoint, mask, width, height, radius, align_weight):
    anchor = dict(endpoint)
    if endpoint.get("exit_u") is not None and endpoint.get("exit_v") is not None:
        anchor.update(u=endpoint["exit_u"], v=endpoint["exit_v"])
    cost = _endpoint_mask_cost(anchor, mask, width, height, radius, align_weight)
    if cost >= radius:
        return math.inf
    direction = anchor.get("dir")
    if direction is not None:
        support_radius = 0.24 * radius
        supported = 0
        for fraction in (0.16, 0.32, 0.48, 0.64):
            step = radius * fraction
            u, v = anchor["u"] + step * direction[0], anchor["v"] + step * direction[1]
            distance, _, _ = _nearest_pixel(mask, u, v, support_radius, height, width)
            supported += int(distance <= support_radius)
        cost += 0.10 * radius * (4 - supported)
    return cost if cost < radius else math.inf


def rank_exit_masks(endpoint, masks, radius):
    """Return nearby instance indices ordered by exit support and stable mask index."""
    ranked = []
    for index, mask in enumerate(masks):
        height, width = mask.shape
        cost = _exit_ray_mask_cost(endpoint, mask, width, height, radius, 4.0)
        if math.isfinite(cost):
            ranked.append((cost, index))
    return [index for _, index in sorted(ranked)]


def _assign_global(endpoints, masks, width, height, radius, capacity, align_weight, cost_fn, reject=None):
    if not endpoints or not masks or capacity <= 0:
        return {}, list(range(len(endpoints)))
    costs = np.array([[cost_fn(endpoint, mask, width, height, radius, align_weight)
                       for mask in masks] for endpoint in endpoints])
    # 用专用空位保证每个端点都有可解的分配，实际掩膜有 capacity 个等价槽位。
    if reject is None:
        max_cost = np.max(costs, where=np.isfinite(costs), initial=0.0)
        reject = (max_cost + 1.0) * (len(endpoints) + 1)
    slots = np.repeat(costs, capacity, axis=1)
    real_slots = slots.shape[1]
    with_empty = np.concatenate((slots, np.full((len(endpoints), len(endpoints)), reject)), axis=1)
    rows, columns = linear_sum_assignment(with_empty)
    groups: dict[int, list[int]] = defaultdict(list)
    unassigned = []
    for row, column in zip(rows, columns):
        if column < real_slots:
            groups[int(column) // capacity].append(int(row))
        else:
            unassigned.append(int(row))
    return groups, unassigned


def _segment_inside(mask, first, second, samples=32):
    """两端连线上落在掩膜内的采样点比例，用来判断这对端点是否沿同一根线。"""
    inside = 0
    for u, v in zip(np.linspace(first["u"], second["u"], samples),
                    np.linspace(first["v"], second["v"], samples)):
        x, y = int(round(u)), int(round(v))
        if 0 <= y < mask.shape[0] and 0 <= x < mask.shape[1] and mask[y, x]:
            inside += 1
    return inside / samples


def _select_pairs_by_path(endpoints, groups, masks, capacity, unassigned=()):
    """组内枚举端点对，选连线最贴合掩膜的一对；容量之外的端点退回复核。"""
    pairs = []
    leftovers = list(unassigned)
    for mask_index, indices in groups.items():
        indices = list(indices)
        if len(indices) < 2:
            leftovers.extend(indices)
            continue
        best_key, best_pair = None, None
        for position, first in enumerate(indices):
            for second in indices[position + 1:]:
                ratio = _segment_inside(masks[mask_index], endpoints[first], endpoints[second])
                length = math.hypot(endpoints[first]["u"] - endpoints[second]["u"],
                                    endpoints[first]["v"] - endpoints[second]["v"])
                key = (ratio, -length)
                if best_key is None or key > best_key:
                    best_key, best_pair = key, (first, second)
        pairs.append((endpoints[best_pair[0]], endpoints[best_pair[1]]))
        leftovers.extend(i for i in indices if i not in best_pair)
    return pairs, [endpoints[index] for index in leftovers]


def assign_endpoints(endpoints, masks, width, height, radius,
                     capacity=2, align_weight=2.0, *, assignment="greedy"):
    """端点→实例掩膜的带容量归属，返回 (掩膜索引→端点索引, 未归属端点)。

    evidence 配对与 BC 线身份通道共用这一实现：部署时喂给策略的身份掩膜，
    就是配对阶段会采用的归属。需要方向惩罚时先调用 `exit_directions`。
    """
    if assignment == "greedy":
        return _assign_greedy(endpoints, masks, width, height, radius, capacity, align_weight)
    if assignment == "global":
        return _assign_global(endpoints, masks, width, height, radius, capacity, align_weight,
                              _endpoint_mask_cost)
    if assignment == "exit-ray-global":
        return _assign_global(endpoints, masks, width, height, radius, capacity, align_weight,
                              _exit_ray_mask_cost, reject=radius)
    raise ValueError(f"未知端点归属：{assignment}")


CROSSING_SPLIT_MIN_ANGLE_DEG = 15.0
CROSSING_SPLIT_MIN_OFFSET_PX = 4.0
CROSSING_SPLIT_INLIER_PX = 2.0


def _line_fit(points):
    centre = points.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((points - centre).T))
    axis = vectors[:, int(values.argmax())]
    return centre, axis


def _line_distance(points, line):
    centre, axis = line
    normal = np.array([-axis[1], axis[0]])
    return np.abs((points - centre) @ normal)


def _ransac_axis(points, rng):
    """在点集里找支持像素最多的一条直线，返回 (内点掩码, 线) 或 None。"""
    least = max(8, int(0.12 * len(points)))
    best, best_line = None, None
    for _ in range(128):
        pick = rng.choice(len(points), 2, replace=False)
        delta = points[pick[1]] - points[pick[0]]
        length = float(np.hypot(*delta))
        if length < 6.0:
            continue
        axis = delta / length
        inliers = np.abs((points - points[pick[0]]) @ np.array([-axis[1], axis[0]])) \
            <= CROSSING_SPLIT_INLIER_PX
        if best is None or np.count_nonzero(inliers) > np.count_nonzero(best):
            best, best_line = inliers, _line_fit(points[inliers])
    return (best, best_line) if best is not None and np.count_nonzero(best) >= least else None


def _two_line_fit(points):
    """RANSAC 找两条主线，再用最近者归属做几步重拟合；解释不了两次线就返回 None。"""
    if len(points) < 8:
        return None
    rng = np.random.default_rng(0)
    sample = points if len(points) <= 2000 \
        else points[rng.choice(len(points), 2000, replace=False)]
    first = _ransac_axis(sample, rng)
    if first is None:
        return None
    rest = sample[~first[0]]
    second = _ransac_axis(rest, rng)
    if second is None:
        return None
    lines = [first[1], second[1]]
    for _ in range(3):
        labels = _line_distance(points, lines[1]) < _line_distance(points, lines[0])
        for label, line in ((False, 0), (True, 1)):
            members = points[labels == label]
            if len(members) >= 8:
                lines[line] = _line_fit(members)
    labels = _line_distance(points, lines[1]) < _line_distance(points, lines[0])
    if min(np.count_nonzero(labels), np.count_nonzero(~labels)) < 0.25 * len(points):
        return None
    separation = float(_line_distance(lines[1][0][None], lines[0])[0])
    if separation < CROSSING_SPLIT_MIN_OFFSET_PX and \
            abs(float(np.dot(lines[0][1], lines[1][1]))) > math.cos(math.radians(CROSSING_SPLIT_MIN_ANGLE_DEG)):
        return None
    return lines


def split_crossing_masks(endpoints, masks, width, height, radius):
    """把多根线共用的融合掩膜在交叉处拆成两段。

    只处理半径内至少 4 个端点的掩膜：像素按两条 RANSAC 主线最近者归属，
    端点按入口像素距两条线的距离归到更近的一侧，且要求每条线恰好凑齐 2 个
    端点（对应部署时的容量 2）；单线拐弯加邻近端点等歧义情形不拆。
    返回 (新掩膜列表, 端点索引→新掩膜索引, 新掩膜下标集合)；原融合掩膜被替换。
    """
    kept, forced, split_indices = [], {}, set()
    for mask in masks:
        picks = []
        for index, endpoint in enumerate(endpoints):
            distance, px, py = _nearest_pixel(mask, endpoint["u"], endpoint["v"],
                                              radius, height, width)
            if px is not None and distance <= radius:
                picks.append((index, px, py))
        ys, xs = np.nonzero(mask)
        points = np.stack([xs, ys], axis=1).astype(float)
        lines = _two_line_fit(points) if len(picks) >= 3 else None
        if lines is None:
            kept.append(mask)
            continue
        halves = []
        distances = [_line_distance(points, line) for line in lines]
        nearest = distances[1] < distances[0]
        for label in (0, 1):
            half = np.zeros_like(mask)
            half[ys[nearest == label], xs[nearest == label]] = True
            halves.append(half)
        area = int(np.count_nonzero(mask))
        if min(np.count_nonzero(half) for half in halves) < 0.25 * area:
            kept.append(mask)
            continue
        sides = [[], []]
        for index, px, py in picks:
            distances = [float(_line_distance(np.array([[px, py]], float), line)[0])
                         for line in lines]
            side = 0 if distances[0] <= distances[1] else 1
            if min(distances) <= CROSSING_SPLIT_INLIER_PX + 4.0:
                sides[side].append((min(distances), index))
        # 只拆"每条线的两个端点"都能对上的交叉；单线拐弯加邻近端点会被拒绝。
        if min(len(side) for side in sides) < 2:
            kept.append(mask)
            continue
        for half, side in zip(halves, sides):
            for _, index in sorted(side)[:2]:
                forced[index] = len(kept)
            split_indices.add(len(kept))
            kept.append(half)
    return kept, forced, split_indices


def pair_by_masks_evidence(endpoints, masks, width, height, radius,
                           capacity=2, align_weight=2.0):
    """带容量的端点→掩膜归属 + 组内按连线贴合度选对。

    对应审计结论：漏配里 74% 是归属/选择错误（端点被交叉线抢走、同掩膜挤进
    三个端点），不是掩膜缺失。
    """
    groups, unassigned = assign_endpoints(
        endpoints, masks, width, height, radius, capacity, align_weight,
    )
    return _select_pairs_by_path(endpoints, groups, masks, capacity, unassigned)


def exit_directions(endpoints):
    """就地补 dir：壳体中心 → 可见出口的单位向量。

    优先用投影出口 exit_u/exit_v（detect_endpoints / project_endpoint 的产物），
    没有时退回原始关键点 point。两者与壳体中心共线，方向一致。
    """
    for endpoint in endpoints:
        x0, y0, x1, y1 = endpoint["box"]
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if endpoint.get("exit_u") is not None:
            ex, ey = float(endpoint["exit_u"]), float(endpoint["exit_v"])
        elif endpoint.get("point") is not None:
            ex, ey = float(endpoint["point"][0]), float(endpoint["point"][1])
        else:
            continue
        dx, dy = ex - cx, ey - cy
        norm = (dx * dx + dy * dy) ** 0.5
        if norm > 0:
            endpoint["dir"] = (dx / norm, dy / norm)


def pair_endpoints(endpoints, masks, width, height, radius=25.0, *, pair_mode="evidence",
                   capacity=2, align_weight=4.0, stitch_gap=0.0, stitch_angle=30.0):
    """评测、可视化与 GUI 共用的配对分派，返回 (pairs, unassigned)。

    evidence = 带容量归属 + 组内连线贴合选对（val 验证的最优配置）；
    nearest = 最近掩膜归属，stitch_gap>0 时先按几何连续性缝合有端点的片段。
    新入口一律调这里，不要再手写方向计算或分派分支。
    """
    if pair_mode == "evidence":
        exit_directions(endpoints)
        return pair_by_masks_evidence(
            endpoints, masks, width, height, radius, capacity, align_weight,
        )
    if stitch_gap > 0:
        return pair_by_masks_stitched(
            endpoints, masks, width, height, radius, stitch_gap, stitch_angle,
        )
    return pair_by_masks(endpoints, masks, width, height, radius)


def hole_pairs(pairs, endpoints, hole_ids):
    """把端点对映射成无序孔号对集合；孔号缺失或同孔的对丢弃。"""
    index_of = {id(item): index for index, item in enumerate(endpoints)}
    pred = set()
    for first, second in pairs:
        holes = frozenset(hole_ids[index_of[id(item)]] for item in (first, second))
        if len(holes) == 2 and None not in holes:
            pred.add(holes)
    return pred


def mask_array(result, width, height, *, native=False):
    """把轮廓还原成二值掩膜，或读取 retina_masks 生成的原图掩膜。"""
    if result.masks is None:
        return []
    if native:
        masks = result.masks.data.cpu().numpy()
        if masks.shape[1:] != (height, width):
            raise ValueError("原图二值掩膜尺寸与推理图不一致")
        return list(masks > 0)
    masks = []
    polygons = getattr(result.masks, "xy", None)
    if polygons is not None:
        for polygon in polygons:
            points = np.round(np.asarray(polygon)).astype(np.int32)
            if len(points) < 3:
                continue
            canvas = np.zeros((height, width), np.uint8)
            cv2.fillPoly(canvas, [points], 1)
            masks.append(canvas.astype(bool))
        return masks
    for data in result.masks.data.cpu().numpy():
        mask = cv2.resize(data, (width, height), interpolation=cv2.INTER_NEAREST)
        masks.append(mask > 0.5)
    return masks
