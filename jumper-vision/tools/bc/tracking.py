"""Closed-loop wire tracking from RGB pixels, detected endpoints, and a BC policy."""

from __future__ import annotations

import math
import os
from collections import Counter, deque
from dataclasses import dataclass, replace
from time import perf_counter

import cv2
import numpy as np
import torch

from .colors import rgb_chroma
from .geometry import (CROP_SIZE, crop_matrix, direction_bin, direction_vector, hint_map,
                       rotate_image, rotate_region, transform_points)
from .jump_refinement import landing_candidates, mask_has_gap, mask_supports
from .mbest_branch import SCORE_WEIGHT, branch_bonus
from .model import RecurrentTracePolicy, TracePolicy

STEP_PX = 8.0
# 起步探针默认用更密的 16 方向 + 4px 小步 + 颜色连续性打分；环境变量保留给 A/B。
PROBE_COUNT = int(os.environ.get("BC_PROBE_COUNT", "16"))
PROBE_STEP = float(os.environ.get("BC_PROBE_STEP", "4"))
PROBE_STEPS = int(os.environ.get("BC_PROBE_STEPS", str(max(6, int(round(48.0 / PROBE_STEP))))))
START_COLOR = os.environ.get("BC_START_COLOR", "1") == "1"
COLOR_WEIGHT = float(os.environ.get("BC_COLOR_WEIGHT", "2.0"))
# 新开关只走 CLI/ControllerParams，不再新增 BC_* 环境变量。
COLOR_GATE_CHROMA = 0.0
IDENTITY_BRIDGE = False
IDENTITY_BRIDGE_PX = 32.0
# 训练标签用真实中心线切向推进；控制器默认保留 0.7/0.3 低通。
# test 消融：0.0/0.2/0.5 的 F1 分别为 0.371/0.519/0.594，均低于 0.3 的 0.617。
# 去掉平滑需要先用控制器一致的 DAgger 重训，不能直接改默认值。
HEADING_SMOOTH = float(os.environ.get("BC_HEADING_SMOOTH", "0.3"))
# terminate 只在附近确有候选出口时生效；当前 checkpoint 上默认关闭，
# 因为无条件续追会把本该结束的轨迹拖到 step_limit，降低单阈值 F1。
TERMINATE_GUARD = os.environ.get("BC_TERMINATE_GUARD", "0") == "1"
DEFAULT_HYPOTHESES = 2
PROBE_RESCUE_LIMIT = 4
PROBE_RESCUE_DISTANCE = 12.0
BRANCH_LOOKAHEAD_STEPS = 4
BRANCH_LOOKAHEAD_LIMIT = 4
BRANCH_LOOKAHEAD_COOLDOWN = 10


@dataclass(frozen=True)
class ControllerParams:
    """单次追踪的控制器开关；None 字段回落到模块级默认（CLI/BC_* 历史兼容）。

    GUI 等并发调用方各自传一份，不再改模块全局，避免请求之间互相影响。
    """
    heading_smooth: float | None = None
    terminate_guard: bool | None = None
    probe_count: int | None = None
    probe_step: float | None = None
    probe_steps: int | None = None
    probe_coarse_steps: int | None = None
    probe_shortlist: int | None = None
    start_color: bool | None = None
    color_weight: float | None = None
    probe_axis: bool = False
    color_gate_chroma: float | None = None
    # 三道默认关闭的证据门控：跳跃落点须在目标线掩膜上、单出口也做到达方向门控、
    # 双向路径不一致时丢弃较差方向。
    jump_guard: bool | None = None
    jump_occlusion_only: bool | None = None
    identity_bridge: bool | None = None
    identity_bridge_px: float | None = None
    arrival_gate_single: bool | None = None
    arrival_identity_px: float | None = None
    pair_path_check: bool | None = None
    branch_junctions: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    mbest_wide_gate: bool = False
    walk_residual: bool = False
    path_steps: int = 0
    # jump 动作单步最大长度（px）。训练标签可能长于部署可执行范围，默认截断到 64。
    jump_max_px: float = 64.0
    # 路径模式：除末 waypoint 外，对 1..path_steps-1 的中间 waypoint 也做到达检查。
    # 轨迹几何与落点不变（仍每前向落一个点），只有停止判定加密。
    arrival_check_all_waypoints: bool = False
    # Hybrid-N：一次前向落 N 个点。第 1 点由动作头决定，第 2..N 点取路径头
    # waypoint[1..N-1] 的绝对落点；jump 仍走动作头模式的跳跃机制。
    hybrid_steps: int = 0
    # Hybrid 的朝向在前向末按净位移更新一次（与一次前向一次决策同频，是默认口径）。
    # 置 False 是消融：每个落点各更新一次朝向，一个前向更新 N 次。
    hybrid_heading_once: bool = True
    # Hybrid：只在组的最后一个落点判到达（与 WP-3 同频），前面两点只落点不停。
    hybrid_arrival_final_only: bool = False
    # None = 按模式默认：动作头模式两者开启，路径头模式两者关闭。
    jump: bool | None = None
    terminate: bool | None = None
    # 只覆盖探针阶段的 terminate；None 表示沿用 terminate。续追仍由 terminate 控制。
    probe_terminate: bool | None = None

    def resolve(self) -> "ControllerParams":
        values = ControllerParams(
            heading_smooth=(HEADING_SMOOTH if self.heading_smooth is None
                            else float(self.heading_smooth)),
            terminate_guard=(TERMINATE_GUARD if self.terminate_guard is None
                             else bool(self.terminate_guard)),
            probe_count=PROBE_COUNT if self.probe_count is None else int(self.probe_count),
            probe_step=PROBE_STEP if self.probe_step is None else float(self.probe_step),
            probe_steps=PROBE_STEPS if self.probe_steps is None else int(self.probe_steps),
            probe_coarse_steps=(0 if self.probe_coarse_steps is None
                                else int(self.probe_coarse_steps)),
            probe_shortlist=(0 if self.probe_shortlist is None
                             else int(self.probe_shortlist)),
            start_color=START_COLOR if self.start_color is None else bool(self.start_color),
            color_weight=COLOR_WEIGHT if self.color_weight is None else float(self.color_weight),
            probe_axis=self.probe_axis,
            color_gate_chroma=(COLOR_GATE_CHROMA if self.color_gate_chroma is None
                               else float(self.color_gate_chroma)),
            jump_guard=False if self.jump_guard is None else bool(self.jump_guard),
            jump_occlusion_only=(False if self.jump_occlusion_only is None
                                 else bool(self.jump_occlusion_only)),
            identity_bridge=(IDENTITY_BRIDGE if self.identity_bridge is None
                             else bool(self.identity_bridge)),
            identity_bridge_px=(IDENTITY_BRIDGE_PX if self.identity_bridge_px is None
                                else float(self.identity_bridge_px)),
            arrival_gate_single=(False if self.arrival_gate_single is None
                                 else bool(self.arrival_gate_single)),
            arrival_identity_px=(0.0 if self.arrival_identity_px is None
                                 else float(self.arrival_identity_px)),
            pair_path_check=False if self.pair_path_check is None else bool(self.pair_path_check),
            branch_junctions=self.branch_junctions,
            mbest_wide_gate=self.mbest_wide_gate,
            walk_residual=self.walk_residual,
            path_steps=int(self.path_steps),
            jump_max_px=float(self.jump_max_px),
            arrival_check_all_waypoints=bool(self.arrival_check_all_waypoints),
            hybrid_steps=int(self.hybrid_steps),
            hybrid_heading_once=bool(self.hybrid_heading_once),
            hybrid_arrival_final_only=bool(self.hybrid_arrival_final_only),
            jump=None if self.jump is None else bool(self.jump),
            terminate=None if self.terminate is None else bool(self.terminate),
            probe_terminate=(None if self.probe_terminate is None
                             else bool(self.probe_terminate)),
        )
        if not 0.0 <= values.heading_smooth <= 1.0:
            raise ValueError("heading_smooth 必须介于 0 和 1")
        if not 1 <= values.probe_count <= 64:
            raise ValueError("probe_count 必须介于 1 和 64")
        if values.probe_step <= 0:
            raise ValueError("probe_step 必须为正")
        if values.probe_steps < 1:
            raise ValueError("probe_steps 至少为 1")
        if (values.probe_coarse_steps == 0) != (values.probe_shortlist == 0):
            raise ValueError("probe_coarse_steps 与 probe_shortlist 必须同时启用")
        if values.probe_coarse_steps:
            if not 1 <= values.probe_coarse_steps < values.probe_steps:
                raise ValueError("probe_coarse_steps 必须介于 1 和 probe_steps-1")
            if not 2 <= values.probe_shortlist <= values.probe_count + 1:
                raise ValueError("probe_shortlist 必须介于 2 和 probe_count+1")
        if values.color_weight < 0:
            raise ValueError("color_weight 不能为负")
        if not 0.0 <= values.color_gate_chroma <= 1.0:
            raise ValueError("color_gate_chroma 必须介于 0 和 1")
        if values.identity_bridge_px < 1.0 or values.identity_bridge_px > 64.0:
            raise ValueError("identity_bridge_px 必须介于 1 和 64")
        if not 0.0 <= values.arrival_identity_px <= 32.0:
            raise ValueError("arrival_identity_px 必须介于 0 和 32")
        if values.path_steps < 0:
            raise ValueError("path_steps 不能为负")
        if not 1.0 <= values.jump_max_px <= 512.0:
            raise ValueError("jump_max_px 必须介于 1 和 512")
        if values.hybrid_steps < 0:
            raise ValueError("hybrid_steps 不能为负")
        if values.hybrid_steps and values.path_steps:
            raise ValueError("hybrid_steps 与 path_steps 不能同时启用")
        return values


def _unit(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 1e-6 else np.array([1.0, 0.0])


def _state(image: np.ndarray, position: np.ndarray, heading: np.ndarray,
           path: list[np.ndarray], candidates: list[tuple[float, float]],
           size: int, identity: np.ndarray | None = None) -> np.ndarray:
    """用 RGB 图像构建策略状态；identity 为目标线全图掩膜（oracle/seg 线身份）。"""
    matrix = crop_matrix(position, heading, size)
    rgb = rotate_image(image, matrix, size).astype(np.float32) / 255.0
    rgb = np.transpose(rgb, (2, 0, 1))
    canvas = np.zeros((size, size), dtype=np.uint8)
    points = transform_points(path, matrix)
    if len(points) >= 2:
        cv2.polylines(canvas, [np.round(points).astype(np.int32)], False, 1, 3, lineType=cv2.LINE_8)
    hint = hint_map(candidates, matrix, size)
    channels = [rgb, canvas[None].astype(np.float32), hint[None]]
    if identity is not None:
        # Nearest-neighbor sampling commutes with the dtype conversion and scaling.
        mask = rotate_region(identity if identity.dtype == np.uint8 else identity.astype(np.float32),
                             matrix, size).astype(np.float32, copy=False)
        if identity.dtype == np.uint8:
            mask = mask / 255.0
        channels.append(mask[None])
    return np.concatenate(channels, axis=0)


def _action_embedding(model, tensor: torch.Tensor,
                      embedding: torch.Tensor | None = None) -> torch.Tensor:
    """动作/gap 头的特征来源；存在 action_encoder 时用独立的原始 encoder。"""
    encoder = getattr(model, "action_encoder", None)
    if encoder is not None:
        return encoder.encode(tensor)
    return model.encode(tensor) if embedding is None else embedding


def _action_output(model, tensor: torch.Tensor,
                   embedding: torch.Tensor | None = None):
    """动作/gap 输出；action_policy 存在时整条动作分支（encoder+头）都用它。"""
    policy = getattr(model, "action_policy", None)
    if policy is not None:
        return policy(tensor)
    encoder = getattr(model, "action_encoder", None)
    if encoder is not None:
        return model.predict(encoder.encode(tensor))
    # 轻量测试桩只实现 __call__；无覆盖时保持原调用方式。
    return model(tensor) if embedding is None else model.predict(embedding)


def _act(model: TracePolicy, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(batch).to(next(model.parameters()).device)
    with torch.no_grad():
        logits, gap = _action_output(model, tensor)
    probabilities = torch.softmax(logits.float(), 1).cpu().numpy()
    return probabilities, gap.float().cpu().numpy() * CROP_SIZE


@torch.no_grad()
def _act_with_walk_residual(model: TracePolicy, batch: np.ndarray, bins: int):
    tensor = torch.from_numpy(batch).to(next(model.parameters()).device)
    embedding = _action_embedding(model, tensor)
    logits, gap = model.predict(embedding)
    sin, cos = model.walk_residual(embedding).float().unbind(dim=1)
    angle = torch.atan2(sin, cos).clamp(-math.pi / bins, math.pi / bins)
    return (logits.float().softmax(1).cpu().numpy(), gap.float().cpu().numpy() * CROP_SIZE,
            angle.cpu().numpy())


def _act_with_path_head(model, path_head, batch):
    """动作头概率只用于打分；路径头给出本次要走的 waypoint。"""
    tensor = torch.from_numpy(batch).to(next(model.parameters()).device)
    with torch.no_grad():
        embedding = model.encode(tensor)
        path_policy = getattr(model, "path_policy", None)
        if path_policy is None:
            prediction = path_head(embedding)
        else:
            prediction = path_policy.path_head(path_policy.encode(tensor))
        logits, gap = _action_output(model, tensor, embedding)
    return (logits.float().softmax(1).cpu().numpy(), gap.float().cpu().numpy() * CROP_SIZE,
            prediction.float().cpu().numpy())


def _full_q_batch(model, batch, recent):
    # A revisit can have exactly the same raster state, notably on a 180-degree
    # oscillation. Memoize two whole batches without changing transitions or limits.
    for previous, output in recent:
        if np.array_equal(batch, previous):
            return output
    device = next(model.continuation_q.parameters()).device
    tensor = torch.from_numpy(batch).to(device)
    if getattr(model, "shared_q_encoder", False) and recent.maxlen:
        # The frozen ablation stores an identical encoder in both networks.
        with torch.no_grad():
            embedding = model.encode(tensor)
            logits, gap = model.predict(embedding)
            actions = model.continuation_q.action(embedding).argmax(1).cpu().numpy()
        probabilities = torch.softmax(logits.float(), 1).cpu().numpy()
        gaps = gap.float().cpu().numpy() * CROP_SIZE
    else:
        probabilities, gaps = _act(model, batch)
        with torch.no_grad():
            actions = model.continuation_q(tensor).argmax(1).cpu().numpy()
    result = probabilities, gaps, actions
    recent.append((batch, result))
    return result


def _ranked_batch(model, batch, tracks, selector=None):
    from .rl_policy import features, greedy_ranks, ranked_actions

    device = next(model.parameters()).device
    with torch.no_grad():
        embedding = model.encode(torch.from_numpy(batch).to(device))
        logits, gap = model.predict(embedding)
        probabilities = logits.float().softmax(1).cpu().numpy()
        gaps = gap.float().cpu().numpy() * CROP_SIZE
        order, legal = ranked_actions(probabilities)
        if selector is None:
            ranks = np.zeros(len(tracks), dtype=np.int64)
            ambiguous = legal[:, 1]
            if ambiguous.any():
                rows = np.flatnonzero(ambiguous)
                observation = features(embedding[rows.tolist()].float().cpu().numpy(),
                                       probabilities[rows], gaps[rows], [tracks[i] for i in rows])
                values = model.recovery_q(torch.from_numpy(observation).to(device)).cpu().numpy()
                ranks[rows] = greedy_ranks(values, legal[rows])
        else:
            observation = features(embedding.float().cpu().numpy(), probabilities, gaps, tracks)
            ranks = selector(observation, legal)
    return probabilities, gaps, order[np.arange(len(tracks)), ranks]


def _advance(position: np.ndarray, heading: np.ndarray, action: int, gap: float,
             bins: int, step_px: float = STEP_PX,
             params: "ControllerParams | None" = None, *,
             walk_residual: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    settings = (params or ControllerParams()).resolve()
    if action == bins:
        length = float(np.clip(gap, step_px, settings.jump_max_px))
        return position + heading * length, heading
    vector = direction_vector(action, heading, bins, walk_residual)
    smooth = settings.heading_smooth
    blended = smooth * heading + (1.0 - smooth) * vector
    return position + vector * step_px, _unit(blended)


def _near_exits(position, exits, exclude, radius, axes=None, motion=(), min_cos=0.0,
                gate_single: bool = False):
    distances = np.linalg.norm(exits - position, axis=1)
    nearby = [(float(distances[i]), int(i)) for i in np.flatnonzero(distances <= radius)
              if i not in exclude]
    if axes is None or not nearby:
        return nearby, False
    # 默认只在多个出口同时在半径内、存在归属歧义时才要求方向一致，避免把正常到达判掉；
    # gate_single 打开后单出口也做同样的门控（默认关闭，用于实拍背面绕入等假到达）。
    if len(nearby) <= 1 and not gate_single:
        return nearby, False
    approach = np.sum(motion, axis=0) if motion else np.zeros(2)
    speed = np.linalg.norm(approach)
    accepted = [(distance, i) for distance, i in nearby
                if np.linalg.norm(axes[i]) < 1.0
                or (speed > 1e-6 and approach @ _unit(axes[i]) >= min_cos * speed)]
    return accepted, len(accepted) < len(nearby)


def _identity_supported(identity: np.ndarray, point, radius: float) -> bool:
    """候选出口周围 radius 像素内是否有本次追击线的身份掩膜。"""
    height, width = identity.shape[:2]
    x, y = float(point[0]), float(point[1])
    x0 = max(0, int(math.floor(x - radius)))
    x1 = min(width, int(math.ceil(x + radius)) + 1)
    y0 = max(0, int(math.floor(y - radius)))
    y1 = min(height, int(math.ceil(y + radius)) + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    window = identity[y0:y1, x0:x1]
    if not window.any():
        return False
    ys, xs = np.nonzero(window)
    dx = xs + x0 - x
    dy = ys + y0 - y
    return bool(np.any(dx * dx + dy * dy <= radius * radius))


def _filter_identity_arrivals(nearby, exits, identity, radius: float):
    """丢弃落点不在本线身份掩膜上的候选出口，返回 (保留, 是否过滤掉过)。

    身份未知（零掩膜/None）的轨迹不设门控，保持旧行为。
    """
    if identity is None or radius <= 0 or not nearby:
        return nearby, False
    mask = np.asarray(identity)
    if not mask.any():
        return nearby, False
    kept = [(distance, index) for distance, index in nearby
            if _identity_supported(mask, exits[index], radius)]
    return kept, len(kept) < len(nearby)


def _branch_alternative(probabilities: np.ndarray, action: int, bins: int) -> int | None:
    """找一个非相邻的转向动作，且策略对两者的概率差距不大。"""
    directions = np.arange(bins)
    angle = np.minimum(directions, bins - directions) * (360.0 / bins)
    distance = np.abs(directions - action)
    separation = np.minimum(distance, bins - distance) * (360.0 / bins)
    options = directions[(angle <= 112.5) & (separation >= 45.0) & (separation <= 135.0)]
    if not len(options):
        return None
    alternative = int(options[probabilities[options].argmax()])
    return alternative if probabilities[alternative] >= 0.40 * probabilities[action] else None


def _trace_rgb(image: np.ndarray, positions: list[np.ndarray]) -> np.ndarray:
    xy = np.round(positions).astype(np.intp)
    x = np.clip(xy[:, 0], 0, image.shape[1] - 1)
    y = np.clip(xy[:, 1], 0, image.shape[0] - 1)
    return image[y, x].astype(np.float32) / 255.0


def _trace_colors(image: np.ndarray, positions: list[np.ndarray]) -> np.ndarray:
    rgb = _trace_rgb(image, positions)
    # 压低明暗权重，减轻阴影变化对护套色比较的影响。
    return rgb - 0.75 * rgb.mean(axis=1, keepdims=True)


def _effective_color_weight(image: np.ndarray, positions: list[np.ndarray],
                            weight: float, gate_chroma: float) -> float:
    """低彩度护套没有可靠色差信息时把颜色项静音；gate_chroma<=0 保持旧行为。"""
    if weight <= 0 or gate_chroma <= 0 or not positions:
        return weight
    chroma = float(np.median(rgb_chroma(_trace_rgb(image, positions))))
    return 0.0 if chroma < gate_chroma else weight


def _bridge_landing(identity: np.ndarray, departure: np.ndarray, heading: np.ndarray,
                    nominal: np.ndarray, min_step: float,
                    max_px: float) -> tuple[np.ndarray, np.ndarray] | None:
    """沿当前朝向跨过身份掩膜缺口，返回缺口另一侧的第一个支撑点。

    只在名义落点确实落在缺口里时启用；搜索从缺口起点之后开始，避免把落点
    提前到缺口前的连续线段上。
    """
    if identity is None or not np.asarray(identity).any():
        return None
    if mask_supports(identity, nominal, heading):
        return None
    distance = float(np.linalg.norm(np.asarray(nominal, dtype=np.float32) - departure))
    if distance < min_step:
        return None
    distances = np.arange(min_step, max_px + 0.5, 1.0, dtype=np.float32)
    if len(distances) == 0:
        return None
    points = departure + distances[:, None] * heading
    pixels = np.rint(points).astype(np.intp)
    height, width = identity.shape
    x, y = pixels.T
    inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    supported = np.zeros(len(distances), dtype=bool)
    supported[inside] = np.asarray(identity)[y[inside], x[inside]] > 0
    before = distances <= distance + 1e-6
    gap = np.flatnonzero(before & ~supported)
    if len(gap) == 0:
        return None
    for index in range(int(gap[0]) + 1, len(distances)):
        if supported[index] and mask_supports(identity, points[index], heading):
            return points[index].astype(np.float32), heading
    return None


def _choose_branch_action(model: TracePolicy, image: np.ndarray, track: dict,
                          probabilities: np.ndarray, primary: int, alternative: int,
                          candidates: list[tuple[float, float]], bins: int, exits: np.ndarray,
                          size: int, arrival: float, exclude: frozenset[int],
                          arrival_axes: np.ndarray | None, min_arrival_cos: float,
                          params: "ControllerParams | None" = None, *,
                          walk_residual: float = 0.0) -> int:
    settings = (params or ControllerParams()).resolve()
    path = track["path"]
    recent_heading = _unit(path[-1] - path[-4])
    jacket_positions = path[-6:-1]
    jacket = np.median(_trace_colors(image, jacket_positions), axis=0)
    color_weight = _effective_color_weight(image, jacket_positions, 2.0,
                                           settings.color_gate_chroma)
    seeds = []
    for action in (primary, alternative):
        position, heading = _advance(track["position"], track["heading"], action, STEP_PX,
                                     bins, params=settings, walk_residual=walk_residual)
        seeds.append({"position": position, "heading": heading, "path": path + [position],
                      "score": float(np.log(probabilities[action] + 1e-9)), "steps": 1,
                      "identity": track.get("identity"),
                      "motion": [*track.get("motion", ())[-2:], position - track["position"]]})
    branches = trace(model, image, seeds, candidates, bins, exits, size=size, arrival=arrival,
                     max_steps=BRANCH_LOOKAHEAD_STEPS - 1, exclude=exclude,
                     arrival_axes=arrival_axes, min_arrival_cos=min_arrival_cos, params=settings)

    scores = []
    for result in branches:
        forward = result["path"][len(path):]
        motion = np.diff(np.asarray([path[-1], *forward]), axis=0)
        unit_motion = motion / np.maximum(np.linalg.norm(motion, axis=1, keepdims=True), 1e-6)
        continuity = float(recent_heading @ unit_motion[0])
        if len(unit_motion) > 1:
            bends = np.sum(unit_motion[1:] * unit_motion[:-1], axis=1)
            continuity = (continuity + float(bends.mean())) * 0.5
        color_error = float(np.abs(_trace_colors(image, forward) - jacket).mean())
        finished_early = result["done"] and result["partner"] is None
        scores.append(result["score"] / result["steps"] + 0.45 * continuity
                      - color_weight * color_error - 0.75 * finished_early)
    original = alternative if scores[1] > scores[0] + 0.08 else primary
    if settings.branch_junctions is not None:
        evidence = branch_bonus(settings.branch_junctions, path,
                                [result["path"][len(path):] for result in branches],
                                wide=settings.mbest_wide_gate)
        if evidence is not None:
            winner, center = evidence
            scores[winner] += SCORE_WEIGHT
            chosen = alternative if scores[1] > scores[0] + 0.08 else primary
            track["mbest_branch_events"].append({
                "step": track["steps"], "center": center.tolist(), "position": path[-1].tolist(),
                "previous": original, "chosen": chosen,
            })
            return chosen
    return original


def _reverse_confirm(model: TracePolicy, image: np.ndarray, departure: np.ndarray,
                     proposals: list[tuple[np.ndarray, np.ndarray]],
                     candidates: list[tuple[float, float]], bins: int, size: int,
                     step_px: float, identity: np.ndarray,
                     params: "ControllerParams | None" = None
                     ) -> tuple[np.ndarray, np.ndarray] | None:
    """Try two backward-facing steps and check that they retrace the jump axis."""
    seeds = [(target, -direction) for target, direction in proposals]
    trials = trace(model, image, seeds, candidates, bins, departure[None], size=size,
                   arrival=6.0, max_steps=2, audit=True, step_px=step_px, identity=identity,
                   params=params)
    for (target, direction), trial in zip(proposals, trials):
        displacement = target - trial["position"]
        progress = float(displacement @ direction)
        lateral = np.linalg.norm(displacement - progress * direction)
        if trial["partner"] == 0 or (trial["stop"] == "step_limit" and lateral <= 6.0
                                    and step_px <= progress <= np.linalg.norm(target - departure)):
            return target, direction
    return None


def _step_with_path_head(trace, prediction, path_steps, bins, size, settings, probabilities,
                         exits, exclude, arrival, arrival_axes, min_arrival_cos,
                         audit, width, height, gap=None, step_px=STEP_PX):
    """落到路径头的第 path_steps 个 waypoint；动作头概率只用于给这一步打分。

    gap 不为 None 时改按动作头的 jump 落点走一步：沿当前朝向跳，长度取自 gap 回归头，
    朝向不变、运动缓冲区清空（与动作头模式的 jump 一致）。
    """
    step = min(path_steps, prediction.shape[0]) - 1
    previous = trace["position"]
    if gap is not None:
        action = bins
        target, heading = _advance(previous, trace["heading"], bins, gap, bins,
                                   step_px, params=settings)
    else:
        matrix = crop_matrix(previous, trace["heading"], size)
        inverse = cv2.invertAffineTransform(matrix)
        crop_point = prediction[step] * (size / 2.0) + size / 2.0
        target = inverse[:, :2] @ crop_point + inverse[:, 2]
        if settings.arrival_check_all_waypoints and step > 0:
            # 落点仍是末 waypoint，只在组内每个中间 waypoint 处补一次到达判定：
            # 命中就把该点作为轨迹终点停下，几何、步数与朝向更新口径不变。
            anchor = np.asarray(previous, dtype=np.float32)
            tail = list(trace.get("motion", ()))
            for inner in range(step):
                crop_inner = prediction[inner] * (size / 2.0) + size / 2.0
                probe = np.asarray(inverse[:, :2] @ crop_inner + inverse[:, 2], dtype=np.float32)
                vector_inner = probe - anchor
                length_inner = float(np.linalg.norm(vector_inner))
                if length_inner <= 1e-6:
                    continue
                tail = (tail + [vector_inner])[-3:]
                passed, rejected_after = _near_exits(
                    probe, exits, exclude, arrival, arrival_axes, tail, min_arrival_cos,
                    gate_single=settings.arrival_gate_single)
                passed, identity_blocked = _filter_identity_arrivals(
                    passed, exits, trace["identity"], settings.arrival_identity_px)
                if identity_blocked:
                    rejected_after = True
                if audit and rejected_after:
                    trace["rejected_steps"] += 1
                if not passed:
                    anchor = probe
                    continue
                action_inner = direction_bin(vector_inner / length_inner, trace["heading"], bins)
                score_inner = float(np.log(probabilities[action_inner] + 1e-9))
                trace["score"] += score_inner
                trace["steps"] += 1
                if audit:
                    trace["actions"].append(action_inner)
                    trace["headings"].append(trace["heading"].tolist())
                    trace["step_scores"].append(score_inner)
                    trace["stop"] = "arrival"
                distance, partner = min(passed)
                trace.update(done=True, partner=int(partner), distance=float(distance),
                             position=probe)
                trace["path"].append(trace["position"].copy())
                return
        vector = target - previous
        length = float(np.linalg.norm(vector))
        direction = vector / length if length > 1e-6 else trace["heading"]
        action = direction_bin(direction, trace["heading"], bins)
        heading = _unit(settings.heading_smooth * trace["heading"]
                        + (1.0 - settings.heading_smooth) * direction)
    step_score = float(np.log(probabilities[action] + 1e-9))
    trace["score"] += step_score
    trace["steps"] += 1
    if audit:
        trace["actions"].append(action)
        trace["headings"].append(trace["heading"].tolist())
        trace["step_scores"].append(step_score)
    trace["position"] = np.asarray(target, dtype=np.float32)
    trace["heading"] = heading
    trace["path"].append(trace["position"].copy())
    if arrival_axes is not None:
        motion = trace["motion"]
        if gap is not None:
            motion.clear()
        else:
            motion.append(trace["position"] - previous)
            del motion[:-3]
    passed, rejected_after = _near_exits(trace["position"], exits, exclude, arrival,
                                         arrival_axes, trace.get("motion", ()), min_arrival_cos,
                                         gate_single=settings.arrival_gate_single)
    passed, identity_blocked = _filter_identity_arrivals(
        passed, exits, trace["identity"], settings.arrival_identity_px)
    if identity_blocked:
        rejected_after = True
    if audit and rejected_after:
        trace["rejected_steps"] += 1
    if passed:
        distance, partner = min(passed)
        trace.update(done=True, partner=int(partner), distance=float(distance))
        if audit:
            trace["stop"] = "arrival"
        return
    if not (0 <= trace["position"][0] < width and 0 <= trace["position"][1] < height):
        trace["done"] = True
        if audit:
            trace["stop"] = "out_of_frame"


def _step_hybrid(trace, action, prediction, hybrid_steps, bins, size, settings, probabilities,
                 exits, exclude, arrival, arrival_axes, min_arrival_cos,
                 audit, width, height, max_steps, step_px=STEP_PX):
    """Hybrid-N：一次前向落 N 个点，全部来自同一份预测，不重新前向。

    第 1 点按动作头的方向桶走一步（与动作头模式同一条推进规则）；第 2..N 点取路径头
    waypoint[1..N-1] 在这次前向的 crop 坐标系下的绝对落点。三个点各自做几何到达与出画
    检测，任一落点命中即停止——路径模式一步跨 24px 会越过出口，这里逐点判定。
    步数按落点计，与动作头模式同口径；达到 max_steps 即按 step_limit 停下。

    朝向默认在前向末按净位移更新一次（hybrid_heading_once=True），与"一次前向一次决策"
    同频；置 False 是消融，改为每个落点各更新一次朝向。
    """
    matrix = crop_matrix(trace["position"], trace["heading"], size)
    inverse = cv2.invertAffineTransform(matrix)
    horizon = prediction.shape[0]
    start = np.asarray(trace["position"], dtype=np.float32)
    start_heading = trace["heading"]
    for index in range(hybrid_steps):
        if trace["steps"] >= max_steps:
            trace["done"] = True
            if audit:
                trace["stop"] = "step_limit"
            return
        origin = trace["position"]
        if index == 0:
            target, heading = _advance(origin, trace["heading"], action, 0.0, bins,
                                       step_px, params=settings)
            scored = action
        else:
            step = min(index, horizon - 1)
            crop_point = prediction[step] * (size / 2.0) + size / 2.0
            target = inverse[:, :2] @ crop_point + inverse[:, 2]
            vector = np.asarray(target, dtype=np.float32) - origin
            length = float(np.linalg.norm(vector))
            direction = vector / length if length > 1e-6 else trace["heading"]
            scored = direction_bin(direction, trace["heading"], bins)
            heading = _unit(settings.heading_smooth * trace["heading"]
                            + (1.0 - settings.heading_smooth) * direction)
        step_score = float(np.log(probabilities[scored] + 1e-9))
        trace["score"] += step_score
        trace["steps"] += 1
        if audit:
            trace["actions"].append(scored)
            trace["headings"].append(trace["heading"].tolist())
            trace["step_scores"].append(step_score)
        trace["position"] = np.asarray(target, dtype=np.float32)
        if not settings.hybrid_heading_once:
            trace["heading"] = heading
        trace["path"].append(trace["position"].copy())
        if arrival_axes is not None:
            motion = trace["motion"]
            motion.append(trace["position"] - origin)
            del motion[:-3]
        if settings.hybrid_arrival_final_only and index < hybrid_steps - 1:
            # 到达只判组末落点：保留三点落点，但停止判定与 WP-3 同频（每 24px 一次）。
            passed = []
        else:
            passed, rejected_after = _near_exits(
                trace["position"], exits, exclude, arrival, arrival_axes,
                trace.get("motion", ()), min_arrival_cos,
                gate_single=settings.arrival_gate_single)
            passed, identity_blocked = _filter_identity_arrivals(
                passed, exits, trace["identity"], settings.arrival_identity_px)
            if identity_blocked:
                rejected_after = True
                if audit:
                    trace["arrival_identity_blocks"] = (
                        trace.get("arrival_identity_blocks", 0) + 1)
            if audit and rejected_after:
                trace["rejected_steps"] += 1
        if passed:
            distance, partner = min(passed)
            trace.update(done=True, partner=int(partner), distance=float(distance))
            if audit:
                trace["stop"] = "arrival"
            return
        if not (0 <= trace["position"][0] < width and 0 <= trace["position"][1] < height):
            trace["done"] = True
            if audit:
                trace["stop"] = "out_of_frame"
            return
    if settings.hybrid_heading_once:
        net = trace["position"] - start
        length = float(np.linalg.norm(net))
        if length > 1e-6:
            trace["heading"] = _unit(settings.heading_smooth * start_heading
                                     + (1.0 - settings.heading_smooth) * (net / length))


def trace(model: TracePolicy, image: np.ndarray,
          seeds: list[tuple[np.ndarray, np.ndarray] | dict],
          candidates: list[tuple[float, float]], bins: int, exits: np.ndarray,
          size: int = CROP_SIZE, arrival: float = 8.0, max_steps: int = 400,
          exclude: frozenset[int] = frozenset(), audit: bool = False,
          arrival_axes: np.ndarray | None = None, min_arrival_cos: float = 0.0,
          branch_lookahead: bool = False, step_px: float = STEP_PX,
          identity: np.ndarray | None = None,
          jump_refinement: str = "off", use_recovery_q: bool = False,
          action_selector=None, full_action_selector=None,
          params: "ControllerParams | None" = None, *,
          seed_contexts=None, path_steps: int = 0, hybrid_steps: int = 0) -> list[dict]:
    """并行推进多条轨迹。

    seed 可以是 (起点, 初始朝向)，也可以是上一段追踪的结果字典——后者从它的终点续接，
    位置、朝向、路径、累计分数和 GRU 记忆都会带过来。exclude 里的端点不算落点。
    identity 是本次追踪目标线的全图掩膜；seed 字典自带身份时以 seed 为准。
    jump_refinement 只提议修改 jump 落点，普通步和终止沿用策略输出。
    path_steps>0 时改由 model.path_head 决定落点：每次决策落到第 path_steps 个 waypoint，
    探针与打分仍用动作头概率。jump/terminate 由 ControllerParams.jump/terminate 控制：
    None 时动作头模式开启、路径头模式关闭；显式打开时仍由动作头的 argmax 触发。
    hybrid_steps>0 时一次前向落 N 个点：第 1 点按动作头方向桶走一步，第 2..N 点取路径头
    waypoint[1..N-1] 的绝对落点；jump 仍走动作头模式的跳跃机制（含落点修正与掩膜门控），
    默认开启；terminate 默认关闭，只靠几何到达与出画/步数上限结束。
    """
    settings = (params or ControllerParams()).resolve()
    hybrid_steps = int(hybrid_steps)
    if hybrid_steps and path_steps:
        raise ValueError("hybrid_steps 与 path_steps 不能同时启用")
    path_head = getattr(model, "path_head", None) if (path_steps or hybrid_steps) else None
    if (path_steps or hybrid_steps) and path_head is None:
        raise ValueError("路径头步进需要模型带 path_head（train bc --future-path 的检查点）")
    if path_head is not None and (settings.walk_residual or use_recovery_q
                                  or action_selector is not None
                                  or full_action_selector is not None):
        raise ValueError("路径头步进不能与桶内残差或 RL 动作选择同时启用")
    use_jump = (settings.jump if settings.jump is not None
                else (path_head is None or bool(settings.hybrid_steps)))
    use_terminate = (settings.terminate if settings.terminate is not None
                     else (path_head is None and not settings.hybrid_steps))
    height, width = image.shape[:2]
    contexts = seed_contexts if seed_contexts is not None else [(candidates, exclude)] * len(seeds)
    if len(contexts) != len(seeds):
        raise ValueError("each trace seed requires its own endpoint context")
    traces = []
    memories = []
    recurrent = isinstance(model, RecurrentTracePolicy)
    if settings.walk_residual and (
            not hasattr(model, "walk_residual") or recurrent or use_recovery_q
            or action_selector is not None or full_action_selector is not None):
        raise ValueError("桶内残差需要带残差头的 CNN BC，且不能与 RL 动作选择同时启用")
    online_q = use_recovery_q and hasattr(model, "continuation_q")
    recent_q_batches = deque(maxlen=2 if online_q and not model.training
                             and not model.continuation_q.training else 0)
    if branch_lookahead and recurrent:
        raise ValueError("交叉分支试探当前只支持 CNN 策略")
    if recurrent and (use_recovery_q or action_selector is not None or full_action_selector is not None):
        raise ValueError("动作重排序当前只支持 CNN 策略")
    for seed in seeds:
        if isinstance(seed, dict):
            traces.append({
                "position": np.array(seed["position"], dtype=np.float32),
                "heading": _unit(np.array(seed["heading"], dtype=np.float32)),
                "seed_heading": _unit(np.array(seed.get("seed_heading", seed["heading"]),
                                                dtype=np.float32)),
                "path": [np.asarray(point, dtype=np.float32) for point in seed["path"]],
                "score": float(seed["score"]), "steps": int(seed["steps"]),
                "done": False, "partner": None, "distance": math.inf,
                "identity": seed.get("identity", identity),
            })
            memories.append(seed.get("_memory"))
        else:
            position, heading = seed
            traces.append({
                "position": np.asarray(position, dtype=np.float32),
                "heading": _unit(np.asarray(heading, dtype=np.float32)),
                "seed_heading": _unit(np.asarray(heading, dtype=np.float32)),
                "path": [np.asarray(position, dtype=np.float32)],
                "score": 0.0, "steps": 0, "done": False, "partner": None, "distance": math.inf,
                "identity": identity,
            })
            memories.append(None)
        if audit:
            traces[-1].update(
                actions=list(seed.get("actions", [])) if isinstance(seed, dict) else [],
                headings=list(seed.get("headings", [])) if isinstance(seed, dict) else [],
                step_scores=list(seed.get("step_scores", [])) if isinstance(seed, dict) else [],
                stop="step_limit",
                rejected_steps=int(seed.get("rejected_steps", 0)) if isinstance(seed, dict) else 0,
            )
            if jump_refinement != "off":
                traces[-1]["jump_refinement"] = Counter()
        if arrival_axes is not None:
            traces[-1]["motion"] = (
                [np.asarray(item, dtype=np.float32) for item in seed.get("motion", [])]
                if isinstance(seed, dict) else []
            )
        if branch_lookahead:
            traces[-1].update(branch_checks=[], branch_changes=[])
            if settings.branch_junctions is not None:
                traces[-1]["mbest_branch_events"] = []
        if audit and use_recovery_q:
            traces[-1]["q_changed_steps"] = []
    memory = None
    # 续接时把各条轨迹的 GRU 隐状态拼回 (1, N, H)；没有任何历史就保持 None，
    # 与旧行为一致。jump 不单独清记忆：训练序列里的 jump 也是连续记忆。
    if recurrent and any(item is not None for item in memories):
        memory = torch.zeros(1, len(traces), model.gru.hidden_size,
                             device=next(model.parameters()).device)
        for index, item in enumerate(memories):
            if item is not None:
                memory[0, index] = item.to(memory.device)
    for step in range(max_steps):
        active = [index for index, trace in enumerate(traces) if not trace["done"]]
        if not active:
            break
        batch = np.stack([_state(image, traces[index]["position"], traces[index]["heading"],
                                 traces[index]["path"], contexts[index][0], size,
                                 identity=traces[index].get("identity")) for index in active])
        chosen_actions = None
        residuals = None
        path_predictions = None
        if recurrent:
            tensor = torch.from_numpy(batch).to(next(model.parameters()).device)
            with torch.no_grad():
                logits, gaps, updated = model.step(tensor, None if memory is None else memory[:, active])
                if memory is None:
                    memory = updated
                else:
                    memory[:, active] = updated
                probabilities = logits.float().softmax(1).cpu().numpy()
                gaps = gaps.float().cpu().numpy() * CROP_SIZE
        elif action_selector is not None or (use_recovery_q and hasattr(model, "recovery_q")):
            selector = None if action_selector is None else (
                lambda observation, legal: action_selector(active, observation, legal))
            probabilities, gaps, chosen_actions = _ranked_batch(
                model, batch, [traces[index] for index in active], selector)
        elif online_q and full_action_selector is None:
            probabilities, gaps, chosen_actions = _full_q_batch(model, batch, recent_q_batches)
        elif settings.walk_residual:
            probabilities, gaps, residuals = _act_with_walk_residual(model, batch, bins)
        elif path_head is not None:
            probabilities, gaps, path_predictions = _act_with_path_head(model, path_head, batch)
        else:
            probabilities, gaps = _act(model, batch)
            if full_action_selector is not None:
                chosen_actions = full_action_selector(active, batch)
        for row, index in enumerate(active):
            trace = traces[index]
            candidates, exclude = contexts[index]
            action = int(probabilities[row].argmax())
            walk_residual = float(residuals[row]) if residuals is not None else 0.0
            if chosen_actions is not None:
                chosen = int(chosen_actions[row])
                if use_recovery_q and audit and chosen != action:
                    trace["q_changed_steps"].append(trace["steps"])
                action = chosen
            if action == bins and not use_jump:
                # 消融：关掉 jump 时按方向桶里概率最高的一步继续走线。
                action = int(probabilities[row, :bins].argmax())
            elif action == bins + 1 and not use_terminate:
                action = int(probabilities[row, :bins].argmax())
            if hybrid_steps and path_predictions is not None and action < bins:
                # Hybrid：普通移动时一次前向落 N 个点；jump 落到下面的动作头跳跃分支。
                _step_hybrid(trace, action, path_predictions[row], hybrid_steps, bins, size,
                             settings, probabilities[row], exits, exclude, arrival,
                             arrival_axes, min_arrival_cos, audit, width, height,
                             max_steps, step_px=step_px)
                continue
            if path_predictions is not None and not hybrid_steps:
                if action == bins + 1:
                    nearby, rejected = _near_exits(
                        trace["position"], exits, exclude, arrival,
                        arrival_axes, trace.get("motion", ()), min_arrival_cos,
                        gate_single=settings.arrival_gate_single)
                    nearby, identity_blocked = _filter_identity_arrivals(
                        nearby, exits, trace["identity"], settings.arrival_identity_px)
                    if identity_blocked:
                        rejected = True
                        if audit:
                            trace["arrival_identity_blocks"] = (
                                trace.get("arrival_identity_blocks", 0) + 1)
                    if not nearby and (settings.terminate_guard or rejected):
                        action = int(probabilities[row, :bins].argmax())
                    else:
                        step_score = float(np.log(probabilities[row][action] + 1e-9))
                        trace["score"] += step_score
                        trace["steps"] += 1
                        if audit:
                            trace["actions"].append(action)
                            trace["headings"].append(trace["heading"].tolist())
                            trace["step_scores"].append(step_score)
                        trace["done"] = True
                        if audit:
                            trace["stop"] = "terminate"
                        if nearby:
                            trace["partner"] = int(min(nearby)[1])
                            trace["distance"] = float(min(nearby)[0])
                            if audit:
                                trace["stop"] = "terminate_at_exit"
                        continue
                _step_with_path_head(trace, path_predictions[row], path_steps, bins, size,
                                     settings, probabilities[row], exits, exclude, arrival,
                                     arrival_axes, min_arrival_cos, audit, width, height,
                                     gap=gaps[row] if action == bins else None,
                                     step_px=step_px)
                continue
            if (branch_lookahead and action < bins and len(trace["path"]) >= 7
                    and max_steps - step >= BRANCH_LOOKAHEAD_STEPS
                    and len(trace["branch_checks"]) < BRANCH_LOOKAHEAD_LIMIT
                    and (not trace["branch_checks"]
                         or trace["steps"] - trace["branch_checks"][-1] >= BRANCH_LOOKAHEAD_COOLDOWN)):
                alternate = _branch_alternative(probabilities[row], action, bins)
                x, y = trace["position"]
                if (alternate is not None and STEP_PX <= x < width - STEP_PX
                    and STEP_PX <= y < height - STEP_PX and not np.any(np.linalg.norm(
                        exits - trace["position"], axis=1) <= arrival + 2 * STEP_PX)):
                    chosen = _choose_branch_action(
                        model, image, trace, probabilities[row], action, alternate, candidates,
                        bins, exits, size, arrival, exclude, arrival_axes, min_arrival_cos,
                        params=settings, walk_residual=walk_residual,
                    )
                    trace["branch_checks"].append(trace["steps"])
                    if chosen != action:
                        trace["branch_changes"].append(trace["steps"])
                        action = chosen
            nearby = []
            rejected = False
            if action == bins + 1:
                nearby, rejected = _near_exits(
                    trace["position"], exits, exclude, arrival,
                    arrival_axes, trace.get("motion", ()), min_arrival_cos,
                    gate_single=settings.arrival_gate_single)
                nearby, identity_blocked = _filter_identity_arrivals(
                    nearby, exits, trace["identity"], settings.arrival_identity_px)
                if identity_blocked:
                    rejected = True
                    if audit:
                        trace["arrival_identity_blocks"] = (
                            trace.get("arrival_identity_blocks", 0) + 1)
                if not nearby and (settings.terminate_guard or rejected):
                    # 附近没有可配对的出口时不停止。旧行为只在方向门控拒绝时继续，
                    # 导致模型提前 terminate 后整条轨迹直接丢失。
                    action = int(probabilities[row, :bins].argmax())
            step_score = float(np.log(probabilities[row][action] + 1e-9))
            trace["score"] += step_score
            trace["steps"] += 1
            if audit:
                trace["actions"].append(action)
                trace["headings"].append(trace["heading"].tolist())
                trace["step_scores"].append(step_score)
            if action == bins + 1:                     # terminate
                trace["done"] = True
                if audit:
                    trace["stop"] = "terminate"
                if nearby:
                    trace["partner"] = int(min(nearby)[1])
                    trace["distance"] = float(min(nearby)[0])
                    if audit:
                        trace["stop"] = "terminate_at_exit"
                continue
            previous = trace["position"]
            next_position, next_heading = _advance(
                trace["position"], trace["heading"], action, gaps[row], bins, step_px,
                params=settings, walk_residual=walk_residual,
            )
            occlusion_blocked = False
            if (action == bins and settings.jump_occlusion_only
                    and trace["identity"] is not None
                    and np.asarray(trace["identity"]).any()):
                # 跳跃只用于跨遮挡缺口：线上连续可见或落点无支撑时改走普通一步。
                jump_length = float(np.linalg.norm(next_position - previous))
                if not (mask_has_gap(trace["identity"], previous, trace["heading"], jump_length)
                        and mask_supports(trace["identity"], next_position, next_heading)):
                    next_position = trace["position"] + trace["heading"] * step_px
                    next_heading = trace["heading"]
                    occlusion_blocked = True
                    if audit:
                        trace["jump_occlusion_blocks"] = (
                            trace.get("jump_occlusion_blocks", 0) + 1)
            if action == bins and not occlusion_blocked and jump_refinement != "off":
                counts = trace.get("jump_refinement")
                identity_mask = trace["identity"]
                proposals = (landing_candidates(identity_mask, previous, next_position,
                                                next_heading, step_px)
                             if identity_mask is not None else [])
                if counts is not None:
                    counts.update(jumps=1, with_proposal=int(bool(proposals)))
                if proposals:
                    chosen = (proposals[0] if jump_refinement == "landing" else
                              _reverse_confirm(model, image, previous, proposals[:3],
                                               candidates, bins, size, step_px, identity_mask,
                                               params=settings))
                    if counts is not None:
                        counts.update(adjusted=int(chosen is not None),
                                      no_confirmation=int(chosen is None))
                    if chosen is not None:
                        next_position, next_heading = chosen
            bridged = None
            if (action == bins and not occlusion_blocked and settings.identity_bridge
                    and trace["identity"] is not None
                    and np.asarray(trace["identity"]).any()
                    and not mask_supports(trace["identity"], next_position, next_heading)):
                bridged = _bridge_landing(trace["identity"], previous, trace["heading"],
                                          next_position, step_px,
                                          settings.identity_bridge_px)
                if bridged is not None:
                    next_position, next_heading = bridged
                    if audit:
                        trace["jump_bridges"] = trace.get("jump_bridges", 0) + 1
            blocked_jump = False
            if (bridged is None and not occlusion_blocked and action == bins
                    and settings.jump_guard
                    and trace["identity"] is not None
                    and np.asarray(trace["identity"]).any()
                    and not mask_supports(trace["identity"], next_position, next_heading)):
                # 跳跃落点不在目标线掩膜上：按当前朝向走普通一步，留在线上等策略改选。
                next_position = trace["position"] + trace["heading"] * step_px
                next_heading = trace["heading"]
                blocked_jump = True
                if audit:
                    trace["jump_blocks"] = trace.get("jump_blocks", 0) + 1
            trace["position"], trace["heading"] = next_position, next_heading
            trace["path"].append(trace["position"].copy())
            if arrival_axes is not None:
                motion = trace["motion"]
                if action == bins and not blocked_jump:
                    motion.clear()
                else:
                    motion.append(trace["position"] - previous)
                    del motion[:-3]
            # 经过候选出口即算到达：策略的 terminate 只在终点附近见过，闭环里容易漏判，
            # 用几何近邻补上（与"按端点 ID 回接"是同一件事）。
            passed, rejected_after = _near_exits(
                trace["position"], exits, exclude, arrival,
                arrival_axes, trace.get("motion", ()), min_arrival_cos,
                gate_single=settings.arrival_gate_single)
            passed, identity_blocked = _filter_identity_arrivals(
                passed, exits, trace["identity"], settings.arrival_identity_px)
            if identity_blocked:
                rejected_after = True
                if audit:
                    trace["arrival_identity_blocks"] = (
                        trace.get("arrival_identity_blocks", 0) + 1)
            if audit and (rejected or rejected_after):
                trace["rejected_steps"] += 1
            if passed:
                distance, partner = min(passed)
                trace.update(done=True, partner=int(partner), distance=float(distance))
                if audit:
                    trace["stop"] = "arrival"
                continue
            if not (0 <= trace["position"][0] < width and 0 <= trace["position"][1] < height):
                trace["done"] = True
                if audit:
                    trace["stop"] = "out_of_frame"
    if recurrent and memory is not None:
        for index, trace in enumerate(traces):
            # 单独存一份，供下一段追踪续接；_pack_trace 不读它，不会进 JSON。
            trace["_memory"] = memory[0, index].detach().clone()
    return traces


class _Rollout:
    def __init__(self, phase, seeds, candidates, *, exclude, identity, **options):
        self.phase = phase
        self.seeds = seeds
        self.candidates = candidates
        self.exclude = exclude
        self.identity = identity
        self.options = options


def _drive_rollouts(model, image, bins, exits, jobs, batch_jobs=1):
    """Advance jobs through probe, optional probe resume, and continuation."""
    def execute(requests):
        if len(requests) == 1:
            job = requests[0]
            return trace(model, image, job.seeds, job.candidates, bins, exits,
                         exclude=job.exclude, identity=job.identity, **job.options)
        seeds, contexts = [], []
        for job in requests:
            for seed in job.seeds:
                if isinstance(seed, dict):
                    seeds.append(seed)
                else:
                    start, heading = seed
                    seeds.append(dict(position=start, heading=heading, path=[start],
                                      score=0.0, steps=0, identity=job.identity))
                contexts.append((job.candidates, job.exclude))
        return trace(model, image, seeds, [], bins, exits, seed_contexts=contexts,
                     **requests[0].options)

    if batch_jobs < 1:
        raise ValueError("batch_jobs must be positive")
    results = []
    for base in range(0, len(jobs), batch_jobs):
        pending = [(index, job, None) for index, job in enumerate(jobs[base:base + batch_jobs], base)]
        while pending:
            grouped = {}
            for index, job, value in pending:
                try:
                    request = job.send(value)
                except StopIteration as done:
                    results.append((index, done.value))
                else:
                    grouped.setdefault(request.phase, []).append((index, job, request))
            pending = []
            for group in grouped.values():
                completed = execute([request for _, _, request in group])
                offset = 0
                for index, job, request in group:
                    end = offset + len(request.seeds)
                    pending.append((index, job, completed[offset:end]))
                    offset = end
    return [value for _, value in sorted(results)]


def _probe_rollout(image: np.ndarray, start: np.ndarray,
                   candidates: list[tuple[float, float]],
                    exclude: frozenset[int] = frozenset(), steps: int = 6,
                    audit: list | None = None, angles_deg: np.ndarray | None = None,
                    identity: np.ndarray | None = None,
                    params: "ControllerParams | None" = None,
                    axis_seed: np.ndarray | None = None):
    """多个初始朝向各走几步打分；提前 terminate 视为失败。

    只按平均 log 概率排序会被"立刻终止"刷分（1 步就终止的均值比走 50 步高），
    所以探针里 terminate 记重罚，正确朝向必须表现为"线还在前方、继续前进"。

    ``axis_seed`` 是出口-框心轴，作为额外探针参与打分并固定排在第一位：轴先验
    只用于保证 top 朝向命中，不让模型分数把它挤出续追名单。

    返回按分数排序的探针轨迹本身（含 seed_heading），让选中的朝向可以从探针
    终点继续走，而不是回到起点重来——GRU 的隐状态和已走路径都不会丢。
    """
    settings = (params or ControllerParams()).resolve()
    probe_settings = settings
    if settings.probe_terminate is not None:
        probe_settings = replace(settings, terminate=settings.probe_terminate)
    angles = np.radians(np.arange(settings.probe_count) * (360.0 / settings.probe_count)
                        if angles_deg is None else angles_deg)
    seeds = [(start, np.array([math.cos(angle), math.sin(angle)])) for angle in angles]
    axis_index = None
    if axis_seed is not None:
        axis_index = len(seeds)
        seeds.append((start, _unit(np.asarray(axis_seed, dtype=np.float32))))
    jacket = _trace_colors(image, [start])[0] if settings.start_color else None
    color_weight = (_effective_color_weight(image, [start], settings.color_weight,
                                             settings.color_gate_chroma)
                    if jacket is not None else 0.0)

    def score(item: dict) -> float:
        penalty = 2.0 if item["done"] and item["steps"] < steps else 0.0
        color_error = 0.0
        if jacket is not None and len(item["path"]) > 1:
            color_error = float(np.abs(_trace_colors(image, item["path"][1:]) - jacket).mean())
        return (item["score"] - penalty) / max(1, item["steps"]) - color_weight * color_error

    coarse_steps = settings.probe_coarse_steps
    if coarse_steps:
        # 先全体走粗筛步数，再把短名单从各自终点续追到完整步数；路径、累计分数和
        # GRU 记忆都由 seed 字典带过去，选中轨迹与全量探针逐点一致。
        traces = yield _Rollout("probe", seeds, candidates,
                       max_steps=coarse_steps, exclude=exclude, audit=audit is not None,
                       step_px=settings.probe_step, identity=identity, params=probe_settings)
        coarse_order = sorted(range(len(traces)), key=lambda index: -score(traces[index]))
        if axis_index is not None:
            chosen = [axis_index] + [index for index in coarse_order
                                    if index != axis_index][:settings.probe_shortlist - 1]
        else:
            chosen = coarse_order[:settings.probe_shortlist]
        resume = [index for index in chosen if not traces[index]["done"]]
        if resume:
            continued = yield _Rollout("probe_resume", [traces[index] for index in resume],
                              candidates, max_steps=steps - coarse_steps,
                              exclude=exclude, audit=audit is not None,
                              step_px=settings.probe_step, identity=identity, params=probe_settings)
            for index, item in zip(resume, continued):
                traces[index] = item
        order = sorted(chosen, key=lambda index: -score(traces[index]))
        if axis_index is not None:
            order.remove(axis_index)
            order.insert(0, axis_index)
        order += [index for index in coarse_order if index not in chosen]
    else:
        traces = yield _Rollout("probe", seeds, candidates,
                       max_steps=steps, exclude=exclude, audit=audit is not None,
                       step_px=settings.probe_step, identity=identity, params=probe_settings)
        order = sorted(range(len(traces)), key=lambda index: -score(traces[index]))
        if axis_index is not None:
            order.remove(axis_index)
            order.insert(0, axis_index)
    ranked = [traces[index] for index in order]
    if audit is not None:
        audit.extend({"heading": item["seed_heading"], "probe_score": score(item),
                      "axis": index == axis_index, "trace": item}
                     for index, item in zip(order, ranked))
    return ranked

def _probe_headings(model: TracePolicy, image: np.ndarray, start: np.ndarray,
                    candidates: list[tuple[float, float]], bins: int, exits: np.ndarray,
                    exclude: frozenset[int] = frozenset(), steps: int = 6,
                    audit: list | None = None, angles_deg: np.ndarray | None = None,
                    identity: np.ndarray | None = None,
                    params: "ControllerParams | None" = None,
                    axis_seed: np.ndarray | None = None) -> list[dict]:
    rollout = _probe_rollout(image, start, candidates, exclude=exclude, steps=steps,
                             audit=audit, angles_deg=angles_deg, identity=identity,
                             params=params, axis_seed=axis_seed)
    return _drive_rollouts(model, image, bins, exits, [rollout])[0]


def _trace_detail(trace_result: dict) -> dict:
    """审计模式下的逐步记录：点位序列对应的动作、朝向、单步得分和停止原因。

    只在 audit 打开时返回内容，其余调用方（eval、DAgger）拿到空字典，
    追踪与配对结果不受影响。
    """
    if "step_scores" not in trace_result:
        return {}
    keys = ("steps", "actions", "headings", "step_scores", "stop", "rejected_steps",
            "jump_blocks", "jump_bridges")
    return {key: trace_result[key] for key in keys if key in trace_result}


def collect_directed(image: np.ndarray, endpoints: list[dict], model: TracePolicy, bins: int,
                     size: int, arrival: float, max_steps: int, hypotheses: int = DEFAULT_HYPOTHESES,
                     audit: list | None = None, box_prior: bool = False,
                     arrival_angle: float | None = None,
                     continue_probes: bool = True, *,
                     probe_offset: int = 0,
                     batch_jobs: int = 1,
                     start_indices: frozenset[int] | None = None,
                     occupied: frozenset[int] = frozenset(),
                     branch_lookahead: bool = False,
                     identity_map: dict[int, np.ndarray] | None = None,
                     jump_refinement: str = "off",
                     params: "ControllerParams | None" = None,
                     ) -> dict[tuple[int, int], dict]:
    unknown_identity = np.zeros(image.shape[:2], dtype=np.uint8)
    indices = [index for index in range(len(endpoints))
               if index not in occupied and (start_indices is None or index in start_indices)]
    jobs = [(index, None if identity_map is None else identity_map.get(index, unknown_identity))
            for index in indices]
    outcomes = _collect_jobs(
        image, endpoints, model, bins, size, arrival, max_steps, hypotheses, jobs,
        audit=audit is not None, box_prior=box_prior, arrival_angle=arrival_angle,
        continue_probes=continue_probes, probe_offset=probe_offset, occupied=occupied,
        branch_lookahead=branch_lookahead, jump_refinement=jump_refinement,
        params=params, batch_jobs=batch_jobs,
    )
    best = {}
    if audit is not None:
        by_index = {index: detail for index, (_, detail) in zip(indices, outcomes)}
        audit.extend(by_index.get(index, {"probes": [], "traces": []})
                     for index in range(len(endpoints)))
    for directed, _ in outcomes:
        best.update(directed)
    return best


def _collect_jobs(image, endpoints, model, bins, size, arrival, max_steps, hypotheses, jobs, *,
                  audit=False, box_prior=False, arrival_angle=None, continue_probes=True,
                  probe_offset=0, occupied=frozenset(), branch_lookahead=False,
                  jump_refinement="off", params=None, batch_jobs=1):
    settings = (params or ControllerParams()).resolve()
    if probe_offset < 0 or hypotheses < 1 or probe_offset + hypotheses > settings.probe_count:
        raise ValueError(f"续追的探针排名必须介于 1 和 {settings.probe_count} 之间")
    exits = np.asarray([[endpoint["exit_u"], endpoint["exit_v"]] for endpoint in endpoints],
                       dtype=np.float32).reshape(-1, 2)
    axes = None
    if arrival_angle is not None and endpoints:
        axes = np.asarray([np.asarray(endpoint["box"]).reshape(2, 2).mean(axis=0)
                           for endpoint in endpoints]) - exits
    def plan(index, identity):
        endpoint = endpoints[index]
        others = [tuple(exit) for other, exit in enumerate(exits) if other != index]
        start = exits[index]
        trials = [] if audit else None
        axis = None
        if (box_prior or settings.probe_axis) and "box" in endpoint:
            axis = start - np.asarray(endpoint["box"]).reshape(2, 2).mean(axis=0)
            if np.linalg.norm(axis) < 1.0:
                axis = None
        angles = None
        if box_prior and axis is not None:
            angle = math.degrees(math.atan2(axis[1], axis[0]))
            angles = angle + np.array([0, -22.5, 22.5, -45, 45, -90, 90, 180])
        axis_seed = _unit(axis) if settings.probe_axis and axis is not None else None
        ranked = yield from _probe_rollout(image, start, others,
                                 exclude=frozenset([index]), audit=trials,
                                 steps=settings.probe_steps,
                                 angles_deg=angles, identity=identity, params=settings,
                                 axis_seed=axis_seed)
        ranked = ranked[probe_offset:probe_offset + hypotheses]
        # 探针就是选定朝向后先走的几步：从探针终点续接，而不是回起点重来。
        # 探针已终止（落点/出画）时仍从起点重来，保持旧的兜底行为。
        # continue_probes=False 用于和旧实现做同权重 A/B。
        seeds = [item if continue_probes and not item["done"] else (start, item["seed_heading"])
                 for item in ranked]
        traces = yield _Rollout("continue", seeds, others, size=size, arrival=arrival, max_steps=max_steps,
                       exclude=frozenset([index]), audit=audit, arrival_axes=axes,
                       min_arrival_cos=math.cos(math.radians(arrival_angle)) if axes is not None else 0,
                       branch_lookahead=branch_lookahead, identity=identity,
                       jump_refinement=jump_refinement,
                       use_recovery_q=hasattr(model, "recovery_q") or hasattr(model, "continuation_q"),
                       params=settings, path_steps=settings.path_steps,
                       hybrid_steps=settings.hybrid_steps)
        best = {}
        for trace_result in traces:
            partner = trace_result["partner"]
            if partner is None or partner == index or partner in occupied:
                continue
            score = trace_result["score"] / max(1, trace_result["steps"])
            key = (index, partner)
            if key not in best or score > best[key]["score"]:
                best[key] = {"start": index, "end": partner, "score": score,
                             "distance": trace_result["distance"],
                             "path": trace_result["path"],
                             "detail": _trace_detail(trace_result)}
        return best, {"probes": trials, "traces": traces} if audit else None

    return _drive_rollouts(model, image, bins, exits,
                           [plan(index, identity) for index, identity in jobs], batch_jobs)


def select_pairs(directed: dict[tuple[int, int], dict], threshold: float,
                 reciprocal: bool = True, occupied: frozenset[int] = frozenset()) -> list[dict]:
    pairs = [item for (start, end), item in directed.items()
             if (not reciprocal or (end, start) in directed) and item["score"] >= threshold]
    pairs.sort(key=lambda item: -item["score"])
    used = set(occupied)
    selected = []
    for pair in pairs:
        if pair["start"] in used or pair["end"] in used:
            continue
        used.update((pair["start"], pair["end"]))
        selected.append(pair)
    return selected


def _paths_agree(forward: list[np.ndarray], backward: list[np.ndarray],
                 limit: float = PROBE_RESCUE_DISTANCE) -> bool:
    """双向各有至少约九成的轨迹点离另一方向足够近。"""
    offsets = np.asarray(forward)[:, None] - np.asarray(backward)[None, :]
    squared = np.sum(offsets ** 2, axis=-1)
    limit = limit ** 2
    return (np.quantile(squared.min(axis=0), 0.9) <= limit
            and np.quantile(squared.min(axis=1), 0.9) <= limit)


def prune_disagreeing_pairs(directed: dict[tuple[int, int], dict]) -> int:
    """双向路径明显不一致时丢掉分数较低的方向，避免假反向给配对背书。"""
    dropped = 0
    for (start, end), forward in list(directed.items()):
        if start >= end:
            continue
        backward = directed.get((end, start))
        if backward is None or _paths_agree(forward["path"], backward["path"]):
            continue
        loser = (end, start) if backward["score"] < forward["score"] else (start, end)
        directed.pop(loser, None)
        dropped += 1
    return dropped


def share_mask_pairs(image, endpoints, model, bins, size, arrival, max_steps,
                     threshold, hypotheses, directed, identity_map, *,
                     arrival_angle=None, continue_probes=True, branch_lookahead=False,
                     jump_refinement="off", params=None, mask_candidates=None, mask_top_k=0,
                     batch_jobs=1, stage_audit=None, stage2_rows=None,
                     stage2_scorer=None, stage2_threshold=0.5,
                     path_agree_px=PROBE_RESCUE_DISTANCE, additive=False,
                     base_pairs=None):
    """Lock credible default pairs, then verify one-way edges using the donor mask.

    ``additive`` keeps the normal reciprocal selection as the base and only adds
    mask-shared pairs on free endpoints; it never replaces a base pair. Callers
    may pass the already selected ``base_pairs`` so the shared pass runs after
    probe rescue and one-way recovery.
    """
    def candidate(forward, backward, stage):
        if backward is None or min(forward["score"], backward["score"]) < threshold:
            return None
        if not _paths_agree(forward["path"], backward["path"], path_agree_px):
            return None
        return dict(forward, score=min(forward["score"], backward["score"]),
                    reverse_path=backward["path"], reverse_detail=backward["detail"],
                    mask_search_stage=stage)

    defaults = {}
    degrees = Counter()
    if additive:
        locked = [dict(pair, mask_search_stage="default")
                  for pair in (base_pairs if base_pairs is not None
                               else select_pairs(directed, threshold))]
    else:
        for (start, end), forward in sorted(directed.items()):
            if start < end:
                pair = candidate(forward, directed.get((end, start)), "default")
                if pair is not None:
                    defaults[start, end] = pair
                    degrees.update((start, end))
        locked = [pair for (a, b), pair in defaults.items() if degrees[a] == degrees[b] == 1]
    occupied = frozenset(i for pair in locked for i in (pair["start"], pair["end"]))

    if stage_audit is not None:
        stage_audit["default"] = {
            "candidates": list(defaults) if not additive else
            [(min(pair["start"], pair["end"]), max(pair["start"], pair["end"]))
             for pair in locked],
        }
        started = perf_counter()

    # The mapping owns the mask objects for the duration of this image. The
    # endpoint set and controller settings are fixed for every cached task.
    cache = {}

    def fill_cache(requests):
        jobs = {(start, id(mask)): (start, mask) for start, mask in requests
                if (start, id(mask)) not in cache}
        if not jobs:
            return
        options = dict(continue_probes=continue_probes, arrival_angle=arrival_angle,
                       branch_lookahead=branch_lookahead, jump_refinement=jump_refinement,
                       params=params)
        outcomes = _collect_jobs(
            image, endpoints, model, bins, size, arrival, max_steps, hypotheses,
            list(jobs.values()), batch_jobs=batch_jobs, **options,
        )
        cache.update((key, directed) for key, (directed, _) in zip(jobs, outcomes))

    referrals = []
    for (start, end), forward in sorted(directed.items()):
        if not occupied.isdisjoint((start, end)) or forward["score"] < threshold:
            continue
        mask = identity_map.get(start)
        if mask is None or mask is identity_map.get(end):
            continue
        referrals.append((start, end, mask, forward))

    fill_cache((end, mask) for _, end, mask, _ in referrals)
    shared_options = []
    for start, end, mask, forward in referrals:
        backward = cache[end, id(mask)].get((end, start))
        pair = candidate(forward, backward, "shared")
        if pair is not None:
            pair["mask_donor"] = start
            shared_options.append((pair, forward, backward))

    probabilities = [None] * len(shared_options)
    if shared_options and (stage2_rows is not None or stage2_scorer is not None):
        from .stage2_score import features

        counts = Counter(endpoint for pair, _, _ in shared_options
                         for endpoint in (pair["start"], pair["end"]))
        inputs = [features(endpoints, identity_map, directed, forward, backward, counts)
                  for _, forward, backward in shared_options]
        if stage2_rows is not None:
            stage2_rows.extend({"donor": pair["start"], "receiver": pair["end"],
                                "features": row, "bc_score": pair["score"]}
                               for (pair, _, _), row in zip(shared_options, inputs))
        if stage2_scorer is not None:
            probabilities = stage2_scorer.probabilities(inputs)

    recovered = {}
    for (pair, _, _), probability in zip(shared_options, probabilities, strict=True):
        edge = tuple(sorted((pair["start"], pair["end"])))
        if probability is not None:
            if probability < stage2_threshold:
                continue
            pair["stage2_probability"] = probability
        priority = (pair.get("stage2_probability", 0.0), pair["score"])
        previous = recovered.get(edge)
        if previous is None or priority > (previous.get("stage2_probability", 0.0), previous["score"]):
            recovered[edge] = pair

    # Retain credible but contested default candidates for joint disambiguation.
    # In additive mode the base selection is fixed; shared pairs may only use
    # endpoints that are still free.
    candidates = dict(recovered) if additive else dict(defaults)
    if not additive:
        for edge, pair in recovered.items():
            if edge not in candidates or pair["score"] > candidates[edge]["score"]:
                candidates[edge] = pair
    selected = locked + select_pairs(
        dict(sorted(candidates.items())), threshold, reciprocal=False, occupied=occupied)
    stats = {"locked_pairs": len(locked), "reverse_tasks": len(cache),
             "shared_pairs": sum(p["mask_search_stage"] == "shared" for p in selected)}
    if stage_audit is not None:
        stage_audit["shared"] = {
            "searched_endpoints": len({start for start, _ in cache}),
            "trajectories": len(cache) * hypotheses,
            "candidates": list(recovered),
            "seconds": perf_counter() - started,
        }
    if not mask_top_k:
        return selected, stats
    if stage_audit is not None:
        started = perf_counter()
        earlier_jobs = set(cache)

    occupied = frozenset(i for pair in selected for i in (pair["start"], pair["end"]))
    remaining = sorted(set(range(len(endpoints))) - occupied)
    alternatives = {}
    if len(remaining) >= 2:
        alternatives = search_mask_pairs(
            remaining, identity_map, mask_candidates, mask_top_k, directed, cache,
            fill_cache, candidate,
        )
    extra = select_pairs(alternatives, threshold, reciprocal=False, occupied=occupied)
    stats.update(search_tasks=len(cache) - stats["reverse_tasks"], search_pairs=len(extra))
    if stage_audit is not None:
        new_jobs = cache.keys() - earlier_jobs
        stage_audit["search"] = {
            "searched_endpoints": len({start for start, _ in new_jobs}),
            "ranked_endpoints": len(remaining) if len(remaining) >= 2 else 0,
            "trajectories": len(new_jobs) * hypotheses,
            "candidates": list(alternatives),
            "seconds": perf_counter() - started,
        }
    return selected + extra, stats


def search_mask_pairs(remaining, identity_map, mask_candidates, top_k, directed,
                      cache, fill_cache, make_candidate):
    """Pair residual endpoints while retaining the evidence from each mask."""
    from vision.mask_pairing import rank_exit_masks

    endpoints, masks, radius = mask_candidates
    allowed = set(remaining)
    edges = {}

    def add(results, mask_index=None):
        for key, item in results.items():
            if allowed.issuperset(key):
                edges.setdefault(key, []).append((item, mask_index))

    requests = []
    for start in remaining:
        ranked = rank_exit_masks(endpoints[start], masks, radius)
        ranked = [index for index in ranked if masks[index] is not identity_map.get(start)]
        requests.extend((start, masks[index]) for index in ranked[:top_k])
    fill_cache(requests)

    add(directed)
    mask_indices = {id(mask): index for index, mask in enumerate(masks)}
    for (start, mask_id), result in cache.items():
        if start in allowed:
            add(result, mask_indices.get(mask_id))

    pairs = {}
    for (start, end), forward_options in sorted(edges.items()):
        if start >= end:
            continue
        for forward, forward_mask in forward_options:
            for backward, backward_mask in edges.get((end, start), ()):
                pair = make_candidate(forward, backward, "search")
                if pair is None:
                    continue
                key = (start, end)
                if key not in pairs or pair["score"] > pairs[key]["score"]:
                    pairs[key] = dict(pair, search_masks=[forward_mask, backward_mask])
    return pairs


def rescue_pairs(image: np.ndarray, endpoints: list[dict], model: TracePolicy, bins: int,
                 size: int, arrival: float, max_steps: int, threshold: float,
                 hypotheses: int, directed: dict[tuple[int, int], dict],
                 selected: list[dict], *, continue_probes: bool = True,
                 branch_lookahead: bool = False,
                 identity_map: dict[int, np.ndarray] | None = None,
                 jump_refinement: str = "off",
                 params: "ControllerParams | None" = None) -> list[dict]:
    """只给未配对端点续追下一批探针，双向轨迹吻合才补配。"""
    settings = (params or ControllerParams()).resolve()
    occupied = frozenset(index for pair in selected for index in (pair["start"], pair["end"]))
    if (hypotheses >= PROBE_RESCUE_LIMIT or settings.probe_count < PROBE_RESCUE_LIMIT
            or len(endpoints) - len(occupied) < 2):
        return []

    combined = {key: item for key, item in directed.items() if occupied.isdisjoint(key)}
    extra = collect_directed(image, endpoints, model, bins, size, arrival, max_steps,
                             hypotheses=PROBE_RESCUE_LIMIT - hypotheses, probe_offset=hypotheses,
                             occupied=occupied, continue_probes=continue_probes,
                             branch_lookahead=branch_lookahead, identity_map=identity_map,
                             jump_refinement=jump_refinement, params=params)
    for key, item in extra.items():
        if key not in combined or item["score"] > combined[key]["score"]:
            combined[key] = item

    agreed = {}
    for (start, end), forward in combined.items():
        if start >= end:
            continue
        backward = combined.get((end, start))
        if backward is not None and _paths_agree(forward["path"], backward["path"]):
            agreed[start, end] = forward
            agreed[end, start] = backward
    return select_pairs(agreed, threshold)


def _failed_attempts(audit: list, unpaired: frozenset[int] | None = None) -> list[dict]:
    """每个端点未达任何终点的最佳尝试，供调试叠加图使用。

    未配对端点可能"追到了"已被更优配对占用的端点，此时没有终点为空的尝试；
    传入 unpaired 后这些端点改取最佳追踪作为兜底，否则页面上看不到它们的去向。
    """
    attempts = []
    for index, entry in enumerate(audit):
        best = fallback = None
        for item in entry.get("traces") or []:
            if len(item["path"]) < 2:
                continue
            score = item["score"] / max(1, item["steps"])
            if item["partner"] is None:
                if best is None or score > best[0]:
                    best = (score, item)
            elif unpaired is not None and (fallback is None or score > fallback[0]):
                fallback = (score, item)
        chosen = best or (fallback if unpaired is not None and index in unpaired else None)
        if chosen is not None:
            attempts.append({
                "start": index,
                "partner": chosen[1]["partner"],
                "score": chosen[0],
                "steps": int(chosen[1]["steps"]),
                "path": chosen[1]["path"],
                "detail": _trace_detail(chosen[1]),
            })
    return attempts


def run_image(image: np.ndarray, endpoints: list[dict], model: TracePolicy, bins: int,
              size: int, arrival: float, max_steps: int, threshold: float,
              hypotheses: int = DEFAULT_HYPOTHESES, *, probe_rescue: bool = False,
              single_threshold: float | None = None, mask_share: bool = False,
              mask_candidates=None, mask_top_k: int = 0, batch_jobs: int = 1,
              branch_lookahead: bool = False,
              arrival_angle: float | None = 60.0,
              details: dict | None = None,
              identity_map: dict[int, np.ndarray] | None = None,
              jump_refinement: str = "off",
              mask_share_path_px: float = PROBE_RESCUE_DISTANCE,
              mask_share_additive: bool = False,
              params: "ControllerParams | None" = None) -> list[dict]:
    """Return selected endpoint pairs and paths in the input RGB image coordinates.

    Endpoint records provide ``exit_u`` and ``exit_v`` in pixels, plus an xyxy
    ``box`` when using the arrival angle gate.
    Callers provide any board and hole mapping separately. A six-channel policy
    takes an identity map keyed by endpoint index with masks in image coordinates.
    """
    settings = (params or ControllerParams()).resolve()
    if mask_top_k and (not mask_share or mask_candidates is None):
        raise ValueError("mask search requires mask sharing and a candidate pool")
    if mask_share and identity_map is None:
        raise ValueError("mask sharing requires instance identity masks")
    audit = [] if details is not None else None
    directed = collect_directed(image, endpoints, model, bins, size, arrival, max_steps, hypotheses,
                                audit=audit, branch_lookahead=branch_lookahead,
                                arrival_angle=arrival_angle, identity_map=identity_map,
                                jump_refinement=jump_refinement, params=settings, batch_jobs=batch_jobs)
    if mask_share and mask_share_additive:
        if settings.pair_path_check:
            rejected = prune_disagreeing_pairs(directed)
            if details is not None:
                details["pair_path_rejected"] = rejected
        selected = select_pairs(directed, threshold)
        if probe_rescue:
            selected += rescue_pairs(image, endpoints, model, bins, size, arrival, max_steps,
                                     threshold, hypotheses, directed, selected,
                                     branch_lookahead=branch_lookahead, identity_map=identity_map,
                                     jump_refinement=jump_refinement, params=settings)
        if single_threshold is not None:
            occupied = frozenset(index for pair in selected
                                 for index in (pair["start"], pair["end"]))
            selected += select_pairs(directed, single_threshold, reciprocal=False,
                                     occupied=occupied)
        base_count = len(selected)
        merged, mask_stats = share_mask_pairs(
            image, endpoints, model, bins, size, arrival, max_steps, threshold,
            hypotheses, directed, identity_map, arrival_angle=arrival_angle,
            branch_lookahead=branch_lookahead, jump_refinement=jump_refinement, params=settings,
            mask_candidates=mask_candidates, mask_top_k=mask_top_k, batch_jobs=batch_jobs,
            path_agree_px=mask_share_path_px, additive=True, base_pairs=selected,
        )
        selected += merged[base_count:]
        if details is not None:
            details["mask_share"] = mask_stats
    else:
        if mask_share:
            selected, mask_stats = share_mask_pairs(
                image, endpoints, model, bins, size, arrival, max_steps, threshold,
                hypotheses, directed, identity_map, arrival_angle=arrival_angle,
                branch_lookahead=branch_lookahead, jump_refinement=jump_refinement, params=settings,
                mask_candidates=mask_candidates, mask_top_k=mask_top_k, batch_jobs=batch_jobs,
                path_agree_px=mask_share_path_px,
            )
            if details is not None:
                details["mask_share"] = mask_stats
        if settings.pair_path_check:
            rejected = prune_disagreeing_pairs(directed)
            if details is not None:
                details["pair_path_rejected"] = rejected
        if not mask_share:
            selected = select_pairs(directed, threshold)
        if probe_rescue:
            selected += rescue_pairs(image, endpoints, model, bins, size, arrival, max_steps,
                                     threshold, hypotheses, directed, selected,
                                     branch_lookahead=branch_lookahead, identity_map=identity_map,
                                     jump_refinement=jump_refinement, params=settings)
        if single_threshold is not None:
            occupied = frozenset(index for pair in selected
                                 for index in (pair["start"], pair["end"]))
            selected += select_pairs(directed, single_threshold, reciprocal=False,
                                     occupied=occupied)
    if details is not None:
        for pair in selected:
            reverse = directed.get((pair["end"], pair["start"]))
            if "reverse_path" not in pair and reverse is not None and reverse["path"]:
                pair["reverse_path"] = reverse["path"]
                pair["reverse_detail"] = reverse.get("detail") or {}
        used = {index for pair in selected for index in (pair["start"], pair["end"])}
        details["attempts"] = _failed_attempts(
            audit, frozenset(range(len(endpoints))) - used)
    return selected
