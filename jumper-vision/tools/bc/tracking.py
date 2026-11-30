"""Closed-loop wire tracking from RGB pixels, detected endpoints, and a BC policy."""

from __future__ import annotations

import math
import os
from collections import Counter, deque
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from .colors import rgb_chroma
from .geometry import (CROP_SIZE, crop_matrix, direction_vector, hint_map, rotate_image,
                       rotate_region, transform_points)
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


def _act(model: TracePolicy, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tensor = torch.from_numpy(batch).to(next(model.parameters()).device)
    with torch.no_grad():
        logits, gap = model(tensor)
    probabilities = torch.softmax(logits.float(), 1).cpu().numpy()
    return probabilities, gap.float().cpu().numpy() * CROP_SIZE


@torch.no_grad()
def _act_with_walk_residual(model: TracePolicy, batch: np.ndarray, bins: int):
    tensor = torch.from_numpy(batch).to(next(model.parameters()).device)
    embedding = model.encode(tensor)
    logits, gap = model.predict(embedding)
    sin, cos = model.walk_residual(embedding).float().unbind(dim=1)
    angle = torch.atan2(sin, cos).clamp(-math.pi / bins, math.pi / bins)
    return (logits.float().softmax(1).cpu().numpy(), gap.float().cpu().numpy() * CROP_SIZE,
            angle.cpu().numpy())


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
    if action == bins:
        length = float(np.clip(gap, step_px, 64.0))
        return position + heading * length, heading
    vector = direction_vector(action, heading, bins, walk_residual)
    smooth = (params or ControllerParams()).resolve().heading_smooth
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
          params: "ControllerParams | None" = None) -> list[dict]:
    """并行推进多条轨迹。

    seed 可以是 (起点, 初始朝向)，也可以是上一段追踪的结果字典——后者从它的终点续接，
    位置、朝向、路径、累计分数和 GRU 记忆都会带过来。exclude 里的端点不算落点。
    identity 是本次追踪目标线的全图掩膜；seed 字典自带身份时以 seed 为准。
    jump_refinement 只提议修改 jump 落点，普通步和终止沿用策略输出。
    """
    settings = (params or ControllerParams()).resolve()
    height, width = image.shape[:2]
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
                                 traces[index]["path"], candidates, size,
                                 identity=traces[index].get("identity")) for index in active])
        chosen_actions = None
        residuals = None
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
        else:
            probabilities, gaps = _act(model, batch)
            if full_action_selector is not None:
                chosen_actions = full_action_selector(active, batch)
        for row, index in enumerate(active):
            trace = traces[index]
            action = int(probabilities[row].argmax())
            walk_residual = float(residuals[row]) if residuals is not None else 0.0
            if chosen_actions is not None:
                chosen = int(chosen_actions[row])
                if use_recovery_q and audit and chosen != action:
                    trace["q_changed_steps"].append(trace["steps"])
                action = chosen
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


def _probe_headings(model: TracePolicy, image: np.ndarray, start: np.ndarray,
                    candidates: list[tuple[float, float]], bins: int, exits: np.ndarray,
                    exclude: frozenset[int] = frozenset(), steps: int = 6,
                    audit: list | None = None, angles_deg: np.ndarray | None = None,
                    identity: np.ndarray | None = None,
                    params: "ControllerParams | None" = None,
                    axis_seed: np.ndarray | None = None) -> list[dict]:
    """多个初始朝向各走几步打分；提前 terminate 视为失败。

    只按平均 log 概率排序会被"立刻终止"刷分（1 步就终止的均值比走 50 步高），
    所以探针里 terminate 记重罚，正确朝向必须表现为"线还在前方、继续前进"。

    ``axis_seed`` 是出口-框心轴，作为额外探针参与打分并固定排在第一位：轴先验
    只用于保证 top 朝向命中，不让模型分数把它挤出续追名单。

    返回按分数排序的探针轨迹本身（含 seed_heading），让选中的朝向可以从探针
    终点继续走，而不是回到起点重来——GRU 的隐状态和已走路径都不会丢。
    """
    settings = (params or ControllerParams()).resolve()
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
        traces = trace(model, image, seeds, candidates, bins, exits,
                       max_steps=coarse_steps, exclude=exclude, audit=audit is not None,
                       step_px=settings.probe_step, identity=identity, params=settings)
        coarse_order = sorted(range(len(traces)), key=lambda index: -score(traces[index]))
        if axis_index is not None:
            chosen = [axis_index] + [index for index in coarse_order
                                    if index != axis_index][:settings.probe_shortlist - 1]
        else:
            chosen = coarse_order[:settings.probe_shortlist]
        resume = [index for index in chosen if not traces[index]["done"]]
        if resume:
            continued = trace(model, image, [traces[index] for index in resume],
                              candidates, bins, exits, max_steps=steps - coarse_steps,
                              exclude=exclude, audit=audit is not None,
                              step_px=settings.probe_step, identity=identity, params=settings)
            for index, item in zip(resume, continued):
                traces[index] = item
        order = sorted(chosen, key=lambda index: -score(traces[index]))
        if axis_index is not None:
            order.remove(axis_index)
            order.insert(0, axis_index)
        order += [index for index in coarse_order if index not in chosen]
    else:
        traces = trace(model, image, seeds, candidates, bins, exits,
                       max_steps=steps, exclude=exclude, audit=audit is not None,
                       step_px=settings.probe_step, identity=identity, params=settings)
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
                     occupied: frozenset[int] = frozenset(),
                     branch_lookahead: bool = False,
                     identity_map: dict[int, np.ndarray] | None = None,
                     jump_refinement: str = "off",
                     params: "ControllerParams | None" = None,
                     ) -> dict[tuple[int, int], dict]:
    settings = (params or ControllerParams()).resolve()
    if probe_offset < 0 or hypotheses < 1 or probe_offset + hypotheses > settings.probe_count:
        raise ValueError(f"续追的探针排名必须介于 1 和 {settings.probe_count} 之间")
    exits = np.asarray([[endpoint["exit_u"], endpoint["exit_v"]] for endpoint in endpoints],
                       dtype=np.float32).reshape(-1, 2)
    axes = None
    if arrival_angle is not None and endpoints:
        axes = np.asarray([np.asarray(endpoint["box"]).reshape(2, 2).mean(axis=0)
                           for endpoint in endpoints]) - exits
    # 没有真值线身份的端点（未匹配的检测）用零掩膜，等价于"身份未知"。
    unknown_identity = np.zeros(image.shape[:2], dtype=np.uint8)
    best: dict[tuple[int, int], dict] = {}
    for index, endpoint in enumerate(endpoints):
        if index in occupied:
            if audit is not None:
                audit.append({"probes": [], "traces": []})
            continue
        identity = None if identity_map is None else identity_map.get(index, unknown_identity)
        others = [tuple(exit) for other, exit in enumerate(exits) if other != index]
        start = exits[index]
        trials = [] if audit is not None else None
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
        ranked = _probe_headings(model, image, start, others, bins, exits,
                                 exclude=frozenset([index]), audit=trials,
                                 steps=settings.probe_steps,
                                 angles_deg=angles, identity=identity, params=settings,
                                 axis_seed=axis_seed)[probe_offset:probe_offset + hypotheses]
        # 探针就是选定朝向后先走的几步：从探针终点续接，而不是回起点重来。
        # 探针已终止（落点/出画）时仍从起点重来，保持旧的兜底行为。
        # continue_probes=False 用于和旧实现做同权重 A/B。
        seeds = [item if continue_probes and not item["done"] else (start, item["seed_heading"])
                 for item in ranked]
        traces = trace(model, image, seeds, others, bins,
                       exits, size=size, arrival=arrival, max_steps=max_steps,
                       exclude=frozenset([index]), audit=audit is not None, arrival_axes=axes,
                       min_arrival_cos=math.cos(math.radians(arrival_angle)) if axes is not None else 0,
                       branch_lookahead=branch_lookahead, identity=identity,
                       jump_refinement=jump_refinement,
                       use_recovery_q=hasattr(model, "recovery_q") or hasattr(model, "continuation_q"),
                       params=settings)
        if audit is not None:
            audit.append({"probes": trials, "traces": traces})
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
    return best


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


def _paths_agree(forward: list[np.ndarray], backward: list[np.ndarray]) -> bool:
    """双向各有至少约九成的轨迹点离另一方向足够近。"""
    offsets = np.asarray(forward)[:, None] - np.asarray(backward)[None, :]
    squared = np.sum(offsets ** 2, axis=-1)
    limit = PROBE_RESCUE_DISTANCE ** 2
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
              single_threshold: float | None = None, branch_lookahead: bool = False,
              arrival_angle: float | None = 60.0,
              details: dict | None = None,
              identity_map: dict[int, np.ndarray] | None = None,
              jump_refinement: str = "off",
              params: "ControllerParams | None" = None) -> list[dict]:
    """Return selected endpoint pairs and paths in the input RGB image coordinates.

    Endpoint records provide ``exit_u`` and ``exit_v`` in pixels, plus an xyxy
    ``box`` when using the arrival angle gate.
    Callers provide any board and hole mapping separately. A six-channel policy
    takes an identity map keyed by endpoint index with masks in image coordinates.
    """
    settings = (params or ControllerParams()).resolve()
    audit = [] if details is not None else None
    directed = collect_directed(image, endpoints, model, bins, size, arrival, max_steps, hypotheses,
                                audit=audit, branch_lookahead=branch_lookahead,
                                arrival_angle=arrival_angle, identity_map=identity_map,
                                jump_refinement=jump_refinement, params=settings)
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
        occupied = frozenset(index for pair in selected for index in (pair["start"], pair["end"]))
        selected += select_pairs(directed, single_threshold, reciprocal=False, occupied=occupied)
    if details is not None:
        for pair in selected:
            reverse = directed.get((pair["end"], pair["start"]))
            if reverse is not None and reverse["path"]:
                pair["reverse_path"] = reverse["path"]
                pair["reverse_detail"] = reverse.get("detail") or {}
        used = {index for pair in selected for index in (pair["start"], pair["end"])}
        details["attempts"] = _failed_attempts(
            audit, frozenset(range(len(endpoints))) - used)
    return selected
