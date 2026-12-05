"""BC 追踪的状态数据集：从索引按需生成 128x128x5 状态与动作标签。

状态通道：
  0-2  朝向对齐后的 RGB（heading 朝上）
  3    已走路径（宽 3px）
  4    候选出口距离热图（排除本次起点；训练端模拟检测噪声）
  5    目标线实例掩膜（仅 identity_channel；训练用渲染真值或分割预测掩膜，
       由索引 mask 字段与 `identity_mask_mix` 决定；oracle 探针与后续 seg 掩膜
       身份共用同一通道）

候选规则在训练与推理两端一致：都用"同图全部出口、排除起点、去 in_frame=False"，
训练时额外做 10% 丢弃与 ±3px 抖动，缩小与检测器输出的分布差。
"""

from __future__ import annotations

import json
import math
import random
import zlib
from collections import OrderedDict, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .colors import is_low_chroma
from .future_path import future_waypoints
from .geometry import (
    ACTION_DIRS, ACTIONS, CROP_SIZE, JUMP, TERMINATE, backtrack_history, crop_matrix,
    direction_bin, direction_residual, direction_vector, drifted_history, expert_actions, heading_at, hint_map,
    merge_action, rotate_image, rotate_region, transform_points,
)

CACHE_SIZE = 32


def parse_crossing_angle_weights(spec: str) -> list[tuple[float, float]]:
    """解析 `起点:权重,...`；空串表示所有角度权重为 1。"""
    if not spec or not spec.strip():
        return []
    bins: list[tuple[float, float]] = []
    seen = set()
    for item in spec.split(","):
        piece = item.strip()
        if not piece:
            continue
        try:
            start_text, weight_text = piece.split(":", 1)
            start, weight = float(start_text), float(weight_text)
        except ValueError as error:
            raise ValueError(f"夹角权重项格式应为 起点:权重，收到 {piece!r}") from error
        if start < 0 or start >= 180 or weight <= 0:
            raise ValueError(f"夹角权重项越界：{piece!r}（起点 0–180，权重 >0）")
        if start in seen:
            raise ValueError(f"夹角权重起点重复：{start}")
        seen.add(start)
        bins.append((start, weight))
    bins.sort()
    return bins


def crossing_angle_weight(angle: float, bins: list[tuple[float, float]]) -> float:
    weight = 1.0
    for start, value in bins:
        if angle < start:
            break
        weight = value
    return weight


class TraceDataset(Dataset):
    def __init__(self, index_path: Path, size: int = CROP_SIZE, step: float = 4.0,
                 perturb_ratio: float = 0.2, candidate_dropout: float = 0.1,
                 candidate_jitter: float = 3.0, jump_weight: float = 3.0,
                 seed: int = 0, bins: int = ACTION_DIRS, perturb_history: bool = True,
                 corrections: Path | None = None, correction_ratio: float = 0.35,
                 focused_correction_ratio: float = 0.0, correction_resample: bool = True,
                 correction_extra: bool = False, both_directions: bool = False,
                 crossing_hard: bool = False, crossing_ratio: float = 0.8,
                 crossing_repeat: int = 1, crossing_radius: float = 4.0,
                 crossing_min_angle: float = 12.0, crossing_max_angle: float = 60.0,
                 crossing_path_px: float = 28.0,
                 crossing_include_same_color: bool = False,
                 crossing_low_chroma_weight: float = 1.0,
                 crossing_angle_weights: str = "",
                 start_repeat: int = 1, start_actions: int = 3,
                 cold_start_ratio: float = 0.0,
                 path_dropout: float = 0.0, color_jitter: float = 0.0,
                 identity_channel: bool = False, identity_mask_mix: float = 0.0,
                 backtrack_ratio: float = 0.0, walk_residual: bool = False,
                 identity_dropout: float = 0.0, identity_gap: float = 0.0,
                 identity_neighbor: float = 0.0, future_horizon: int = 0):
        self.size = size
        self.step = step
        self.bins = bins
        self.walk_residual = walk_residual
        if future_horizon < 0:
            raise ValueError("future_horizon 不能为负")
        self.future_horizon = future_horizon
        if walk_residual and (bins < ACTION_DIRS or corrections is not None):
            raise ValueError("桶内残差需要至少 16 桶和量化前的专家折线，暂不支持旧纠偏标签")
        # 标签先按不低于 16 的桶数生成：8 桶由 16 桶合并而来，32 桶直接按 32 桶标注。
        self.label_dirs = max(int(bins), ACTION_DIRS)
        self.identity_channel = identity_channel
        self.identity_mask_mix = identity_mask_mix
        if not 0 <= identity_dropout <= 1 or (identity_dropout and not identity_channel):
            raise ValueError("identity_dropout 需在 0 到 1 之间，且非零时需要身份通道")
        self.identity_dropout = identity_dropout
        if (not 0 <= identity_gap <= 1 or not 0 <= identity_neighbor <= 1
                or identity_gap + identity_neighbor > 1
                or ((identity_gap or identity_neighbor) and not identity_channel)):
            raise ValueError("身份缺口与邻线替换概率之和须在 [0, 1]，且需要身份通道")
        self.identity_gap = identity_gap
        self.identity_neighbor = identity_neighbor
        self.perturb_ratio = perturb_ratio
        self.perturb_history = perturb_history
        self.candidate_dropout = candidate_dropout
        self.candidate_jitter = candidate_jitter
        self.seed = seed
        self.crossing_hard = crossing_hard
        self.crossing_ratio = crossing_ratio
        self.crossing_repeat = crossing_repeat
        self.crossing_radius = crossing_radius
        self.crossing_min_angle = crossing_min_angle
        self.crossing_max_angle = crossing_max_angle
        self.crossing_path_px = crossing_path_px
        self.crossing_include_same_color = crossing_include_same_color
        self.crossing_low_chroma_weight = crossing_low_chroma_weight
        self.crossing_angle_weights = parse_crossing_angle_weights(crossing_angle_weights)
        if not 0 <= self.crossing_min_angle <= self.crossing_max_angle <= 180:
            raise ValueError("交叉夹角范围必须满足 0 <= min <= max <= 180")
        if self.crossing_repeat < 1:
            raise ValueError("crossing_repeat 至少为 1")
        if self.crossing_low_chroma_weight <= 0:
            raise ValueError("crossing_low_chroma_weight 必须为正")
        self.start_repeat = start_repeat
        self.start_actions = start_actions
        self.cold_start_ratio = cold_start_ratio
        self.path_dropout = path_dropout
        self.color_jitter = color_jitter
        self.backtrack_ratio = backtrack_ratio
        self.lines: list[dict] = []
        with Path(index_path).open(encoding="utf-8") as handle:
            for line in handle:
                source = json.loads(line)
                for direction in ((1, -1) if both_directions else (1,)):
                    record = dict(source, points=source["points"][::direction],
                                  visible=source["visible"][::direction])
                    record["points_array"] = np.asarray(record["points"], dtype=np.float32)
                    record["actions"] = expert_actions(record["points"], record["visible"], step,
                                                       dirs=self.label_dirs)
                    # 起点/终点可能压在壳体下，去掉没有视觉证据的位置。
                    record["actions"] = [action for action in record["actions"]
                                         if record["visible"][action["pos"]]]
                    if self.label_dirs != bins:
                        for action in record["actions"]:
                            action["action"] = merge_action(action["action"], bins,
                                                            self.label_dirs)
                    record["start_exit"] = self._start_exit(record)
                    if record["actions"]:
                        self.lines.append(record)
        self._line_masks: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        if identity_neighbor:
            for record in self.lines:
                if mask := record.get("mask"):
                    self._line_masks[record["image"]][mask] = record["points_array"]
        self.corrections: dict[str, list[dict]] = {}
        self.correction_ratio = correction_ratio
        self.correction_resample = correction_resample
        self.correction_extra = correction_extra
        self.epoch = 0
        self.focused_corrections: dict[str, list[dict]] = {}
        self.focused_correction_ratio = focused_correction_ratio
        if corrections is not None:
            images = {record["image"] for record in self.lines}
            with corrections.open(encoding="utf-8") as handle:
                for line in handle:
                    sample = json.loads(line)
                    if sample["image"] not in images:
                        raise ValueError(f"纠偏样本不在训练索引中: {sample['image']}")
                    if future_horizon:
                        # 纠偏状态不在真值折线上，未来点必须在采集时按投影里程算好。
                        future = sample.get("future")
                        if (future is None or len(future) != future_horizon
                                or any(len(point) != 2 for point in future)):
                            raise ValueError(
                                f"未来路径训练需要纠偏样本带 horizon={future_horizon} 的 "
                                f"future 字段: {sample['image']}")
                    self.corrections.setdefault(sample["image"], []).append(sample)
                    if "switch_anchor" in sample:
                        self.focused_corrections.setdefault(sample["image"], []).append(sample)
        # 额外样本模式：纠偏状态作为独立条目追加，不替换普通状态，
        # 保证正常状态的全量监督不被压缩。
        self.correction_entries: list[tuple[int, int]] = []
        if correction_extra and self.corrections:
            line_by_image: dict[str, int] = {}
            for line_index, record in enumerate(self.lines):
                line_by_image.setdefault(record["image"], line_index)
            for image, sample_list in self.corrections.items():
                line_index = line_by_image.get(image)
                if line_index is not None:
                    self.correction_entries.extend(
                        (line_index, correction_index)
                        for correction_index in range(len(sample_list)))
        self.entries: list[tuple[int, int]] = []
        self.weights: list[float] = []
        for line_index, record in enumerate(self.lines):
            for action_index, action in enumerate(record["actions"]):
                self.entries.append((line_index, action_index))
                self.weights.append(jump_weight if action["action"] == self.bins else 1.0)
            # 起步状态每根线只有一两个，且 crop 里是壳体/护套根部，和线中段差异很大。
            # 单独重复前几个动作，让模型见到足够的起步上下文。
            for action_index in range(min(self.start_actions, len(record["actions"]))):
                action = record["actions"][action_index]
                for _ in range(max(0, self.start_repeat - 1)):
                    self.entries.append((line_index, action_index))
                    self.weights.append(jump_weight if action["action"] == self.bins else 1.0)
        # 交叉处的浅角样本是颜色连续性唯一有用的地方：把位置放到交点、朝向取两条线
        # 出射方向的角平分线。路径通道保留到交点为止的来线历史——它不含出射分支，
        # 但能标明"哪条是来线"，避免两条线的对称样本出现相同状态、不同标签。
        self.hard_crossing: dict[tuple[int, int], dict] = {}
        self.crossing_stats = {"shallow": 0, "same_color_skipped": 0, "same_color_kept": 0,
                               "low_chroma_kept": 0, "angle_skipped": 0, "ambiguous": 0,
                               "kept": 0, "hard_entries": 0}
        if crossing_hard:
            self._mine_crossings()
            if self.hard_crossing:
                for (line, action), info in self.hard_crossing.items():
                    extra = max(0, int(info["repeat"]) - 1)
                    if extra:
                        self.entries.extend([(line, action)] * extra)
                        self.weights.extend([1.0] * extra)
                        self.crossing_stats["hard_entries"] += extra

    def _label(self, step: np.ndarray, heading: np.ndarray) -> int:
        action = direction_bin(step, heading, self.label_dirs)
        if self.label_dirs != self.bins:
            action = merge_action(action, self.bins, self.label_dirs)
        return action

    def _mine_crossings(self) -> None:
        groups = defaultdict(list)
        for line_index, record in enumerate(self.lines):
            groups[record["stem"]].append(line_index)
        for indices in groups.values():
            if len(indices) < 2:
                continue
            clouds = {index: np.asarray(self.lines[index]["points"], dtype=np.float32)
                      for index in indices}
            for line_index in indices:
                record = self.lines[line_index]
                points = clouds[line_index]
                actions = record["actions"]
                if len(actions) < 2 or len(points) < 5:
                    continue
                positions = np.asarray([points[action["pos"]] for action in actions])
                for other_index in indices:
                    if other_index == line_index:
                        continue
                    other = clouds[other_index]
                    if len(other) < 5:
                        continue
                    distance = np.hypot(positions[:, None, 0] - other[None, :, 0],
                                        positions[:, None, 1] - other[None, :, 1])
                    nearest = distance.argmin(1)
                    closest = distance[np.arange(len(actions)), nearest]
                    for action_index in np.flatnonzero(closest < self.crossing_radius):
                        key = (line_index, int(action_index))
                        if key in self.hard_crossing:
                            continue
                        action = actions[action_index]
                        if action["action"] >= self.bins:
                            continue
                        color = record.get("color")
                        other_color = self.lines[other_index].get("color")
                        same_color = bool(color and other_color and color == other_color)
                        low_chroma = is_low_chroma(color) and is_low_chroma(other_color)
                        if same_color and not self.crossing_include_same_color:
                            self.crossing_stats["same_color_skipped"] += 1
                            continue
                        position = positions[action_index]
                        pos = action["pos"]
                        own = points[min(pos + 2, len(points) - 1)] - points[max(pos - 2, 0)]
                        index = int(nearest[action_index])
                        tangent = other[min(index + 3, len(other) - 1)] - other[max(index - 3, 0)]
                        own_norm, tangent_norm = np.linalg.norm(own), np.linalg.norm(tangent)
                        if own_norm < 1e-6 or tangent_norm < 1e-6:
                            continue
                        own, tangent = own / own_norm, tangent / tangent_norm
                        if float(own @ tangent) < 0:
                            tangent = -tangent
                        angle = math.degrees(math.acos(float(np.clip(own @ tangent, -1.0, 1.0))))
                        if not self.crossing_min_angle <= angle <= self.crossing_max_angle:
                            self.crossing_stats["angle_skipped"] += 1
                            continue
                        bisector = own + tangent
                        norm = np.linalg.norm(bisector)
                        if norm < 1e-6:
                            continue
                        bisector = bisector / norm
                        future = points[min(action["jump_to"], len(points) - 1)]
                        own_action = self._label(future - position, bisector)
                        other_action = self._label(tangent, bisector)
                        self.crossing_stats["shallow"] += 1
                        if own_action == other_action:
                            self.crossing_stats["ambiguous"] += 1
                            continue
                        repeat = self.crossing_repeat * crossing_angle_weight(
                            angle, self.crossing_angle_weights)
                        if low_chroma:
                            repeat *= self.crossing_low_chroma_weight
                        repeat = max(1, int(round(repeat)))
                        self.hard_crossing[key] = {
                            "position": position.copy(), "heading": bisector,
                            "action": own_action, "angle": angle, "repeat": repeat,
                            "low_chroma": low_chroma, "same_color": same_color,
                        }
                        self.crossing_stats["kept"] += 1
                        self.crossing_stats["same_color_kept"] += int(same_color)
                        self.crossing_stats["low_chroma_kept"] += int(low_chroma)

    def _color_jitter(self, rgb: np.ndarray, generator: random.Random) -> np.ndarray:
        amount = self.color_jitter
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + generator.uniform(-1.0, 1.0) * amount * 180.0) % 180.0
        hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + generator.uniform(-amount, amount)), 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * (1.0 + generator.uniform(-0.5 * amount, 0.5 * amount)), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def __len__(self) -> int:
        return len(self.entries) + len(self.correction_entries)

    def _load_image(self, path: str) -> np.ndarray:
        if not hasattr(self, "_cache"):
            self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        self._cache[path] = image
        if len(self._cache) > CACHE_SIZE:
            self._cache.popitem(last=False)
        return image

    def _load_mask(self, path: str) -> np.ndarray:
        if not hasattr(self, "_mask_cache"):
            self._mask_cache: OrderedDict[str, np.ndarray] = OrderedDict()
        if path in self._mask_cache:
            self._mask_cache.move_to_end(path)
            return self._mask_cache[path]
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(path)
        mask = (mask > 127).astype(np.float32)
        self._mask_cache[path] = mask
        if len(self._mask_cache) > CACHE_SIZE:
            self._mask_cache.popitem(last=False)
        return mask

    def _identity(self, record: dict, correction: dict | None, matrix: np.ndarray) -> np.ndarray:
        """目标线实例掩膜，与 RGB 用同一 crop 矩阵对齐；返回单通道 128x128。"""
        mask_path = record.get("mask")
        if correction is not None:
            # 纠偏样本可能标在另一根线上，必须带自己的线身份，不能借用普通样本的掩膜。
            mask_path = correction.get("mask")
            if mask_path is None:
                raise ValueError("身份通道需要纠偏样本带 mask 字段；探针训练请关闭纠偏")
        elif self.identity_mask_mix > 0 and record.get("mask_truth"):
            # 真值/预测混合：按 epoch 重抽，让同一根线在不同轮次见到两种来源。
            chooser = random.Random(self.seed * 104729 + self.epoch * 7919
                                    + zlib.crc32(record["stem"].encode()))
            if chooser.random() < self.identity_mask_mix:
                mask_path = record["mask_truth"]
        if not mask_path:
            raise ValueError(f"身份通道需要索引带 mask 字段: {record['stem']}")
        return rotate_region(self._load_mask(mask_path), matrix, self.size)[None]

    def _augment_identity(self, identity: np.ndarray, record: dict, position: np.ndarray,
                          matrix: np.ndarray, index: int) -> np.ndarray:
        chooser = random.Random(f"identity-corruption:{self.seed}:{self.epoch}:{index}")
        draw = chooser.random()
        if draw < self.identity_gap:
            # 航向对齐后上方是前进方向，缺口覆盖当前位置附近或前方的局部线段。
            center = self.size // 2 - chooser.randint(-16, 32)
            half_width = chooser.randint(4, 12)
            identity[:, max(0, center - half_width):center + half_width, :] = 0
        elif draw < self.identity_gap + self.identity_neighbor:
            nearest, distance_sq = None, 32.0 ** 2
            for path, points in self._line_masks[record["image"]].items():
                if path == record.get("mask"):
                    continue
                candidate = float(np.square(points - position).sum(axis=1).min())
                if candidate <= distance_sq:
                    nearest, distance_sq = path, candidate
            if nearest is not None:
                replacement = rotate_region(self._load_mask(nearest), matrix, self.size)[None]
                if replacement.any():
                    return replacement
        return identity

    def _start_exit(self, record: dict) -> str | None:
        """离起点最近的出口即本次起点，热图里要排除它，但保留对端。"""
        best, best_distance = None, float("inf")
        origin = record["points_array"][0]
        for item in record["candidates"]:
            if item["endpoint_id"] not in record["exits"]:
                continue
            distance = math.hypot(item["u"] - origin[0], item["v"] - origin[1])
            if distance < best_distance:
                best, best_distance = item["endpoint_id"], distance
        return best

    def _candidate_hint(self, record: dict, matrix: np.ndarray, start_exit: str | None) -> np.ndarray:
        generator = random.Random(self.seed + zlib.crc32(record["stem"].encode()) % 100003)
        candidates = [item for item in record["candidates"]
                      if item["endpoint_id"] != start_exit and item["in_frame"]]
        jitter = self.candidate_jitter if self.training else 0.0
        kept = []
        for item in candidates:
            if self.training and generator.random() < self.candidate_dropout:
                continue
            u = item["u"] + generator.uniform(-jitter, jitter)
            v = item["v"] + generator.uniform(-jitter, jitter)
            kept.append((u, v))
        return hint_map(kept, matrix, self.size)

    @property
    def training(self) -> bool:
        return getattr(self, "_training", True)

    def set_training(self, flag: bool) -> None:
        self._training = flag

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @property
    def resamples_each_epoch(self) -> bool:
        corrections = self.correction_resample and bool(self.corrections)
        identity = self.identity_channel and (
            0 < self.identity_mask_mix < 1 or 0 < self.identity_dropout < 1
            or self.identity_gap > 0 or self.identity_neighbor > 0
        )
        return self.training and (corrections or identity)

    def __getitem__(self, index: int) -> dict:
        extra = index >= len(self.entries)
        if extra:
            line_index, correction_index = self.correction_entries[index - len(self.entries)]
            record = self.lines[line_index]
            action_index = 0
            action = record["actions"][0]
        else:
            line_index, action_index = self.entries[index]
            record = self.lines[line_index]
            action = record["actions"][action_index]
        points = record["points_array"]
        image = self._load_image(record["image"])

        generator = random.Random(self.seed * 7919 + index)
        position = points[action["pos"]].copy()
        heading = heading_at(points, action["pos"])
        label = action["action"]
        gap = 0.0
        history = points[: action["pos"] + 1]
        crossing = None
        correction = None
        used_crossing = False
        if extra:
            correction = self.corrections[record["image"]][correction_index]
        samples = None if extra else self.corrections.get(record["image"])
        if samples and self.training and not self.correction_extra:
            # 固定种子会让同一批纠偏样本被反复抽中、其余永远见不到（实测 v2c 只有
            # 45.7% 的纠偏状态进过训练）。按 epoch 换种子让全部纠偏逐步覆盖。
            # epoch 由训练循环 set_epoch 写入；worker 需每轮重建才能看到新值。
            if self.correction_resample:
                chooser = random.Random(self.seed * 5563 + self.epoch * 1000003 + index * 7919 + 17)
            else:
                chooser = random.Random(self.seed * 5563 + index + 32451)
            if chooser.random() < self.correction_ratio:
                correction = chooser.choice(samples)
                focused = self.focused_corrections.get(record["image"])
                if focused and chooser.random() < self.focused_correction_ratio:
                    correction = chooser.choice(focused)

        if correction is not None:
            position = correction["position"]
            heading = correction["heading"]
            history = correction["path"]
            label, gap = correction["action"], correction["gap"]
        else:
            crossing = (self.hard_crossing.get((line_index, action_index))
                        if self.training and self.crossing_hard else None)
            if crossing is not None and generator.random() < self.crossing_ratio:
                position = crossing["position"].copy()
                heading = crossing["heading"].copy()
                label = crossing["action"]
                used_crossing = True
            elif action["action"] == self.bins:
                gap = float(np.linalg.norm(points[action["jump_to"]] - points[action["pos"]])) / 128.0
            elif (self.training and action["action"] != self.bins + 1
                  and generator.random() < self.perturb_ratio):
                offset = generator.uniform(4.0, 12.0) * generator.choice((-1.0, 1.0))
                normal = np.array([-heading[1], heading[0]])
                shifted = position + normal * offset
                angle = math.radians(generator.uniform(-15.0, 15.0))
                turned = np.array([heading[0] * math.cos(angle) - heading[1] * math.sin(angle),
                                   heading[0] * math.sin(angle) + heading[1] * math.cos(angle)])
                target_index = min(action["jump_to"], len(points) - 1)
                if record["visible"][target_index]:
                    position, heading = shifted, turned
                    label = self._label(points[target_index] - position, heading)
                    if self.perturb_history:
                        history = drifted_history(history, offset, angle)
            elif (self.training and self.backtrack_ratio > 0
                  and action["action"] < self.bins
                  and generator.random() < self.backtrack_ratio):
                # 掉头负样本：path 画 out-and-back 重访尖峰，两种 heading 极性各半。
                # 反向极性标签为转回前进（约 180° 桶）；恢复极性 heading 已朝前、
                # 标签为继续前进。缺恢复半时闭环一次误转后 heading 来回翻、path 自绘
                # 尖峰，逐步命中负样本状态，锁死在每步 180° 的自持循环（v5b 实测）。
                ahead = generator.randint(6, 14)
                end = min(action["pos"] + ahead, len(points) - 1)
                if end > action["pos"] + 1 and all(record["visible"][action["pos"]: end + 1]):
                    base = heading if generator.random() < 0.5 else -heading
                    angle = math.radians(generator.uniform(-8.0, 8.0))
                    heading = np.array([base[0] * math.cos(angle) - base[1] * math.sin(angle),
                                        base[0] * math.sin(angle) + base[1] * math.cos(angle)])
                    history = backtrack_history(points, action["pos"], ahead)
                    target_index = min(action["jump_to"], len(points) - 1)
                    label = self._label(points[target_index] - position, heading)

        matrix = crop_matrix(position, heading, self.size)
        rgb = rotate_image(image, matrix, self.size)
        if self.training and self.color_jitter > 0:
            rgb = self._color_jitter(rgb, generator)
        rgb = rgb.astype(np.float32) / 255.0
        rgb = np.transpose(rgb, (2, 0, 1))

        if used_crossing and self.crossing_path_px > 0:
            # 只保留交点前一小段来线，既标明"哪条是自己"，又避免完整历史路径过强。
            keep = max(2, int(round(self.crossing_path_px / self.step)) + 1)
            history = history[-keep:]

        # 冷启动：起步阶段高概率清空路径通道，逼模型只靠 RGB/热图判断出线方向。
        cold_start = (self.training and not used_crossing and not extra
                      and action_index < self.start_actions
                      and generator.random() < self.cold_start_ratio)
        path_canvas = np.zeros((self.size, self.size), dtype=np.uint8)
        path_points = transform_points(history, matrix)
        # 使用交叉姿态的硬样本必须保留来线短桩，否则红/蓝两条线状态相同、标签相反。
        drop_path = (self.training and not used_crossing
                     and (cold_start or generator.random() < self.path_dropout))
        if len(path_points) >= 2 and not drop_path:
            cv2.polylines(path_canvas, [np.round(path_points).astype(np.int32)],
                          False, 1, 3, lineType=cv2.LINE_8)
        hint = (self._candidate_hint(record, matrix, record["start_exit"]) if correction is None
                else hint_map(correction["candidates"], matrix, self.size))

        channels = [rgb, path_canvas[None].astype(np.float32), hint[None]]
        if self.identity_channel:
            identity = self._identity(record, correction, matrix)
            dropped = False
            if self.training and self.identity_dropout:
                # 独立于动作、纠偏和历史增广的随机流，使配对对照只改变第六通道。
                chooser = random.Random(f"identity-dropout:{self.seed}:{self.epoch}:{index}")
                if chooser.random() < self.identity_dropout:
                    identity.fill(0.0)
                    dropped = True
            if (self.training and correction is None and not dropped
                    and (self.identity_gap or self.identity_neighbor)):
                identity = self._augment_identity(identity, record, position, matrix, index)
            channels.append(identity)
        state = np.concatenate(channels, axis=0)
        sample = {
            "state": torch.from_numpy(state),
            "action": torch.tensor(label, dtype=torch.long),
            "gap": torch.tensor(gap, dtype=torch.float32),
            "stem": record["stem"],
            "pos": action["pos"],
        }
        if self.walk_residual:
            target = (direction_residual(points[action["jump_to"]] - position, heading,
                                         label, self.bins)
                      if label < self.bins else (0.0, 1.0))
            sample["walk_residual"] = torch.tensor(target, dtype=torch.float32)
        if self.future_horizon:
            sample["future"] = (
                torch.tensor(correction["future"], dtype=torch.float32) if correction is not None
                else torch.from_numpy(
                    future_waypoints(points, action["pos"], matrix, self.future_horizon, self.size)))
        return sample


class GroupedSampler(torch.utils.data.Sampler[int]):
    """按图片分组采样：同一张图的样本相邻，解码 1277 张 PNG 就够跑完一轮。

    随机按样本打散时，每个 worker 的 LRU 缓存几乎不命中，一轮要解码几十万次；
    分组后一轮只解码一次每张图。
    """

    def __init__(self, dataset: "TraceDataset", seed: int = 0):
        self.groups: dict[int, list[int]] = {}
        entries = len(dataset.entries)
        for index in range(len(dataset)):
            if index < entries:
                line_index = dataset.entries[index][0]
            else:
                line_index = dataset.correction_entries[index - entries][0]
            self.groups.setdefault(line_index, []).append(index)
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        generator = random.Random(self.seed + self.epoch)
        self.epoch += 1
        order = list(self.groups)
        generator.shuffle(order)
        for line_index in order:
            indices = self.groups[line_index][:]
            generator.shuffle(indices)
            yield from indices

    def __len__(self) -> int:
        return sum(len(items) for items in self.groups.values())


def make_loader(index_path: Path, batch_size: int = 256, workers: int = 8,
                training: bool = True, **kwargs):
    dataset = TraceDataset(index_path, **kwargs)
    dataset.set_training(training)
    # 依赖 epoch 的采样需要重建 worker，以读取主进程的 dataset.epoch。
    persistent = workers > 0 and not dataset.resamples_each_epoch
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=training, num_workers=workers,
        pin_memory=True, persistent_workers=persistent, drop_last=training,
    ), dataset


def class_weights(jump_weight: float = 3.0, terminate_weight: float = 1.5) -> torch.Tensor:
    weights = torch.ones(ACTIONS)
    weights[JUMP] = jump_weight
    weights[TERMINATE] = terminate_weight
    return weights
