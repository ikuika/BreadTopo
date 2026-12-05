"""冻结 encoder 后的未来路径预测头：目标构造、网络与对比指标。

目标是当前 crop 内未来 K 个动作步（8px 步长）的归一化坐标，坐标原点是 crop
中心（即当前位置），heading 已转到正上方，所以第一个 waypoint 的方向可以直接
换算成与动作头同口径的方向桶。

只训练这个头时 encoder 与原动作头逐位不变，因此同一批 val 样本上"动作头
top-1"与"路径头隐含方向桶"可以直接比较。
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .geometry import CROP_SIZE, transform_points

FUTURE_PATH_VERSION = "future-path-waypoints-v1"
HIT_THRESHOLDS_PX = (8.0, 16.0)
WAYPOINT_ADVANCE = 2  # 4px 网格上的 8px 动作步长


def future_waypoints(points: np.ndarray, pos: int, matrix: np.ndarray, horizon: int,
                     size: int = CROP_SIZE, advance: int = WAYPOINT_ADVANCE) -> np.ndarray:
    """未来 horizon 个动作步在当前 crop 里的归一化坐标，形状 (horizon, 2)。

    超出线尾的 waypoint 停在线尾终点：路径在那里终止，与 terminate 动作同义。
    """
    if horizon < 1:
        raise ValueError(f"horizon 必须为正，收到 {horizon}")
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0:
        raise ValueError("未来路径目标需要非空折线")
    index = np.minimum(pos + advance * np.arange(1, horizon + 1), len(points) - 1)
    crop = transform_points(points[index], matrix)
    return ((crop - size / 2.0) / (size / 2.0)).astype(np.float32)


def future_waypoints_along(points: np.ndarray, along: float, matrix: np.ndarray,
                           horizon: int, size: int = CROP_SIZE,
                           advance_px: float = 8.0) -> np.ndarray:
    """从折线上的弧长里程 ``along`` 起每 8px 取一个未来点，返回 crop 归一化坐标。

    ``future_waypoints`` 按 4px 网格的索引取点，只适用于状态本身在真值折线上的
    样本。DAgger 纠偏状态偏离真值线，只能用投影里程向前取未来点；目标仍以当前
    crop 中心为原点，因此第一个 waypoint 会携带横向回到真值线的偏移。
    """
    if horizon < 1:
        raise ValueError(f"horizon 必须为正，收到 {horizon}")
    points = np.asarray(points, dtype=np.float32)
    if len(points) == 0:
        raise ValueError("未来路径目标需要非空折线")
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    positions = np.clip(float(along) + advance_px * np.arange(1, horizon + 1),
                        0.0, float(arc[-1]))
    target = np.stack([np.interp(positions, arc, points[:, axis]) for axis in range(2)],
                      axis=1)
    crop = transform_points(target, matrix)
    return ((crop - size / 2.0) / (size / 2.0)).astype(np.float32)


class FuturePathHead(nn.Module):
    """从冻结的 256 维 embedding 回归未来 waypoint。"""

    def __init__(self, in_features: int = 256, horizon: int = 4, hidden: int = 256):
        super().__init__()
        self.horizon = horizon
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden),
            nn.SiLU(inplace=True),
            nn.Linear(hidden, 2 * horizon),
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        return self.net(embedding).view(-1, self.horizon, 2)


def joint_parameter_groups(model: nn.Module, head: nn.Module | None, encoder_lr: float,
                           head_lr: float, weight_decay: float = 0.0) -> list[dict]:
    """联合训练的参数组：body+读出头用小 lr，action/gap/路径头用基准 lr。

    ``model.named_parameters()`` 里 body 与 head 是以 ``body.`` / ``head.`` 开头的
    预训练 encoder，其余（action、gap）与新建的路径头一起从头适应漂移后的特征。

    ``head=None`` 用于不建路径头的 BC-only 臂；被冻结（``requires_grad=False``）
    的参数（如 Path-only 臂的 action/gap）不进入任何参数组，避免优化器空转。
    """
    groups = {"encoder": [], "decoder": []}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        key = "encoder" if name.startswith(("body.", "head.")) else "decoder"
        groups[key].append(parameter)
    if head is not None:
        groups["decoder"].extend(head.parameters())
    return [
        {"params": groups["encoder"], "lr": encoder_lr, "weight_decay": weight_decay},
        {"params": groups["decoder"], "lr": head_lr, "weight_decay": weight_decay},
    ]


def implied_bins(offsets: torch.Tensor, bins: int) -> torch.Tensor:
    """crop 坐标（heading 朝上，即 v 减小）下的偏移 -> 与 direction_bin 同口径的方向桶。"""
    angles = torch.atan2(offsets[..., 1], offsets[..., 0]) + math.pi / 2.0
    relative = (angles + math.pi) % (2.0 * math.pi) - math.pi
    return torch.round(relative / (2.0 * math.pi / bins)).long() % bins


def action_walk_accuracy(logits: torch.Tensor, labels: torch.Tensor, bins: int) -> float:
    """动作头在走线样本（方向桶，不含 jump/terminate）上的 top-1 准确率。"""
    walk = labels < bins
    if not bool(walk.any()):
        return 0.0
    return float((logits.argmax(1)[walk] == labels[walk]).float().mean())


def landing_scores(error_px: torch.Tensor) -> dict:
    """逐 waypoint 的像素误差与命中率；error_px 形状 (N, horizon)，单位像素。

    动作头滚动与路径头直接预测都用它聚合，保证两侧口径一致。
    """
    horizon = error_px.shape[1]
    scores = {
        "mae_px": [round(float(error_px[:, step].mean()), 3) for step in range(horizon)],
    }
    for threshold in HIT_THRESHOLDS_PX:
        within = error_px <= threshold
        scores[f"hit@{threshold:g}px"] = [round(float(within[:, step].float().mean()), 4)
                                          for step in range(horizon)]
        scores[f"all_hit@{threshold:g}px"] = round(float(within.all(1).float().mean()), 4)
    return scores


def path_scores(prediction: torch.Tensor, target: torch.Tensor, labels: torch.Tensor,
                bins: int, size: int = CROP_SIZE) -> dict:
    """路径头指标：走线方向准确率、逐 waypoint 像素误差与命中率。

    prediction/target 形状 (N, horizon, 2)，labels 是专家动作标签。命中率按像素
    阈值判定，方向准确率只统计走线样本（首步 waypoint 对这些样本恒为真实点）。
    """
    error_px = torch.linalg.vector_norm((prediction - target) * (size / 2.0), dim=-1)
    walk = labels < bins
    return {
        "count": int(len(labels)),
        "walk_count": int(walk.sum()),
        "path_dir_acc": float((implied_bins(prediction[walk, 0], bins) == labels[walk])
                              .float().mean()) if bool(walk.any()) else 0.0,
        **landing_scores(error_px),
    }


def _relative_angles(offsets: torch.Tensor) -> torch.Tensor:
    """偏移相对"正前方"（crop 里 v 减小方向）的带符号角，范围 [-pi, pi)。"""
    return (torch.atan2(offsets[..., 1], offsets[..., 0]) + math.pi / 2.0
            + math.pi) % (2.0 * math.pi) - math.pi


def _wrapped(angles: torch.Tensor) -> torch.Tensor:
    return (angles + math.pi) % (2.0 * math.pi) - math.pi


def bin_center_offsets(action_bin: torch.Tensor, bins: int) -> torch.Tensor:
    """动作桶中心对应的单位偏移，crop 坐标（heading 朝上）。"""
    angle = action_bin.float() * (2.0 * math.pi / bins)
    return torch.stack([torch.sin(angle), -torch.cos(angle)], dim=-1)


def direction_error_deg(offsets: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """两个偏移向量之间的夹角绝对值（度）；两者都从同一原点出发。"""
    return _wrapped(_relative_angles(offsets) - _relative_angles(reference)).abs() * 180.0 / math.pi


def within_one_bin(candidate: torch.Tensor, truth: torch.Tensor, bins: int) -> float:
    """预测桶与真值桶的环形距离不超过 1 的比例。"""
    if len(truth) == 0:
        return 0.0
    delta = (candidate - truth).abs() % bins
    return round(float((torch.minimum(delta, bins - delta) <= 1).float().mean()), 4)


def direction_scores(prediction: torch.Tensor, target: torch.Tensor, logits: torch.Tensor,
                     labels: torch.Tensor, bins: int) -> dict:
    """走线样本上两个头的方向对照：±1 桶内比例与角度误差（度）。

    动作头直接输出量化桶，路径头由首步 waypoint 换算；8px 半径上很小的横向误差
    就会跨桶，因此同时给出不受桶边界影响的连续角度误差。
    """
    walk = labels < bins
    if not bool(walk.any()):
        return {"action_within_one_bin": 0.0, "path_within_one_bin": 0.0,
                "action_angle_mae_deg": 0.0, "path_angle_mae_deg": 0.0}
    truth = labels[walk]
    action_bin = logits[walk].argmax(1)
    path_bin = implied_bins(prediction[walk, 0], bins)
    return {
        "action_within_one_bin": within_one_bin(action_bin, truth, bins),
        "path_within_one_bin": within_one_bin(path_bin, truth, bins),
        "action_angle_mae_deg": round(float(direction_error_deg(
            bin_center_offsets(action_bin, bins), target[walk, 0]).mean()), 3),
        "path_angle_mae_deg": round(float(direction_error_deg(
            prediction[walk, 0], target[walk, 0]).mean()), 3),
    }
