"""Small Double DQN head over the frozen BC policy's ranked actions."""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .geometry import CROP_SIZE

RANK_COUNT = 3
HISTORY_STEPS = 4
ALTERNATIVE_FLOOR = 0.05
Q_MARGIN = 0.10
RL_VERSION = "bc-ranked-double-dqn-v1"
ONLINE_RL_VERSION = "bc-online-full-action-double-dqn-v1"


def q_head(classes: int) -> nn.Module:
    return nn.Sequential(nn.Linear(256 + classes + 1 + 3 * HISTORY_STEPS, 128),
                         nn.LayerNorm(128), nn.SiLU(), nn.Linear(128, RANK_COUNT))


def ranked_actions(probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-probabilities, axis=1, kind="stable")[:, :RANK_COUNT]
    legal = np.take_along_axis(probabilities, order, axis=1) >= ALTERNATIVE_FLOOR
    legal[:, 0] = True
    return order, legal


def features(embedding: np.ndarray, probabilities: np.ndarray, gaps: np.ndarray,
             tracks: list[dict]) -> np.ndarray:
    recent = np.zeros((len(tracks), HISTORY_STEPS, 3), dtype=np.float32)
    for index, track in enumerate(tracks):
        moves = np.diff(track["path"][-(HISTORY_STEPS + 1):], axis=0)
        if len(moves):
            heading = track["heading"]
            normal = np.array([-heading[1], heading[0]])
            recent[index, -len(moves):] = np.column_stack(
                (moves @ heading / 64, moves @ normal / 64, np.ones(len(moves))))
    normalized = embedding / np.maximum(np.linalg.norm(embedding, axis=1, keepdims=True), 1e-6)
    return np.concatenate((normalized, probabilities, gaps[:, None] / CROP_SIZE,
                           recent.reshape(len(tracks), -1)), axis=1).astype(np.float32)


def greedy_ranks(values: np.ndarray, legal: np.ndarray, margin: float = Q_MARGIN) -> np.ndarray:
    masked = np.where(legal, values, -np.inf)
    ranks = masked.argmax(axis=1)
    advantage = masked[np.arange(len(ranks)), ranks] - values[:, 0]
    return np.where(advantage > margin, ranks, 0)


def double_dqn_target(rewards: torch.Tensor, done: torch.Tensor, legal: torch.Tensor,
                      online: torch.Tensor, target: torch.Tensor, gamma: float) -> torch.Tensor:
    choice = online.masked_fill(~legal, -torch.inf).argmax(dim=1, keepdim=True)
    bootstrap = target.gather(1, choice).squeeze(1)
    return rewards + gamma * torch.where(done, 0.0, bootstrap)
