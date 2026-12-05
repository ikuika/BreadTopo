"""Features and small shared-endpoint MLP for Stage 2 mask transfer."""

import math

import numpy as np
import torch
from torch import nn

FEATURE_VERSION = "bc-stage2-pair-features-v1"
ENDPOINT_DIM = 12
PAIR_DIM = 11


def _direction(endpoint):
    start = np.array([endpoint["exit_u"], endpoint["exit_v"]])
    box = endpoint.get("box")
    if box is None:
        return start, np.zeros(2)
    delta = start - np.asarray(box).reshape(2, 2).mean(axis=0)
    return start, delta / max(1e-6, np.linalg.norm(delta))


def _support(mask, start, direction):
    if mask is None:
        return [0.0, 0.0]
    height, width = mask.shape
    covered = []
    for distance in (0, 4, 8, 12, 16):
        x, y = np.rint(start + distance * direction).astype(int)
        x0, x1 = max(0, x - 4), min(width, x + 5)
        y0, y1 = max(0, y - 4), min(height, y + 5)
        covered.append(float(x0 < x1 and y0 < y1 and mask[y0:y1, x0:x1].any()))
    return [covered[0], sum(covered[1:]) / 4]


def features(endpoints, identity, directed, forward, backward, degrees):
    a, b = forward["start"], forward["end"]
    mask = identity[a]

    def encode(start, target):
        endpoint = endpoints[start]
        point, direction = _direction(endpoint)
        own = identity.get(start)
        alternate = [edge["score"] for (i, j), edge in directed.items()
                     if i == start and j != target]
        same = directed.get((start, target))
        return [float(own is not None), *_support(own, point, direction),
                *_support(mask, point, direction), float(same is not None),
                same["score"] if same else 0.0, float(bool(alternate)),
                max(alternate, default=0.0), math.log1p(degrees[start]),
                *direction.tolist()]

    def arrival_cos(trace, target):
        path = np.asarray(trace["path"])
        if len(path) < 2:
            return 0.
        _, axis = _direction(endpoints[target])
        motion = path[-1] - path[max(0, len(path) - 4)]
        return float(-motion.dot(axis) / max(1e-6, np.linalg.norm(motion)))

    first, second = (np.asarray(t["path"]) for t in (forward, backward))
    distances = np.linalg.norm(first[:, None] - second[None, :], axis=-1)
    a_features, b_features = encode(a, b), encode(b, a)
    pair = [
        forward["score"], backward["score"], forward["distance"] / 8,
        backward["distance"] / 8, arrival_cos(forward, b), arrival_cos(backward, a),
        *(float(np.quantile(distances.min(axis=axis), 0.9)) / 12 for axis in (0, 1)),
        math.log1p(len(first)) / 6, math.log1p(len(second)) / 6,
        backward["score"] - b_features[8] if b_features[7] else 0.0,
    ]
    return a_features, b_features, pair


class Stage2PairScorer(nn.Module):
    """Encode endpoints with shared weights while retaining donor/receiver order."""

    def __init__(self):
        super().__init__()
        self.endpoint = nn.Sequential(nn.Linear(ENDPOINT_DIM, 32), nn.ReLU(),
                                      nn.Linear(32, 32), nn.ReLU())
        self.pair = nn.Sequential(nn.Linear(96 + PAIR_DIM, 64), nn.ReLU(),
                                  nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, donor, receiver, pair):
        a, b = self.endpoint(donor), self.endpoint(receiver)
        return self.pair(torch.cat((a, b, (a - b).abs(), pair), dim=-1)).squeeze(-1)

    @torch.inference_mode()
    def probabilities(self, rows):
        if not rows:
            return []
        tensors = [torch.tensor(items, dtype=torch.float32) for items in zip(*rows)]
        return self(*tensors).sigmoid().tolist()


def load_scorer(path, *, upstream=None):
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob.get("feature_version") != FEATURE_VERSION:
        raise ValueError(f"Stage 2 scorer needs feature version {FEATURE_VERSION}")
    if upstream is not None and blob.get("upstream") != upstream:
        raise ValueError("Stage 2 scorer upstream policy, pose or segmentation weights do not match")
    model = Stage2PairScorer()
    model.load_state_dict(blob["state_dict"])
    return model.eval()
