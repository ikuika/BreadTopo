"""追踪策略网络：stride 8 的特征图 + 以当前位置为中心的空间读出。

不使用全局平均池化——5px 的线在 1/16 特征图上不足 1 像素，池化后方向信息
会彻底消失（分割与端点对分类器都栽在这一点）。这里保留 16x16 网格，
只取中心 5x5 区域（对应原图约 ±20px）再接分类头。
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .geometry import ACTIONS, CROP_SIZE
from .checkpoint import validate_checkpoint_schema
from .rl_policy import ONLINE_RL_VERSION, RL_VERSION, q_head


def _block(in_channels: int, out_channels: int, stride: int = 1, dilation: int = 1) -> nn.Sequential:
    padding = dilation
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=padding, dilation=dilation),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


class TracePolicy(nn.Module):
    def __init__(self, in_channels: int = 5, hidden: int = 128, center: int = 5,
                 classes: int = ACTIONS):
        super().__init__()
        self.body = nn.Sequential(
            _block(in_channels, 32, stride=2),   # 64
            _block(32, 64, stride=2),            # 32
            _block(64, hidden, stride=2),        # 16
            _block(hidden, hidden, dilation=2),  # 16，感受野扩到约 60px
        )
        self.center = center
        self.head = nn.Sequential(
            nn.Linear(hidden * center * center, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.action = nn.Linear(256, classes)
        self.gap = nn.Linear(256, 1)

    @property
    def input_channels(self) -> int:
        return self.body[0][0].in_channels

    def encode(self, state: torch.Tensor) -> torch.Tensor:
        features = self.body(state)
        size = features.shape[-1]
        offset = (size - self.center) // 2
        patch = features[:, :, offset:offset + self.center, offset:offset + self.center]
        return self.head(patch.flatten(1))

    def predict(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.action(embedding), self.gap(embedding).squeeze(-1)

    def forward(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.predict(self.encode(state))

    def add_walk_residual(self) -> None:
        self.walk_residual = nn.Linear(self.action.in_features, 2).to(self.action.weight)
        with torch.no_grad():
            self.walk_residual.weight.zero_()
            self.walk_residual.bias.copy_(self.action.weight.new_tensor([0.0, 1.0]))


class RecurrentTracePolicy(TracePolicy):
    def __init__(self, classes: int = ACTIONS, gru_hidden: int = 128, in_channels: int = 5,
                 center: int = 5):
        super().__init__(in_channels=in_channels, classes=classes, center=center)
        self.gru = nn.GRU(256, gru_hidden, batch_first=True)
        self.history_projection = nn.Linear(gru_hidden, 256)
        # Warm start with the same predictions as the pretrained CNN.
        nn.init.zeros_(self.history_projection.weight)
        nn.init.zeros_(self.history_projection.bias)

    def forward(self, state: torch.Tensor,
                lengths: list[int] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        if lengths is None:
            action, gap, _ = self.step(state)
            return action, gap
        embedding = self.encode(state)
        padded = pad_sequence(embedding.split(lengths), batch_first=True)
        history, _ = self.gru(padded)
        valid = torch.arange(padded.size(1), device=state.device)[None, :] < (
            torch.tensor(lengths, device=state.device)[:, None]
        )
        return self.predict(embedding + self.history_projection(history[valid]))

    def step(self, state: torch.Tensor, memory: torch.Tensor | None = None
             ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        embedding = self.encode(state)
        history, memory = self.gru(embedding[:, None], memory)
        action, gap = self.predict(embedding + self.history_projection(history[:, 0]))
        return action, gap, memory


class TraceActionValues(TracePolicy):
    """Learn the discrete Q values, leaving the BC jump regressor separate."""

    def __init__(self, in_channels: int, classes: int):
        super().__init__(in_channels=in_channels, classes=classes)
        del self.gap

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.action(self.encode(state))

    @classmethod
    def initialized_from(cls, policy: TracePolicy, frozen: bool):
        model = cls(policy.input_channels, policy.action.out_features)
        source = policy.state_dict()
        model.load_state_dict({key: source[key] for key in model.state_dict()})
        with torch.no_grad():
            model.action.weight.mul_(0.05)
            model.action.bias.mul_(0.05)
        if frozen:
            model.body.requires_grad_(False)
            model.head.requires_grad_(False)
        # Keep batch normalization statistics and dropout behavior aligned in both arms.
        return model.eval()


def widen_input(state: dict, in_channels: int) -> dict:
    """把旧检查点的首个卷积扩到 in_channels，新增输入通道权重置零。

    零权重让初始输出与旧检查点逐位一致，微调起点不漂移。
    """
    weight = state.get("body.0.0.weight")
    if weight is None or weight.shape[1] == in_channels:
        return state
    if weight.shape[1] > in_channels:
        raise ValueError(f"检查点输入通道 {weight.shape[1]} 多于模型的 {in_channels}")
    extra = torch.zeros(weight.shape[0], in_channels - weight.shape[1], *weight.shape[2:],
                        dtype=weight.dtype)
    return {**state, "body.0.0.weight": torch.cat([weight, extra], dim=1)}


def widen_head_window(state: dict, center: int, hidden: int = 128) -> dict:
    """把旧检查点的中心读出窗口换成 center×center。

    窗口变大时把旧权重放进新窗口的中心、四周补零：外圈权重为零，初始输出
    与旧检查点等价（差异只在浮点累加顺序，约 1e-9），训练再从零开始启用外圈。
    窗口变小时只保留中心区域，函数本身会改变，只能当作近似初始化。
    """
    weight = state.get("head.0.weight")
    if weight is None:
        return state
    if weight.shape[1] % hidden != 0:
        raise ValueError(f"分类头输入维度 {weight.shape[1]} 与 hidden={hidden} 不兼容")
    rows = weight.shape[0]
    columns = weight.shape[1] // hidden
    old = int(round(columns ** 0.5))
    if old * old != columns:
        raise ValueError(f"旧窗口面积 {columns} 不是完全平方数")
    if old == center:
        return state
    kernel = weight.reshape(rows, hidden, old, old)
    if center > old:
        widened = torch.zeros(rows, hidden, center, center, dtype=weight.dtype)
        offset = (center - old) // 2
        widened[:, :, offset:offset + old, offset:offset + old] = kernel
    else:
        offset = (old - center) // 2
        widened = kernel[:, :, offset:offset + center, offset:offset + center]
    return {**state, "head.0.weight": widened.reshape(rows, -1)}


def widen_action_head(state: dict, old_bins: int, new_bins: int,
                      hidden: int = 256) -> dict:
    """把动作头加宽到两倍桶数（如 16→32、32→64）：偶数新桶照搬旧桶，奇数新桶取相邻两桶平均。

    新桶 2k 的角度恰为旧桶 k，权重与 bias 完全复制；新桶 2k+1 落在第 k 与
    k+1 个旧方向之间，取两行平均。平均后的 logit 不超过相邻两行的较大者，
    因此初始化时 argmax 仍落在原旧桶对应的偶数行（并列时取较小索引），
    闭环起点选择与旧检查点逐一对应。jump/terminate 行原样搬到末尾。
    """
    if old_bins == new_bins:
        return state
    if new_bins != 2 * old_bins:
        raise ValueError(f"动作头只支持 ×2 加宽（如 16→32、32→64），收到 {old_bins}→{new_bins}")
    weight = state.get("action.weight")
    bias = state.get("action.bias")
    if weight is None or bias is None:
        return state
    if weight.shape[0] != old_bins + 2 or weight.shape[1] != hidden:
        raise ValueError(f"动作头形状 {tuple(weight.shape)} 与 {old_bins} 桶/宽度 {hidden} 不符")
    widen_weight = weight.new_zeros((new_bins + 2, weight.shape[1]))
    widen_bias = bias.new_zeros(new_bins + 2)
    for index in range(old_bins):
        following = (index + 1) % old_bins
        widen_weight[2 * index] = weight[index]
        widen_weight[2 * index + 1] = (weight[index] + weight[following]) / 2.0
        widen_bias[2 * index] = bias[index]
        widen_bias[2 * index + 1] = (bias[index] + bias[following]) / 2.0
    widen_weight[new_bins] = weight[old_bins]
    widen_weight[new_bins + 1] = weight[old_bins + 1]
    widen_bias[new_bins] = bias[old_bins]
    widen_bias[new_bins + 1] = bias[old_bins + 1]
    return {**state, "action.weight": widen_weight, "action.bias": widen_bias}


def policy_from_checkpoint(checkpoint: dict) -> tuple[TracePolicy, int]:
    validate_checkpoint_schema(checkpoint)
    bins = int(checkpoint.get("bins", ACTIONS - 2))
    hidden = int(checkpoint.get("gru_hidden", 0))
    in_channels = int(checkpoint.get("in_channels", 5))
    # 旧检查点没有 center 字段，按 5 重建才能逐位加载。
    center = int(checkpoint.get("center", 5))
    model = (RecurrentTracePolicy(classes=bins + 2, gru_hidden=hidden, in_channels=in_channels,
                                  center=center)
             if hidden else TracePolicy(classes=bins + 2, in_channels=in_channels, center=center))
    model.load_state_dict(checkpoint["model"])
    rl = checkpoint.get("rl")
    if "walk_residual" in checkpoint:
        if hidden or rl is not None:
            raise ValueError("桶内残差检查点只支持 CNN BC")
        model.add_walk_residual()
        model.walk_residual.load_state_dict(checkpoint["walk_residual"])
    if rl is not None:
        if hidden or rl["version"] not in (RL_VERSION, ONLINE_RL_VERSION):
            raise ValueError("不支持的 BC 强化学习检查点")
        if rl["version"] == ONLINE_RL_VERSION:
            model.continuation_q = TraceActionValues(in_channels, bins + 2)
            model.continuation_q.load_state_dict(rl["q_model"])
            model.shared_q_encoder = all(
                torch.equal(value, rl["q_model"][key])
                for key, value in checkpoint["model"].items()
                if key.startswith(("body.", "head."))
            )
        else:
            model.recovery_q = q_head(bins + 2)
            model.recovery_q.load_state_dict(rl["head"])
    return model, bins


def load_policy(path: str | Path, *, weights_only: bool = True) -> tuple[TracePolicy, int]:
    """Load a file on CPU and reconstruct the BC policy and action vocabulary."""
    return policy_from_checkpoint(torch.load(path, map_location="cpu", weights_only=weights_only))


if __name__ == "__main__":
    model = TracePolicy()
    total = sum(parameter.numel() for parameter in model.parameters())
    output, gap = model(torch.zeros(2, 5, CROP_SIZE, CROP_SIZE))
    assert output.shape == (2, ACTIONS) and gap.shape == (2,)
    print(f"TracePolicy ok, params={total/1e6:.2f}M")
