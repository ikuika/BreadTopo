"""训练 BC 追踪策略（单步动作分类）。

指标按类别不均衡设计：正前方占 92%，准确率没有意义，主指标用 balanced accuracy、
jump 的 P/R 与 gap 的 MAE。数据按场景组划分：group 6 = val，7 = test。

用法（仓库根目录）：
    PYTHONPATH=jumper-vision/tools python -m bc.train \
        --index data/bc_index.jsonl --epochs 25 --batch 256 --workers 8
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from itertools import islice
from pathlib import Path

# torch 必须先于 cv2 导入：cv2 先行时 DataLoader worker 会被绑到单个 CPU 核
# （云端实测 12 个 worker 全挤在一核，GPU 利用率归零）。
import torch
import cv2
from torch.utils.data import DataLoader

from .dataset import GroupedSampler, TraceDataset, parse_crossing_angle_weights
from .geometry import ACTION_DIRS
from .index_splits import split_index
from .checkpoint import (
    MASK_INPUT_CHOICES, check_init_mask_input, ensure_checkpoint_schema,
    make_policy_checkpoint, validate_checkpoint_schema,
)
from .model import TracePolicy, policy_from_checkpoint, widen_action_head, widen_head_window, widen_input


def lr_factor(epoch: int, epochs: int, warmup_epochs: int = 0) -> float:
    """线性 warmup 到基准 lr，随后余弦退火到 0；warmup 为 0 时与旧余弦日程一致。

    逐轮粒度下从 lr/(N+1) 起步，第 N 轮达到基准 lr：N=1 时首轮为 lr/2。
    """
    if warmup_epochs > 0:
        if epoch < warmup_epochs:
            return (epoch + 1) / (warmup_epochs + 1)
        progress = (epoch - warmup_epochs) / max(1, epochs - warmup_epochs)
        return 0.5 * (1.0 + math.cos(math.pi * progress))
    return 0.5 * (1.0 + math.cos(math.pi * epoch / max(1, epochs)))


def _loader(index: Path, batch: int, workers: int, training: bool, bins: int = ACTION_DIRS,
            perturb_history: bool = True, corrections: Path | None = None,
            correction_ratio: float = 0.35, focused_correction_ratio: float = 0.0,
            correction_resample: bool = True, identity_channel: bool = False,
            seed: int = 0, **kwargs) -> DataLoader:
    dataset = TraceDataset(index, bins=bins, perturb_history=perturb_history,
                           corrections=corrections, correction_ratio=correction_ratio,
                           focused_correction_ratio=focused_correction_ratio,
                           correction_resample=correction_resample,
                           identity_channel=identity_channel, seed=seed, **kwargs)
    dataset.set_training(training)
    sampler = GroupedSampler(dataset, seed=seed) if training else None
    # 纠偏或身份掩膜来源随 epoch 变化时，worker 需要读取最新的 dataset.epoch。
    persistent = workers > 0 and not dataset.resamples_each_epoch
    return DataLoader(dataset, batch_size=batch, shuffle=False, sampler=sampler,
                      num_workers=workers, pin_memory=True,
                      persistent_workers=persistent, drop_last=training,
                      generator=torch.Generator().manual_seed(seed))


def _new_accumulator(device: str, classes: int) -> dict:
    return {
        "loss": 0.0,
        "count": 0,
        "correct": torch.zeros(classes, device=device),
        "total": torch.zeros(classes, device=device),
        "jump_ok": 0.0,
        "jump_pred": 0.0,
        "gap_error": 0.0,
        "gap_count": 0.0,
    }


def _accumulate(accumulator: dict, logits: torch.Tensor, gap: torch.Tensor,
                batch: dict, weights: torch.Tensor, jump_index: int) -> None:
    """按类别累计混淆计数；balanced accuracy 必须全局逐类算，
    按 batch 平均会被"一个 batch 只含少数类"系统性抬高。"""
    label = batch["action"].to(logits.device)
    target_gap = batch["gap"].to(logits.device)
    prediction = logits.argmax(1)
    hits = (prediction == label).float()
    classes = accumulator["correct"].numel()
    accumulator["correct"] += torch.zeros(classes, device=label.device).scatter_add_(0, label, hits)
    accumulator["total"] += torch.zeros(classes, device=label.device).scatter_add_(
        0, label, torch.ones_like(hits))
    accumulator["loss"] += float(torch.nn.functional.cross_entropy(logits, label, weight=weights)) * len(label)
    accumulator["count"] += len(label)
    jump_mask = label == jump_index
    if jump_mask.any():
        accumulator["gap_error"] += float((gap[jump_mask] - target_gap[jump_mask]).abs().sum())
        accumulator["gap_count"] += float(jump_mask.sum())
    predicted_jump = prediction == jump_index
    if predicted_jump.any():
        accumulator["jump_pred"] += float(predicted_jump.sum())
        accumulator["jump_ok"] += float((label[predicted_jump] == jump_index).sum())


def _summarize(accumulator: dict, jump_index: int, terminate_index: int, head_min: int = 50) -> dict:
    total = accumulator["total"]
    present = total > 0
    recalls = accumulator["correct"][present] / total[present]
    head = total >= head_min
    head_recalls = accumulator["correct"][head] / total[head]
    return {
        "loss": accumulator["loss"] / max(1, accumulator["count"]),
        "acc": float(accumulator["correct"].sum() / total.sum().clamp_min(1)),
        "balanced": float(recalls.mean()) if len(recalls) else 0.0,
        # 只统计样本数 >= head_min 的类：极稀有方向（如 1-3 个验证样本）会让全类
        # macro 失真，主指标用 balanced_head。
        "balanced_head": float(head_recalls.mean()) if len(head_recalls) else 0.0,
        "head_classes": int(head.sum()),
        "jump_recall": float(accumulator["correct"][jump_index] / total[jump_index].clamp_min(1)),
        "jump_precision": accumulator["jump_ok"] / max(1.0, accumulator["jump_pred"]),
        "terminate_recall": float(accumulator["correct"][terminate_index]
                                  / total[terminate_index].clamp_min(1)),
        "gap_mae": accumulator["gap_error"] / max(1.0, accumulator["gap_count"]),
    }


def evaluate(model: TracePolicy, loader: DataLoader, weights: torch.Tensor,
             device: str, jump_index: int, terminate_index: int) -> dict:
    model.eval()
    accumulator = _new_accumulator(device, len(weights))
    with torch.no_grad():
        for batch in loader:
            state = batch["state"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits, gap = model(state)
            _accumulate(accumulator, logits.float(), gap.float(), batch, weights, jump_index)
    return _summarize(accumulator, jump_index, terminate_index)


def _train_walk_residual(options, train_loader, val_loader, checkpoint: dict) -> None:
    model, bins = policy_from_checkpoint(checkpoint)
    model.requires_grad_(False).to(options.device, memory_format=torch.channels_last).eval()
    model.add_walk_residual()
    head = model.walk_residual
    optimizer = torch.optim.AdamW(head.parameters(), lr=options.lr)
    history = []
    best = math.inf
    for epoch in range(options.epochs):
        started = time.time()
        train_loader.dataset.set_epoch(epoch)
        train_walks = 0
        for batch in islice(train_loader, options.walk_residual_batches):
            is_walk = batch["action"] < bins
            if not is_walk.any():
                continue
            with torch.no_grad():
                embedding = model.encode(batch["state"][is_walk].to(
                    options.device, memory_format=torch.channels_last))
            target = batch["walk_residual"][is_walk].to(options.device)
            train_walks += len(target)
            optimizer.zero_grad(set_to_none=True)
            torch.nn.functional.mse_loss(head(embedding), target).backward()
            optimizer.step()
        totals = torch.zeros(3, device=options.device)
        with torch.no_grad():
            for batch in val_loader:
                embedding = model.encode(batch["state"].to(
                    options.device, memory_format=torch.channels_last))
                action = batch["action"].to(options.device)
                same_bucket = (action < bins) & (model.action(embedding).argmax(1) == action)
                target = batch["walk_residual"].to(options.device)
                actual = torch.atan2(target[:, 0], target[:, 1])
                fitted = head(embedding)
                residual = torch.atan2(fitted[:, 0], fitted[:, 1]).clamp(-math.pi / bins, math.pi / bins)
                totals += torch.stack((same_bucket.sum(), (actual.abs() * same_bucket).sum(),
                                       ((residual - actual).abs() * same_bucket).sum()))
        count, quantized_error, residual_error = totals.tolist()
        if count == 0:
            raise ValueError("验证集没有选对方向桶的普通步")
        record = {"epoch": epoch, "seconds": round(time.time() - started, 1),
                  "train_walks": train_walks,
                  "same_bucket_walks": int(count),
                  "quantized_mae_deg": math.degrees(quantized_error / count),
                  "residual_mae_deg": math.degrees(residual_error / count)}
        history.append(record)
        print(json.dumps(record), flush=True)
        checkpoint = ensure_checkpoint_schema(checkpoint, mask_input=options.mask_input)
        payload = {**checkpoint, "walk_residual": head.state_dict(),
                   "walk_residual_training": {"version": "sincos-bucket-residual-v1", **record}}
        for name in ("last", "best") if residual_error < best else ("last",):
            temporary = options.out / f".{name}.pt.tmp"
            torch.save(payload, temporary)
            os.replace(temporary, options.out / f"{name}.pt")
        best = min(best, residual_error)
        (options.out / "history.json").write_text(json.dumps(history, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parents[3] / "runs/bc_policy")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0,
                        help="训练随机种子，影响数据增广、采样顺序和初始化噪声")
    parser.add_argument("--save-every-epoch", action=argparse.BooleanOptionalAction, default=False,
                        help="每个 epoch 另存 epoch-NN.pt 和 metrics JSON，供逐轮闭环评测")
    parser.add_argument("--bins", type=int, default=ACTION_DIRS,
                        choices=(8, ACTION_DIRS, 2 * ACTION_DIRS, 4 * ACTION_DIRS),
                        help="方向桶数；jump/terminate 追加在最后（8 桶时动作共 10 类，"
                             "32 桶时共 34 类，11.25 度一档；64 桶时共 66 类，5.625 度一档）")
    parser.add_argument("--init-weights", type=Path, help="以已有策略权重初始化短训")
    parser.add_argument("--resume", type=Path,
                        help="从本脚本写出的 last.pt 忠实续训：恢复模型、优化器、调度器、"
                             "已训轮次和早停计数；与 --init-weights 互斥")
    parser.add_argument("--warmup-epochs", type=int, default=0,
                        help="前 N 轮从 lr/(N+1) 线性升温、第 N 轮达到 --lr，随后余弦退火到 0；"
                             "0 表示不开 warmup，与旧日程一致")
    parser.add_argument("--walk-residual", action="store_true",
                        help="冻结已有 CNN BC，只训练走路方向的桶内 sin/cos 残差")
    parser.add_argument("--walk-residual-batches", type=int,
                        help="桶内残差每轮最多训练的 batch 数，省略时使用全部训练样本")
    parser.add_argument("--perturb-history", action=argparse.BooleanOptionalAction, default=True,
                        help="训练时同步扰动偏移样本的历史路径（默认开启，避免路径通道泄漏答案）")
    parser.add_argument("--crossing-hard", action=argparse.BooleanOptionalAction, default=True,
                        help="挖掘不同颜色浅角交叉，构造必须靠颜色选分支的样本")
    parser.add_argument("--crossing-ratio", type=float, default=0.8,
                        help="交叉样本做硬构造的比例")
    parser.add_argument("--crossing-repeat", type=int, default=4,
                        help="浅角交叉样本在训练集中的重复倍数")
    parser.add_argument("--crossing-path-px", type=float, default=28.0,
                        help="硬交叉样本只保留来线最后 N 像素作为 self-cue")
    parser.add_argument("--crossing-min-angle", type=float, default=12.0,
                        help="困难交叉的最小夹角（度）；低于该值的投影交叉默认不进 hard 池")
    parser.add_argument("--crossing-max-angle", type=float, default=60.0,
                        help="困难交叉的最大夹角（度）")
    parser.add_argument("--crossing-include-same-color", action=argparse.BooleanOptionalAction,
                        default=False,
                        help="把同色交叉也纳入 hard 池；默认只挖异色交叉")
    parser.add_argument("--crossing-low-chroma-weight", type=float, default=1.0,
                        help="低彩度（白/黑/灰）线对的重复倍数；1.0 表示不加权")
    parser.add_argument("--crossing-angle-weights", default="",
                        help="夹角分箱权重，例如 0:3,12:2,25:1；空串表示所有角度权重 1")
    parser.add_argument("--start-repeat", type=int, default=1,
                        help="每根线前几个动作的重复倍数，用于过采样起步状态")
    parser.add_argument("--start-actions", type=int, default=3,
                        help="参与起步过采样/冷启动的动作数")
    parser.add_argument("--cold-start-ratio", type=float, default=0.0,
                        help="起步阶段清空路径通道的概率")
    parser.add_argument("--path-dropout", type=float, default=0.1,
                        help="训练时丢弃路径通道的概率，迫使模型使用 RGB")
    parser.add_argument("--color-jitter", type=float, default=0.06,
                        help="全局 HSV 抖动幅度，保持同一图内颜色相对关系")
    parser.add_argument("--corrections", type=Path, help="用专家动作标注的策略轨迹状态")
    parser.add_argument("--correction-ratio", type=float, default=0.35,
                        help="有纠偏数据的图片中，以纠偏样本替换普通样本的比例")
    parser.add_argument("--focused-correction-ratio", type=float, default=0.0,
                        help="有换线窗口的图片中，从定向池额外抽取纠偏样本的概率")
    parser.add_argument("--correction-resample", action=argparse.BooleanOptionalAction, default=True,
                        help="每 epoch 重新随机抽取纠偏替换；--no-correction-resample 复现旧固定种子行为")
    parser.add_argument("--identity-channel", action=argparse.BooleanOptionalAction, default=False,
                        help="增加第 6 通道：目标线实例掩膜（索引需带 mask 字段；纠偏样本需带自身 mask）")
    parser.add_argument("--identity-mask-mix", type=float, default=0.0,
                        help="身份通道改用 mask_truth 真值掩膜的概率；其余用索引 mask（预测掩膜）")
    parser.add_argument("--identity-dropout", type=float, default=0.0,
                        help="仅训练时将整个第六通道置零的概率，专家和纠偏条目均适用")
    parser.add_argument("--identity-gap", type=float, default=0.0,
                        help="专家状态保留身份通道时，删除局部横带的概率")
    parser.add_argument("--identity-neighbor", type=float, default=0.0,
                        help="专家状态保留身份通道时，替换成附近邻线实例的概率")
    parser.add_argument("--mask-input", choices=MASK_INPUT_CHOICES,
                        help="checkpoint 第 6 通道的语义；identity-channel 默认 instance，特殊掩膜需显式声明")
    parser.add_argument("--backtrack-ratio", type=float, default=0.0,
                        help="掉头负样本概率：path 重访尖峰 + 双极性 heading（反向->转回前进，朝前->继续前进）")
    parser.add_argument("--center", type=int, default=5,
                        help="空间读出窗口边长：取 1/8 特征图中心 center×center 区域接分类头；"
                             "默认 5（并集约覆盖原图 ±40px），必须是 >=3 的奇数")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    options = parser.parse_args()
    if options.walk_residual_batches is not None and (
            not options.walk_residual or options.walk_residual_batches < 1):
        parser.error("--walk-residual-batches 仅用于 --walk-residual，且必须为正")
    residual_checkpoint = None
    if options.walk_residual:
        if (options.init_weights is None or options.bins < ACTION_DIRS
                or options.corrections is not None or options.save_every_epoch):
            parser.error("--walk-residual 需要 CNN --init-weights、至少 16 桶，"
                         "且不支持旧纠偏样本和 --save-every-epoch")
        residual_checkpoint = torch.load(options.init_weights, map_location="cpu", weights_only=True)
        validate_checkpoint_schema(residual_checkpoint)
        if (residual_checkpoint.get("gru_hidden") or residual_checkpoint.get("rl") is not None
                or "walk_residual" in residual_checkpoint
                or residual_checkpoint.get("bins", ACTION_DIRS) != options.bins
                or residual_checkpoint.get("in_channels", 5) != (6 if options.identity_channel else 5)
                or residual_checkpoint.get("center", 5) != options.center):
            parser.error("--walk-residual 需要无残差的纯 CNN 检查点，且桶数、输入通道和读出窗口须匹配")
    if not 0 <= options.correction_ratio <= 1:
        parser.error("--correction-ratio 必须在 0 到 1 之间")
    if not 0 <= options.focused_correction_ratio <= 1:
        parser.error("--focused-correction-ratio 必须在 0 到 1 之间")
    if not 0 <= options.cold_start_ratio <= 1:
        parser.error("--cold-start-ratio 必须在 0 到 1 之间")
    if not 0 <= options.identity_mask_mix <= 1:
        parser.error("--identity-mask-mix 必须在 0 到 1 之间")
    if not 0 <= options.identity_dropout <= 1 or (options.identity_dropout and not options.identity_channel):
        parser.error("--identity-dropout 需在 0 到 1 之间，且非零时需要 --identity-channel")
    if options.identity_dropout and options.walk_residual:
        parser.error("--identity-dropout 仅用于动作策略训练")
    if (not 0 <= options.identity_gap <= 1 or not 0 <= options.identity_neighbor <= 1
            or options.identity_gap + options.identity_neighbor > 1):
        parser.error("--identity-gap 与 --identity-neighbor 均须非负且总和不超过 1")
    identity_corruption = {
        "identity_gap": options.identity_gap,
        "identity_neighbor": options.identity_neighbor,
    }
    if any(identity_corruption.values()) and (not options.identity_channel or options.walk_residual):
        parser.error("身份缺口和邻线替换需要 --identity-channel，且仅用于动作策略")
    if not 0 <= options.backtrack_ratio <= 1:
        parser.error("--backtrack-ratio 必须在 0 到 1 之间")
    if options.resume and options.init_weights:
        parser.error("--resume 与 --init-weights 互斥：续训恢复优化器状态，初始化只载入权重")
    if options.resume and options.walk_residual:
        parser.error("--resume 不支持 --walk-residual")
    if not 0 <= options.warmup_epochs < options.epochs:
        parser.error("--warmup-epochs 必须满足 0 <= warmup < epochs")
    if options.center < 3 or options.center % 2 == 0:
        parser.error("--center 必须是大于等于 3 的奇数")
    if not 0 <= options.crossing_min_angle <= options.crossing_max_angle <= 180:
        parser.error("--crossing-min-angle/--crossing-max-angle 必须满足 0 <= min <= max <= 180")
    if options.crossing_low_chroma_weight <= 0:
        parser.error("--crossing-low-chroma-weight 必须为正")
    try:
        parse_crossing_angle_weights(options.crossing_angle_weights)
    except ValueError as error:
        parser.error(str(error))
    torch.manual_seed(options.seed)
    random.seed(options.seed)
    # 数据 worker 会 fork 继承该设置：OpenCV 默认按核数开线程，多个 worker 叠加
    # 会把 CPU 耗在线程切换上而不是出数据（实测 16 核 load 41、GPU 利用率 <30%）。
    cv2.setNumThreads(1)

    classes = options.bins + 2
    jump_index, terminate_index = options.bins, options.bins + 1
    in_channels = 6 if options.identity_channel else 5
    if options.identity_channel:
        if options.mask_input == "none":
            parser.error("--identity-channel 不能与 --mask-input none 同用")
        options.resolved_mask_input = options.mask_input or "instance"
    else:
        if options.mask_input not in (None, "none"):
            parser.error("--mask-input 只能与 --identity-channel 同用")
        options.resolved_mask_input = "none"
    options.out.mkdir(parents=True, exist_ok=True)
    if not options.init_weights and not options.resume and options.lr < 1e-4:
        print("warning: 从零训练使用 lr<1e-4；历史从头 run（bc_bins16 等）使用 3e-4，"
              "微调学习率只适合 --init-weights/--resume", flush=True)
    split = split_index(options.index, options.out)
    print("split", split["counts"], "bins", options.bins, "in_channels", in_channels,
          "mask_input", options.resolved_mask_input,
          "center", options.center,
          "identity_mask_mix", options.identity_mask_mix,
          "identity_dropout", options.identity_dropout,
          "identity_corruption", identity_corruption,
          "backtrack_ratio", options.backtrack_ratio,
          "warmup_epochs", options.warmup_epochs, "resume", options.resume, flush=True)
    train_loader = _loader(Path(split["paths"]["train"]), options.batch, options.workers, True,
                           options.bins, options.perturb_history, options.corrections,
                           options.correction_ratio, options.focused_correction_ratio,
                           correction_resample=options.correction_resample,
                           identity_channel=options.identity_channel,
                           identity_mask_mix=options.identity_mask_mix,
                           identity_dropout=options.identity_dropout,
                           **identity_corruption,
                           crossing_hard=options.crossing_hard,
                           crossing_ratio=options.crossing_ratio,
                           crossing_repeat=options.crossing_repeat,
                           crossing_path_px=options.crossing_path_px,
                           crossing_min_angle=options.crossing_min_angle,
                           crossing_max_angle=options.crossing_max_angle,
                           crossing_include_same_color=options.crossing_include_same_color,
                           crossing_low_chroma_weight=options.crossing_low_chroma_weight,
                           crossing_angle_weights=options.crossing_angle_weights,
                           start_repeat=options.start_repeat,
                           start_actions=options.start_actions,
                           cold_start_ratio=options.cold_start_ratio,
                           path_dropout=options.path_dropout,
                           color_jitter=options.color_jitter,
                           backtrack_ratio=options.backtrack_ratio,
                           walk_residual=options.walk_residual,
                           seed=options.seed)
    val_workers = options.workers // 2
    if options.workers > 0 and not options.walk_residual:
        val_workers = max(2, val_workers)
    val_loader = _loader(Path(split["paths"]["val"]), options.batch, val_workers,
                         False, options.bins, identity_channel=options.identity_channel,
                         walk_residual=options.walk_residual)
    print(f"samples train={len(train_loader.dataset)} val={len(val_loader.dataset)}", flush=True)
    if options.crossing_hard:
        print("crossing", train_loader.dataset.crossing_stats,
              "hard entries", len(train_loader.dataset.hard_crossing), flush=True)
    if options.corrections:
        corrections = train_loader.dataset.corrections
        print(f"corrections images={len(corrections)} states={sum(map(len, corrections.values()))} "
              f"ratio={options.correction_ratio} resample={options.correction_resample}", flush=True)

    if residual_checkpoint is not None:
        _train_walk_residual(options, train_loader, val_loader, residual_checkpoint)
        return

    device = options.device
    model = TracePolicy(classes=classes, in_channels=in_channels, center=options.center).to(device)
    start_epoch = 0
    history: list[dict] = []
    best = -1.0
    stale = 0
    resume_state = None
    if options.resume:
        checkpoint = torch.load(options.resume, map_location="cpu", weights_only=True)
        validate_checkpoint_schema(checkpoint)
        if options.mask_input is None and checkpoint.get("mask_input") is not None:
            options.resolved_mask_input = checkpoint["mask_input"]
        check_init_mask_input(checkpoint, options.resolved_mask_input, in_channels=in_channels)
        if int(checkpoint.get("bins", ACTION_DIRS)) != options.bins:
            parser.error("--resume 要求 --bins 与检查点一致；加宽桶数请用 --init-weights")
        if int(checkpoint.get("center", 5)) != options.center:
            parser.error("--resume 要求 --center 与检查点一致")
        if float(checkpoint.get("identity_dropout", 0.0)) != options.identity_dropout:
            parser.error("--resume 要求 --identity-dropout 与检查点一致")
        if any(float(checkpoint.get(key, 0.0)) != value
               for key, value in identity_corruption.items()):
            parser.error("--resume 要求 --identity-gap 和 --identity-neighbor 与检查点一致")
        if checkpoint.get("optimizer") is None or checkpoint.get("scheduler") is None:
            parser.error("--resume 需要带 optimizer/scheduler 的 last.pt；"
                         "旧检查点请用 --init-weights 续训")
        model.load_state_dict(checkpoint["model"])
        start_epoch = int(checkpoint["epoch"]) + 1
        history_path = options.out / "history.json"
        if history_path.is_file():
            history = json.loads(history_path.read_text(encoding="utf-8"))
        best = float(checkpoint.get("best", -1.0))
        if best < 0 and history:
            best = max(record["val"]["balanced_head"] for record in history)
        stale = int(checkpoint.get("stale", 0))
        resume_state = checkpoint
        print(f"resume epoch {start_epoch} best {best:.4f} stale {stale}", flush=True)
    elif options.init_weights:
        checkpoint = torch.load(options.init_weights, map_location="cpu", weights_only=True)
        validate_checkpoint_schema(checkpoint)
        if (options.mask_input is None and checkpoint.get("in_channels", 5) == in_channels
                and checkpoint.get("mask_input") is not None):
            options.resolved_mask_input = checkpoint["mask_input"]
        check_init_mask_input(checkpoint, options.resolved_mask_input, in_channels=in_channels)
        init_bins = int(checkpoint.get("bins", ACTION_DIRS))
        if init_bins != options.bins and options.bins != 2 * init_bins:
            parser.error("--init-weights 的方向桶数与 --bins 不一致；只支持 ×2 加宽（16→32、32→64）")
        model.load_state_dict(
            widen_action_head(
                widen_head_window(widen_input(dict(checkpoint["model"]), in_channels),
                                  options.center),
                init_bins, options.bins))
    optimizer = torch.optim.AdamW(model.parameters(), lr=options.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda epoch: lr_factor(epoch, options.epochs, options.warmup_epochs))
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        # 旧日程的 lr 可能已退火到 0；续训按新的总轮数重算首轮 lr。
        scheduler.last_epoch = start_epoch
        if start_epoch < options.epochs:
            for group in optimizer.param_groups:
                group["lr"] = options.lr * lr_factor(
                    start_epoch, options.epochs, options.warmup_epochs)
    if start_epoch:
        train_loader.sampler.epoch = start_epoch
    scaler = torch.amp.GradScaler("cuda", enabled=device.startswith("cuda"))
    counts = torch.zeros(classes)
    for line in train_loader.dataset.lines:
        for action in line["actions"]:
            counts[action["action"]] += 1
    frequency = counts / counts.sum().clamp_min(1)
    # 温和再平衡：1/sqrt(freq)，上限 4 倍。不做均值归一化——均值会被极稀有类拉高，
    # 反而把常见类压到 0.03（实测会让 jump 精确率从 0.75 掉到 0.48）。
    weights = (1.0 / frequency.clamp_min(1e-6)).sqrt().clamp(max=4.0).to(device)
    print("class weights", [round(float(value), 2) for value in weights], flush=True)

    for epoch in range(start_epoch, options.epochs):
        epoch_lr = optimizer.param_groups[0]["lr"]
        train_loader.dataset.set_epoch(epoch)
        model.train()
        started = time.time()
        accumulator = _new_accumulator(device, classes)
        for batch in train_loader:
            state = batch["state"].to(device, non_blocking=True)
            label = batch["action"].to(device, non_blocking=True)
            gap_target = batch["gap"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.startswith("cuda")):
                logits, gap = model(state)
                loss = torch.nn.functional.cross_entropy(logits, label, weight=weights)
                jump_mask = label == jump_index
                if jump_mask.any():
                    loss = loss + 0.5 * torch.nn.functional.smooth_l1_loss(gap[jump_mask], gap_target[jump_mask])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            logits = logits.detach().float()
            _accumulate(accumulator, logits, gap.detach().float(), batch, weights, jump_index)
        scheduler.step()
        train_scores = _summarize(accumulator, jump_index, terminate_index)
        val_scores = evaluate(model, val_loader, weights, device, jump_index, terminate_index)
        elapsed = time.time() - started
        record = {"epoch": epoch, "lr": round(epoch_lr, 8),
                  "identity_dropout": options.identity_dropout,
                  **identity_corruption,
                  "seconds": round(elapsed, 1), "train": train_scores, "val": val_scores}
        history.append(record)
        print(f"epoch {epoch:02d} {elapsed:.0f}s train loss {train_scores['loss']:.4f} "
              f"head {train_scores['balanced_head']:.3f} | val loss {val_scores['loss']:.4f} "
              f"head {val_scores['balanced_head']:.3f} all {val_scores['balanced']:.3f} "
              f"jump R {val_scores['jump_recall']:.3f} P {val_scores['jump_precision']:.3f} "
              f"term R {val_scores['terminate_recall']:.3f}", flush=True)
        if options.save_every_epoch:
            epoch_path = options.out / f"epoch-{epoch:02d}.pt"
            temp_path = options.out / f".epoch-{epoch:02d}.pt.tmp"
            torch.save(make_policy_checkpoint(
                model.state_dict(), bins=options.bins, in_channels=in_channels,
                center=options.center, mask_input=options.resolved_mask_input,
                epoch=epoch, seed=options.seed, lr=epoch_lr,
                identity_dropout=options.identity_dropout,
                **identity_corruption,
                val=val_scores, train=train_scores,
            ), temp_path)
            os.replace(temp_path, epoch_path)
            (options.out / f"epoch-{epoch:02d}.json").write_text(json.dumps(record, indent=2) + "\n")
        if val_scores["balanced_head"] > best:
            best = val_scores["balanced_head"]
            stale = 0
            torch.save(make_policy_checkpoint(
                model.state_dict(), bins=options.bins, in_channels=in_channels,
                center=options.center, mask_input=options.resolved_mask_input,
                epoch=epoch, val=val_scores, identity_dropout=options.identity_dropout,
                **identity_corruption,
            ), options.out / "best.pt")
        else:
            stale += 1
        torch.save(make_policy_checkpoint(
            model.state_dict(), bins=options.bins, in_channels=in_channels,
            center=options.center, mask_input=options.resolved_mask_input,
            epoch=epoch, seed=options.seed, lr=options.lr,
            identity_dropout=options.identity_dropout,
            **identity_corruption,
            warmup_epochs=options.warmup_epochs, val=val_scores, train=train_scores,
            best=best, stale=stale,
            optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
        ), options.out / "last.pt")
        (options.out / "history.json").write_text(json.dumps(history, indent=2))
        if stale >= options.patience:
            print(f"early stop at epoch {epoch}（val balanced_head 连续 {stale} 轮无提升）", flush=True)
            break
    print(f"done best balanced_head={best:.4f} bins={options.bins} out={options.out}", flush=True)


if __name__ == "__main__":
    main()
