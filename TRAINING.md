# BreadTopo 训练指南

本指南介绍 Blender 跳线场景生成、跳线标签转换、YOLO 跳线分割和端点 pose 训练入口，以及 BC 索引和追踪策略训练。BC 索引从冻结清单派生真值中心线、候选端点和实例掩膜路径，不需要先下载 BC 数据包。代码使用 AGPL-3.0。数据集按各自数据卡中的 CC BY-SA 4.0 发布。

## 准备环境

从源码目录运行以下命令：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-public-training.txt
.venv/bin/python -m mvctl --public-training --help
```

## 生成跳线数据

需要安装 Blender。以下命令从源码目录渲染八张图，覆盖训练组 0–5、验证组 6 和测试组 7，再冻结清单、转换分割标签并构建 BC 索引。使用新的输出目录。少量样本只用于检查工作流，正式训练应使用预先约定的冻结场景组和足量样本。

```bash
.venv/bin/python -m mvctl --public-training render jumpers \
  --blender /path/to/blender --out /path/to/rendered \
  --seed 19 --groups 8 --count 8 --jumpers 2 --resolution 512 384 --samples 4 \
  --record-dir /path/to/render-record
.venv/bin/python -m mvctl --public-training dataset freeze \
  --root /path/to --data rendered --out /path/to/frozen.json --dataset-id jumper-smoke \
  --train-groups 0-5 --val-groups 6 --test-groups 7 \
  --record-dir /path/to/freeze-record
.venv/bin/python -m mvctl --public-training dataset build \
  --manifest /path/to/frozen.json --root /path/to --task segment --out /path/to/yolo-data \
  --record-dir /path/to/yolo-build-record
.venv/bin/python -m mvctl --public-training dataset bc-index \
  --manifest /path/to/frozen.json --root /path/to --out /path/to/bc-index.jsonl \
  --record-dir /path/to/bc-index-record
```

渲染产物包括 RGB 图、孔位与端点 JSON、实例及零件掩膜。重复运行会跳过已有完整标签的样本。用 `--task pose` 可以从同一份冻结清单生成跳线端点 pose 标签。BC 索引校验冻结清单引用的图像和标签，并要求每根跳线都有真值实例掩膜；索引保留 `dataset_id`、split 和规范 `split_sha256`，图像与掩膜路径写为本机绝对路径，移动渲染目录后应重建索引。索引中的 `train`、`val`、`test` 标记会由 BC 训练入口直接使用。

## 跳线分割

使用 `jumper-segmentation` 数据包。训练 YAML 的 `path` 应指向数据包的绝对路径，或者省略 `path` 并把 YAML 放在数据包根目录。保留原有 train、val、test 目录和类别配置。

```bash
.venv/bin/python -m mvctl --public-training train yolo \
  --config configs/seg-b1.json --data /path/to/data.yaml \
  --model /path/to/yolo11s-seg.pt --device cpu --batch 2 --cache none \
  --project /path/to/output --name seg-run --record-dir /path/to/seg-record
```

B1 配方记录历史训练的目标参数。用本地设备、实际训练数据和可获得的初始化权重重新训练会产生新的 checkpoint。端点 pose 也走 `train yolo`，需使用 pose 数据 YAML 和 pose 初始化模型。历史 `pose-clean-legacy` 原始数据和标签尚待核验。

从已渲染的跳线数据准备新的 YOLO 训练集时，使用冻结清单和已约定的场景分组：

```bash
.venv/bin/python -m mvctl --public-training dataset build \
  --manifest /path/to/frozen.json --root /path/to/render-root \
  --task segment --out /path/to/yolo-data
```

## BC 跳线追踪

使用上一步生成的 `/path/to/bc-index.jsonl` 可直接训练新策略，不需要整理成单独数据包。索引记录保留冻结清单中的 split，并引用渲染目录里的图像和真值实例掩膜：

```bash
.venv/bin/python -m mvctl --public-training train bc \
  --index /path/to/bc-index.jsonl --out /path/to/new-bc-run \
  --bins 32 --identity-channel --mask-input instance --device cpu \
  --record-dir /path/to/new-bc-run
```

训练入口优先使用索引中的 `split` 字段。旧索引没有该字段时，继续按历史场景组 6/7 作为 val/test，其余组用于 train。

也可以使用已整理的 [`jumper-tracing` 数据集](https://huggingface.co/datasets/BreadTopo/jumper-tracing)。下面的 1.1 配方从随机初始化训练，不加载旧策略权重。它使用训练集和验证集，保留 test 集用于最终评估。从数据包根目录运行，使索引里的相对路径解析到包内的 `images/` 和 `masks/`：

先设置源码、数据包和输出的绝对路径：

```bash
source_dir=/path/to/breadtopo-source
dataset_dir=/path/to/jumper-tracing
output_dir=/path/to/new-bc-run
mkdir -p "$output_dir/checkpoints" "$output_dir/record"
cd "$dataset_dir"
cat index/train.jsonl index/val.jsonl > "$output_dir/input.jsonl"
PYTHONPATH="$source_dir" "$source_dir/.venv/bin/python" -m mvctl --public-training train bc \
  --index "$output_dir/input.jsonl" --out "$output_dir/checkpoints" \
  --epochs 4 --patience 4 --batch 256 --workers 8 --lr 0.0003 \
  --warmup-epochs 1 --seed 2 --bins 32 --center 5 \
  --identity-channel --mask-input instance --identity-mask-mix 0 \
  --identity-dropout 0.20 --identity-gap 0.25 --identity-neighbor 0 \
  --perturb-history --crossing-hard --crossing-ratio 0.8 --crossing-repeat 4 \
  --crossing-path-px 28 --crossing-min-angle 12 --crossing-max-angle 60 \
  --no-crossing-include-same-color --crossing-low-chroma-weight 1 \
  --path-dropout 0.1 --color-jitter 0.06 --backtrack-ratio 0 \
  --save-every-epoch --device xpu --record-dir "$output_dir/record"
```

这条命令对应 BC 1.1 的训练配方：六通道输入包含 RGB、历史路径、候选出口热图和目标线实例掩膜；32 个方向桶之外还有跳跃与停止动作。`--identity-dropout` 与 `--identity-gap` 训练时扰动身份掩膜，以降低策略对完美掩膜的依赖。命令刻意不传 `--init-weights`，所以模型从随机初始化开始。

该命令与 1.1 记录一致，使用 Intel XPU；如果改用 CPU 或 CUDA，训练可以继续运行，但权重可能因设备与软件版本而不同。训练只读取 train 和 val。1.1 的 checkpoint 在最终 test 前预先固定为第 3 轮；其他重训应按预先确定的规则使用 val 选 checkpoint，不要在反复比较时使用 test。BC 1.1 的最终合成测试结果为严格孔对 F1 **0.7524**（94 张图），使用真值板面孔位、预测端点和预测实例掩膜。旧发行版 F1 为 0.7771；1.1 相对它的差值为 −2.47 个百分点，95% 区间为 −5.42 至 +0.45 个百分点（配对 bootstrap 100,000 次，种子 `20261202`）。该区间衡量固定测试图像上的不确定性，不涵盖随机种子带来的训练差异。

### 训练跳线追踪策略 2.0 的路径预测头

从跳线追踪策略公开发行版 **1.0** 的固定快照 `3ec1c3569cf5a8ade49119e44074c3a19da9aa3f`
取得 `model.pt`，核对 SHA-256 为
`c7afb9a751e93483bdeeb979f5216371261e068afc463b16fa1865b1f31870a5`。
沿用上面的 `source_dir`、`dataset_dir`、`output_dir`，为本次运行设置独立输出目录，
令 `parent_policy` 指向核验过的绝对权重路径。从数据包根目录执行：

```bash
mkdir -p "$output_dir/checkpoints" "$output_dir/record"
cd "$dataset_dir"
cat index/train.jsonl index/val.jsonl > "$output_dir/input.jsonl"
PYTHONPATH="$source_dir" "$source_dir/.venv/bin/python" -m mvctl --public-training train bc \
  --index "$output_dir/input.jsonl" --out "$output_dir/checkpoints" \
  --init-weights "$parent_policy" --future-path --future-horizon 4 \
  --bins 32 --center 5 --identity-channel --mask-input instance \
  --epochs 8 --batch 256 --workers 8 --lr 0.0003 --seed 0 --device cuda \
  --record-dir "$output_dir/record"
```

索引内的标记保留训练与验证的边界。该配方只训练路径头，并按 val 路径 Smooth L1
损失写入 `best.pt`。公开数据以整理后索引为输入，训练当时的逐图片字节没有记录。
配套的 2.0 推理源码包自动启用路径预测和反向追踪补配。
