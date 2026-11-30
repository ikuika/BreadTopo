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

使用 `jumper-seg4k-v1` 数据包。训练 YAML 的 `path` 应指向数据包的绝对路径，或者省略 `path` 并把 YAML 放在数据包根目录。保留原有 train、val、test 目录和类别配置。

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

也可以使用已整理的 `jumper-bc-color-index-v5` 数据包。从数据包根目录运行，使索引里的相对路径解析到包内的 `images/` 和 `masks/`：

先设置源码、数据包和输出的绝对路径：

```bash
source_dir=/path/to/breadtopo-source
dataset_dir=/path/to/jumper-bc-color-index-v5
output_dir=/path/to/new-bc-run
mkdir -p "$output_dir"
cd "$dataset_dir"
cat index/train.jsonl index/val.jsonl > "$output_dir/input.jsonl"
PYTHONPATH="$source_dir" "$source_dir/.venv/bin/python" -m mvctl --public-training train bc \
  --index "$output_dir/input.jsonl" --out "$output_dir" \
  --bins 32 --identity-channel --mask-input instance --device cpu \
  --record-dir "$output_dir"
```

该示例从头训练一个新的策略。复现已发布模型的训练还需要对应的初始化权重和训练参数。训练中用 val 选择 checkpoint。保留数据包的 test，供最终评测。
