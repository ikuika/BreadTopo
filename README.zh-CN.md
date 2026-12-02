# BreadTopo

**基于视觉的面包板连接关系重建**

<a href="README.md">English</a> | 简体中文

[![代码许可：AGPL-3.0](https://img.shields.io/badge/code-AGPL--3.0-blue.svg)](https://github.com/ikuika/BreadTopo/blob/main/LICENSE)
[![Python：3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face：模型与数据集](https://img.shields.io/badge/Hugging%20Face-models%20%26%20datasets-yellow.svg)](https://huggingface.co/BreadTopo)

BreadTopo 从面包板照片中重建跳线连接关系。项目结合几何板面映射、端点检测、实例分割和行为克隆，识别每根跳线连接的孔位。

浏览器界面支持查看孔位、端点配对与追踪路径，并将结果导出为诊断 JSON。

## 效果展示

**行为克隆（Behavior Cloning，BC）追踪**：面包板照片中的跳线追踪路径和端点配对。

<img src="assets/readme/bc-tracing.png" alt="面包板照片中的 BC 跳线追踪路径和端点配对" width="100%">

**分割辅助配对**：使用实例掩膜配对跳线端点。

<img src="assets/readme/seg-pairing.png" alt="面包板照片中使用实例分割的跳线端点配对" width="100%">

## 主要功能

- **几何板面映射**：识别面包板孔位并确定孔号。
- **跳线端点检测**：使用关键点模型定位跳线端点。
- **分割辅助配对（Seg）**：使用实例掩膜配对端点。
- **行为克隆追踪（BC）**：使用学习策略和实例掩膜追踪跳线。
- **本地 GUI**：查看叠加图、追踪路径和孔对，并导出诊断结果。
- **合成数据与训练**：使用 Blender 生成带标注场景并训练模型。

## 快速开始

安装 Python 3.12 后，在终端中运行：

```bash
git clone https://github.com/ikuika/BreadTopo.git
cd BreadTopo
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-public-inference.txt
.venv/bin/python jumper-vision/tools/photo_gui.py --public-models --device cpu
```

打开 <http://127.0.0.1:7860>，上传照片并选择识别路线。界面默认使用英文，可在页眉切换到中文。

GUI 提供 Auto、GPU 和 CPU 设备选项。Auto 和 GPU 优先使用 CUDA，CUDA 不可用时回退到 Intel XPU。命令行也可通过 `--device cuda:0` 或 `--device xpu` 指定后端。

## 工作原理

```mermaid
flowchart LR
    Image[面包板照片] --> Board[孔位识别]
    Image --> Pose[端点 pose 模型]
    Image --> Seg[实例分割模型]
    Image --> Trace[BC：策略追踪]
    Board --> Result[孔号与识别结果]
    Board --> Pair[Seg：掩膜辅助配对]
    Board --> Trace[BC：策略追踪]
    Pose --> Pair[Seg：掩膜辅助配对]
    Seg --> Pair
    Pose --> Trace[BC：策略追踪]
    Seg --> Trace
    Pair --> Result
    Trace --> Result
    Result --> GUI[GUI 叠加图与诊断 JSON]
```

Board 检测孔位。Seg 结合端点检测和实例掩膜对跳线端点进行配对。BC 使用图像、端点和实例掩膜追踪跳线；板面孔距还用于调整追踪尺度，孔位图用于确定结果孔号。此图概括数据流，未展开每个处理步骤。

## 评测结果

以下两项评测使用同一冻结测试集的 94 张合成图、真值板面孔位和模型预测的端点；BC 额外使用预测实例掩膜。两条路线使用的推理设置不同，包括图像尺寸，请结合各自协议理解结果。它们不能代表真实照片上的完整端到端性能。

| 路线 | 严格孔对 F1 | 整图孔对集合完全正确 |
| --- | ---: | ---: |
| 分割辅助配对 | 0.7164 | 51/94（54.26%） |
| BC 追踪 1.1 | 0.7524 | 47/94（50.00%） |

预测孔对的两个孔号都与同一真值孔对匹配才算正确；整图完全正确要求预测孔对集合与真值集合完全一致。BC 1.1 从随机初始化开始训练。上一发行版 F1 为 0.7771；在同一 94 张测试图上的配对 bootstrap 中，1.1 的 F1 差值为 −2.47 个百分点，95% 区间为 −5.42 至 +0.45 个百分点。该区间反映图像抽样不确定性，不包含不同训练种子的波动。更多评测条件见模型卡。

## 模型与数据集

### 模型

| 模型 | 任务 | 许可证 |
| --- | --- | --- |
| [jumper-instance-segmentation](https://huggingface.co/BreadTopo/jumper-instance-segmentation) | 跳线实例分割 | AGPL-3.0 |
| [jumper-endpoint-pose](https://huggingface.co/BreadTopo/jumper-endpoint-pose) | 端点关键点检测 | AGPL-3.0 |
| [jumper-trace-policy（1.1）](https://huggingface.co/BreadTopo/jumper-trace-policy) | 行为克隆追踪 | AGPL-3.0 |

### 数据集

| 数据集 | 图像数量 | 许可证 |
| --- | ---: | --- |
| [jumper-segmentation](https://huggingface.co/datasets/BreadTopo/jumper-segmentation) | 3,952 | CC BY-SA 4.0 |
| [jumper-tracing](https://huggingface.co/datasets/BreadTopo/jumper-tracing) | 1,437 | CC BY-SA 4.0 |

### 使用模型权重

GUI 按 `configs/public-model-catalog.json` 固定的 Hugging Face commit 下载权重，并核对 SHA-256。如需使用本地文件，可增加以下参数：

```text
--seg /path/to/seg/model.pt --pose /path/to/pose/model.pt --policy /path/to/bc/model.pt
```

为了使所选发行版本可复现，本地文件也必须匹配模型目录中记录的 SHA-256。公开 GUI 使用已发布的固定模型组合；如需使用新训练的权重，可使用训练工具并自行接入推理流程。

## 训练与数据生成

项目提供基于 Blender 的合成场景生成、数据准备和模型训练工具，具体步骤见[训练指南](https://github.com/ikuika/BreadTopo/blob/main/TRAINING.md)。

## 使用限制

- **元件范围**：公开版目前面向面包板孔位和跳线，不识别电阻、电容、集成电路等其他元件。
- **真实照片**：模型使用合成数据训练，实拍结果可能受到板型、光照和拍摄角度的影响。
- **线路布局**：遮挡、密集布线和跳线交叉可能造成漏配或误配。
- **人工核对**：将结果用于电路分析前，请检查孔号和跳线配对。

## 许可证

代码和模型使用 [GNU AGPL-3.0](https://github.com/ikuika/BreadTopo/blob/main/LICENSE)。数据集使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
