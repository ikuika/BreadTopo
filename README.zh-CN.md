# BreadTopo

**基于视觉的面包板连接关系重建**

<a href="README.md">English</a> | 简体中文

[![代码许可：AGPL-3.0](https://img.shields.io/badge/code-AGPL--3.0-blue.svg)](https://github.com/ikuika/BreadTopo/blob/main/LICENSE)
[![Python：3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face：模型与数据集](https://img.shields.io/badge/Hugging%20Face-models%20%26%20datasets-yellow.svg)](https://huggingface.co/BreadTopo)

BreadTopo 从面包板照片中重建跳线连接关系。项目结合几何板面映射、端点检测、实例分割和行为克隆，识别每根跳线连接的孔位。

本地网页可在照片上叠加孔位、端点和追踪路径，并将已配对和未配对端点导出为诊断 JSON。

## 效果展示

**策略追踪**展示每根已追踪跳线的路径和端点配对。

<img src="assets/readme/bc-tracing.png" alt="面包板照片上叠加的跳线轨迹和端点配对" width="100%">

**分割辅助配对**展示依据跳线掩膜推断的端点配对。

<img src="assets/readme/seg-pairing.png" alt="根据跳线实例掩膜推断的端点配对" width="100%">

## 主要功能

- **几何板面映射**定位面包板孔位并确定孔号。
- **端点检测**定位跳线的接线端和引出位置。
- **分割辅助配对**将检测端点归属到各根跳线的掩膜。
- **策略追踪**使用学习策略与实例掩膜沿跳线追踪。
- **本地 GUI**显示识别结果并导出诊断 JSON。
- **合成数据与训练**工具支持在 Blender 中生成标注场景并训练模型。

## 快速开始

安装 Python 3.12 后，可用 `git clone https://github.com/ikuika/BreadTopo.git` 克隆仓库，或解压所用模型发行版的推理源码包。进入源码根目录后运行：

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-public-inference.txt
.venv/bin/python jumper-vision/tools/photo_gui.py --public-models --device cpu
```

打开 <http://127.0.0.1:7860>，上传照片，选择路线并运行识别。界面默认使用英文，可在页眉切换为中文。可在界面选择其他可用设备，也可在启动命令中传入 `--device auto`。

| 路线 | 输出 |
| --- | --- |
| `board` | 孔位与孔号，便于检查板面定位和编号 |
| `seg` | 根据检测端点和跳线实例掩膜得到的跳线配对 |
| `bc` | 由策略追踪得到的跳线配对，可查看详细路径 |

可用路线及其模型版本由源码包附带的模型目录决定。

## 工作原理

```mermaid
flowchart LR
    Image["面包板照片"] --> Board["板面映射"]
    Image --> Endpoints["端点检测"]
    Image --> Masks["跳线实例分割"]
    Board --> Anchors["孔号与跳线出口"]
    Endpoints --> Anchors
    Anchors --> Seg["掩膜辅助配对"]
    Masks --> Seg
    Anchors --> Trace["策略追踪"]
    Masks --> Trace
    Image --> Trace
    Seg --> Pairs["端点配对与孔号"]
    Trace --> Pairs
    Board --> Output["照片叠加图与诊断 JSON"]
    Pairs --> Output
```

### 映射板面并定位端点

板面映射根据照片中的孔阵列拟合受支持的面包板布局，给出孔位、孔号，并估计孔距以便统一追踪尺度。端点检测定位每根可见跳线的接线端。流程用接线端与板面的接触位置辅助确定孔号，用绝缘线从接线端引出的位置作为追踪起点。跳线刚离开面包板就转弯时，这两个位置各有作用。

### 根据分割掩膜配对

实例分割模型尝试为每根可见跳线生成独立掩膜。`seg` 路线根据位置和局部方向将附近端点归属到掩膜，再根据两端之间的掩膜覆盖情况选择配对。掩膜断裂或将多根线合在一起时，可能出现未配对端点或错配。

### 使用跳线追踪策略 2.0

1. **确定起步方向。** 从检测到的跳线出口向多个候选朝向各试走一小段，选取排名靠前的轨迹继续追踪。
2. **构造每一步的模型输入。** 以当前位置为中心裁剪 128 × 128 图像，并旋转到当前朝向。六个输入通道分别是 RGB 三通道、已追踪路径、其他候选端点的热图和目标跳线实例掩膜。遇到交叉时，掩膜帮助模型区分目标跳线和邻近跳线。
3. **预测下一个落点或跳过间隔。** 共享卷积编码器输出相对动作分数、跳跃距离和四个裁剪坐标系中的路径点。训练目标沿线名义间隔为 8 像素。普通续追取第 3 个预测点，将它还原到追踪图像坐标，再更新朝向并重新裁剪。动作分数选中跳跃时，跳距预测决定沿当前朝向跨多远。
4. **检查是否到达。** 每次移动后检查附近是否有其他检测到的跳线出口，并在适用时核对目标掩膜。若轨迹出界或达到步数上限仍未命中，端点可能留为未配对。
5. **合并双向结果。** 控制器先配对能互相追到的端点，再执行补配。对于仍空闲的端点，若目前只追通了一个方向，可以借用正向追踪的线掩膜反向再追一次。反向轨迹需回到起点并与正向路线接近。控制器为每条轨迹上的点找到另一条轨迹上的最近点，两个方向的距离第 90 百分位都需在追踪图像的 12 像素容差内。通过后才追加孔对，已配对端点保留原结果。

界面会把关键点和轨迹还原到原始照片坐标。追踪走到正确线尾时，孔号仍可能映射错误。可以用孔位叠加图检查编号，用追踪叠加图检查策略沿着哪根线走。

## 评测结果

2.0 模型卡提供了在相同条件下进行的合成与实拍验证对照。合成评测使用真值孔位，衡量板面几何正确时的配对表现。实拍评测包含自动孔号识别，两组结果方向不同，区间均包含零。1.1 模型卡另有冻结合成测试集结果。[2.0 验证结果](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/2.0) · [1.1 测试结果](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/a310a7eff5e311c18b4d5354aba1133d6543b887)

## 模型与数据集

### 模型

| 模型 | 任务 | 许可证 |
| --- | --- | --- |
| [跳线实例分割](https://huggingface.co/BreadTopo/jumper-instance-segmentation) | 为每根可见跳线预测独立掩膜 | AGPL-3.0 |
| [跳线端点检测](https://huggingface.co/BreadTopo/jumper-endpoint-pose) | 定位接线端和跳线出口 | AGPL-3.0 |
| [跳线追踪策略 1.1](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/a310a7eff5e311c18b4d5354aba1133d6543b887) | 逐步预测前进、跳跃或停止动作，沿跳线寻找另一端 | AGPL-3.0 |
| [跳线追踪策略 2.0](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/2.0) | 预测前方四个路径点，并通过反向追踪补配剩余端点 | AGPL-3.0 |

### 数据集

| 数据集 | 图像数量 | 许可证 |
| --- | ---: | --- |
| [jumper-segmentation](https://huggingface.co/datasets/BreadTopo/jumper-segmentation) | 3,952 | CC BY-SA 4.0 |
| [jumper-tracing](https://huggingface.co/datasets/BreadTopo/jumper-tracing) | 1,437 | CC BY-SA 4.0 |

### 使用模型权重

GUI 按 `configs/public-model-catalog.json` 中的固定提交和 SHA-256 下载模型。可用 `--seg`、`--pose` 或 `--policy` 为对应角色提供本地权重，文件须匹配目录中的校验值。使用 `bc` 路线时，模型 1.1 配套 BreadTopo 源码 `v0.1.0`，模型 2.0 配套源码 `v0.2.0`。配套源码包包含相应的追踪控制器和权重目录。

## 训练与数据生成

项目提供 Blender 合成场景生成、数据准备和模型训练工具，具体步骤见[训练指南](https://github.com/ikuika/BreadTopo/blob/main/TRAINING.md)。

## 使用限制

公开照片流程覆盖面包板孔位和跳线。遮挡、近似线色、密集交叉或板面方向错误都可能导致漏配、错配或孔号错误。将结果用于电路分析前，请检查未配对的端点、追踪叠加图和孔号。

## 许可证

代码和模型使用 [GNU AGPL-3.0](https://github.com/ikuika/BreadTopo/blob/main/LICENSE)。数据集使用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。
