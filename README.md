# BreadTopo

**Vision-based breadboard connectivity reconstruction**

English | <a href="README.zh-CN.md">简体中文</a>

[![Code: AGPL-3.0](https://img.shields.io/badge/code-AGPL--3.0-blue.svg)](https://github.com/ikuika/BreadTopo/blob/main/LICENSE)
[![Python: 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face: models and datasets](https://img.shields.io/badge/Hugging%20Face-models%20%26%20datasets-yellow.svg)](https://huggingface.co/BreadTopo)

BreadTopo reconstructs jumper-wire connections on a breadboard from photographs. It combines geometric board mapping, endpoint detection, instance segmentation and behavior cloning to identify the holes connected by each jumper.

Its browser interface lets you inspect detected holes, paired endpoints and tracing paths, and download results as diagnostic JSON.

## Examples

**Behavior cloning (BC) tracing:** paths and endpoint pairs on a breadboard photo.

<img src="assets/readme/bc-tracing.png" alt="BC tracing paths and endpoint pairs on a breadboard photo" width="100%">

**Segmentation pairing:** jumper endpoints paired using instance masks.

<img src="assets/readme/seg-pairing.png" alt="Jumper endpoint pairing with instance segmentation on a breadboard photo" width="100%">

## Features

- **Geometric board mapping:** detect breadboard holes and assign hole IDs.
- **Endpoint detection:** locate jumper endpoints with a keypoint model.
- **Segmentation-based pairing (Seg):** pair endpoints using instance masks.
- **Behavior-cloning tracing (BC):** trace jumpers using a learned policy and instance masks.
- **Local GUI:** inspect overlays, tracing paths and hole pairs, and export diagnostics.
- **Synthetic data and training:** generate annotated scenes with Blender and train models.

## Quick start

From a shell with Python 3.12 installed:

```bash
git clone https://github.com/ikuika/BreadTopo.git
cd BreadTopo
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-public-inference.txt
.venv/bin/python jumper-vision/tools/photo_gui.py --public-models --device cpu
```

Open <http://127.0.0.1:7860>, upload a photo and choose a recognition route. The interface defaults to English; use the header selector to switch to Chinese.

The GUI offers Auto, GPU and CPU. Auto and GPU prefer CUDA and fall back to Intel XPU when CUDA is unavailable. The command-line option also accepts `--device cuda:0` or `--device xpu` to select a backend.

## How it works

```mermaid
flowchart LR
    Image[Breadboard photo] --> Board[Board-hole detection]
    Image --> Pose[Endpoint pose model]
    Image --> Seg[Instance segmentation model]
    Image --> Trace[BC: policy tracing]
    Board --> Result[Hole IDs and results]
    Board --> Pair[Seg: mask-based pairing]
    Board --> Trace[BC: policy tracing]
    Pose --> Pair[Seg: mask-based pairing]
    Seg --> Pair
    Pose --> Trace[BC: policy tracing]
    Seg --> Trace
    Pair --> Result
    Trace --> Result
    Result --> GUI[GUI overlays and diagnostic JSON]
```

Board detects holes. Seg uses endpoint detections and instance masks to pair wires. BC uses the image, endpoint detections and instance masks to trace wires; the board map also supplies hole spacing for trace scaling and hole IDs for the results. The diagram summarizes data flow rather than every processing step.

## Benchmark

The following evaluations use the same frozen test split of 94 synthetic images, ground-truth board-hole locations and predicted endpoints. BC additionally uses predicted instance masks. The two routes use different inference settings, including image size, so the results should be read with their individual protocols. They do not measure end-to-end performance on real photographs.

| Route | Strict hole-pair F1 | Images with an exact pair set |
| --- | ---: | ---: |
| Segmentation pairing | 0.7164 | 51/94 (54.26%) |
| BC tracing 1.1 | 0.7524 | 47/94 (50.00%) |

A predicted pair is correct only when both hole IDs match a ground-truth pair; exact image results require the complete predicted pair set to equal the ground truth. BC 1.1 was trained from random initialization. Against the previous release (F1 0.7771), its paired F1 difference over the same 94 test images was −2.47 percentage points, with a 95% interval of −5.42 to +0.45 points. This interval describes image sampling uncertainty, not variation across training seeds. See the model card for evaluation details.

## Models and datasets

### Models

| Model | Task | License |
| --- | --- | --- |
| [jumper-instance-segmentation](https://huggingface.co/BreadTopo/jumper-instance-segmentation) | Jumper instance segmentation | AGPL-3.0 |
| [jumper-endpoint-pose](https://huggingface.co/BreadTopo/jumper-endpoint-pose) | Endpoint keypoint detection | AGPL-3.0 |
| [jumper-trace-policy (1.1)](https://huggingface.co/BreadTopo/jumper-trace-policy) | Behavior-cloning tracing | AGPL-3.0 |

### Datasets

| Dataset | Images | License |
| --- | ---: | --- |
| [jumper-segmentation](https://huggingface.co/datasets/BreadTopo/jumper-segmentation) | 3,952 | CC BY-SA 4.0 |
| [jumper-tracing](https://huggingface.co/datasets/BreadTopo/jumper-tracing) | 1,437 | CC BY-SA 4.0 |

### Using model weights

The GUI downloads model weights from Hugging Face using the commit and SHA-256 pinned in `configs/public-model-catalog.json`. To use local files, provide:

```text
--seg /path/to/seg/model.pt --pose /path/to/pose/model.pt --policy /path/to/bc/model.pt
```

Local files must match the catalog SHA-256 values to keep the selected release reproducible. The public GUI uses the published model set; use the training tools and your own inference integration to work with newly trained weights.

## Training and data generation

BreadTopo includes tools for Blender-based synthetic scene generation, dataset preparation and model training. See the [training guide](https://github.com/ikuika/BreadTopo/blob/main/TRAINING.md) (Chinese).

## Limitations

- **Coverage:** the public version focuses on breadboard holes and jumper wires; it does not recognize other components such as resistors, capacitors or integrated circuits.
- **Real photos:** the models were trained on synthetic data. Results may vary with board type, lighting and camera angle.
- **Wire layout:** occlusions, dense wiring and crossings can lead to missed or incorrect pairs.
- **Verification:** inspect hole IDs and wire pairs before using results for circuit analysis.

## License

The code and models use [GNU AGPL-3.0](https://github.com/ikuika/BreadTopo/blob/main/LICENSE). The datasets use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
