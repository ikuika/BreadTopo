# BreadTopo

**Vision-based breadboard connectivity reconstruction**

English | <a href="README.zh-CN.md">简体中文</a>

[![Code: AGPL-3.0](https://img.shields.io/badge/code-AGPL--3.0-blue.svg)](https://github.com/ikuika/BreadTopo/blob/main/LICENSE)
[![Python: 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face: models and datasets](https://img.shields.io/badge/Hugging%20Face-models%20%26%20datasets-yellow.svg)](https://huggingface.co/BreadTopo)

BreadTopo reconstructs jumper-wire connections on a breadboard from photographs. It combines geometric board mapping, endpoint detection, instance segmentation and behavior cloning to identify the holes connected by each jumper.

The local browser interface overlays detected holes, endpoints and wire traces on the photo, and exports paired and unpaired endpoints as diagnostic JSON.

## Examples

**Policy-based tracing** shows the path and endpoint pair for each tracked jumper.

<img src="assets/readme/bc-tracing.png" alt="Jumper paths and endpoint pairs overlaid on a breadboard photo" width="100%">

**Segmentation-based pairing** shows the endpoint pairs inferred from wire masks.

<img src="assets/readme/seg-pairing.png" alt="Jumper pairs inferred using instance masks on a breadboard photo" width="100%">

## Features

- **Geometric board mapping** finds breadboard holes and determines their IDs.
- **Endpoint detection** locates jumper terminals and wire exits.
- **Segmentation-based pairing** assigns detected endpoints to individual wire masks.
- **Policy-based tracing** follows jumpers using a learned policy and wire masks.
- **Local GUI** displays results and exports diagnostic JSON.
- **Synthetic data and training** tools generate labeled Blender scenes and train models.

## Quick start

Use Python 3.12. Clone the repository with `git clone https://github.com/ikuika/BreadTopo.git` or extract the inference source bundle for your model release, then run these commands from its root:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-public-inference.txt
.venv/bin/python jumper-vision/tools/photo_gui.py --public-models --device cpu
```

Open <http://127.0.0.1:7860>, upload a photo, choose a recognition route and run it. The interface defaults to English and can be switched to Chinese in the header. You can select another available device in the GUI or pass `--device auto` at launch.

| Route | What it returns |
| --- | --- |
| `board` | Hole locations and IDs for checking board alignment and numbering |
| `seg` | Jumper pairs based on detected endpoints and wire instance masks |
| `bc` | Jumper pairs inferred by a tracing policy, with the traced paths available for inspection |

Available routes and the model versions they use come from the catalog included with the source bundle.

## How it works

```mermaid
flowchart LR
    Image["Breadboard photo"] --> Board["Board mapping"]
    Image --> Endpoints["Endpoint detector"]
    Image --> Masks["Wire instance segmentation"]
    Board --> Anchors["Hole IDs and wire exits"]
    Endpoints --> Anchors
    Anchors --> Seg["Mask-based pairing"]
    Masks --> Seg
    Anchors --> Trace["Policy-based tracing"]
    Masks --> Trace
    Image --> Trace
    Seg --> Pairs["Paired endpoints and hole IDs"]
    Trace --> Pairs
    Board --> Output["Photo overlays and diagnostic JSON"]
    Pairs --> Output
```

### Map the board and locate the wire endpoints

Board mapping fits the pattern of holes to the supported breadboard layout. This gives the pipeline hole positions and IDs and estimates the hole spacing used to normalize the tracing scale. Endpoint detection localizes the terminal of each visible wire. The pipeline treats the terminal's board contact as evidence for the hole ID and the point where the wire leaves that terminal as the start of the trace. Keeping those positions distinct helps with wires that bend away immediately after leaving the board.

### Pair by segmentation

The segmentation model predicts a separate mask for each visible jumper wire. The `seg` route assigns nearby endpoints to these masks using position and local alignment. It then uses mask support between endpoints to select pairs. A split or merged mask can leave an endpoint unmatched or pair it with the wrong wire.

### Trace a wire with Jumper Trace Policy 2.0

1. **Choose an initial direction.** From a detected wire exit, the controller tries short traces with several starting headings. It keeps the strongest candidates for continued tracing.
2. **Build the model input at each step.** The controller centers a 128 × 128 crop on the current position and rotates it to align with the heading. The model receives six channels: RGB, the path already traced, a heatmap of other candidate wire endpoints and the target wire's instance mask. At a crossing, the instance mask helps distinguish the target wire from neighboring wires.
3. **Predict the next position or jump.** A shared convolutional encoder feeds three outputs: relative-action scores, a jump-distance estimate and four predicted path points in crop coordinates. The four training targets are spaced along the wire at nominal 8-pixel intervals. On an ordinary advance, the controller takes the third predicted point, converts it back to the tracing image, updates the heading and crops again. When the action scores select a jump, the jump-distance estimate determines how far the controller moves along its current heading.
4. **Check whether the trace has arrived.** After each move, the controller looks for a nearby detected wire exit and checks mask support where applicable. If a trace goes outside the image or reaches its step limit without a match, the endpoint can remain unpaired.
5. **Combine both directions.** The controller first selects pairs whose traces reach each other, then applies its recovery steps. For endpoints that remain free, it can retry a one-way match in reverse using the forward trace's wire mask. The retry must reach the original endpoint and follow a similar path. For points on each path, the controller finds the distances to the nearest points on the other path. It checks the 90th percentile in each direction against a 12-pixel tolerance in the tracing image. A successful retry adds a new pair while preserving existing pairs.

The GUI places points and traces back in the original photo coordinates. A trace can reach the correct wire end even when its hole ID is wrong. Use the hole overlay to check numbering and the trace overlay to check which wire the policy followed.

## Benchmark

The 2.0 model card reports matched comparisons on synthetic and real-photo validation sets. The synthetic evaluation uses ground-truth hole locations, so it measures pairing given correct board geometry. The real-photo evaluations include automatic hole numbering and show mixed results. The two photo confidence intervals include zero. The 1.1 model card separately reports results on a frozen synthetic test set. [2.0 validation results](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/2.0) · [1.1 test results](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/a310a7eff5e311c18b4d5354aba1133d6543b887)

## Models and datasets

### Models

| Model | Task | License |
| --- | --- | --- |
| [Jumper instance segmentation](https://huggingface.co/BreadTopo/jumper-instance-segmentation) | Predict one mask per visible jumper | AGPL-3.0 |
| [Jumper endpoint detector](https://huggingface.co/BreadTopo/jumper-endpoint-pose) | Locate the wire's terminal and exit | AGPL-3.0 |
| [Jumper Trace Policy 1.1](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/a310a7eff5e311c18b4d5354aba1133d6543b887) | Traces the wire by predicting one movement action at a time | AGPL-3.0 |
| [Jumper Trace Policy 2.0](https://huggingface.co/BreadTopo/jumper-trace-policy/tree/2.0) | Predicts four points ahead and retries unmatched endpoints by tracing in reverse | AGPL-3.0 |

### Datasets

| Dataset | Images | License |
| --- | ---: | --- |
| [jumper-segmentation](https://huggingface.co/datasets/BreadTopo/jumper-segmentation) | 3,952 | CC BY-SA 4.0 |
| [jumper-tracing](https://huggingface.co/datasets/BreadTopo/jumper-tracing) | 1,437 | CC BY-SA 4.0 |

### Using model weights

The GUI downloads the weights pinned by commit and SHA-256 in `configs/public-model-catalog.json`. To supply local weights, pass `--seg`, `--pose` or `--policy` for the corresponding role. Local weights must match the catalog checksum. For the `bc` route, use model 1.1 with BreadTopo source `v0.1.0`, or model 2.0 with source `v0.2.0`. The matching source bundle supplies the controller and catalog for that model.

## Training and data generation

BreadTopo includes tools for Blender-based scene generation, dataset preparation and model training. See the [training guide](https://github.com/ikuika/BreadTopo/blob/main/TRAINING.md) (Chinese).

## Limitations

The public photo workflow covers breadboard holes and jumper wires. Occlusion, nearby wires of similar colors, dense crossings and board orientation errors can cause missed wires or incorrect hole IDs. Inspect unpaired endpoints, trace overlays and hole numbering before using the results for circuit analysis.

## License

The code and models use [GNU AGPL-3.0](https://github.com/ikuika/BreadTopo/blob/main/LICENSE). The datasets use [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
