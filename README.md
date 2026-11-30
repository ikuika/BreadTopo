# BreadTopo

BreadTopo detects breadboard holes and jumper wires in photos. Its browser interface displays detections, hole pairs, and tracing paths. Download diagnostic JSON to review results in the original image coordinates.

## Run photo recognition

Create a Python 3.12 environment and run these commands from the source directory:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r configs/requirements-public-inference.txt
.venv/bin/python jumper-vision/tools/photo_gui.py --public-models --device cpu
```

Open <http://127.0.0.1:7860>, upload a photo, and choose a recognition route. The interface defaults to English; use the header selector to switch to Chinese. **Board** detects holes, **Seg** pairs jumper endpoints using segmentation masks, and **BC** traces jumpers with a policy and uses segmentation masks to distinguish wires.

Choose Auto, GPU, or CPU for inference. Auto and GPU prefer CUDA and fall back to Intel XPU when CUDA is unavailable. To select a backend explicitly, pass `--device cuda:0` or `--device xpu`.

## Models and datasets

Weights are specified in `configs/public-model-catalog.json`. The catalog pins the Hugging Face commit and SHA-256 for each file; the GUI downloads and verifies the pinned weights at startup. To use local files, provide:

```text
--seg /path/to/seg/model.pt --pose /path/to/pose/model.pt --policy /path/to/bc/model.pt
```

Local files must also match the SHA-256 values in the catalog. Models and datasets have separate Hugging Face repositories:

| Resource | Repository |
| --- | --- |
| Jumper instance segmentation model | [jumper-instance-segmentation](https://huggingface.co/BreadTopo/jumper-instance-segmentation) |
| Jumper endpoint pose model | [jumper-endpoint-pose](https://huggingface.co/BreadTopo/jumper-endpoint-pose) |
| Jumper trace policy | [jumper-trace-policy](https://huggingface.co/BreadTopo/jumper-trace-policy) |
| Segmentation dataset | [jumper-seg4k-v1](https://huggingface.co/datasets/BreadTopo/jumper-seg4k-v1) |
| BC tracing dataset | [jumper-bc-color-index-v5](https://huggingface.co/datasets/BreadTopo/jumper-bc-color-index-v5) |

See `TRAINING.md` for data generation, training, and BC indexing.

## License

The code and models use GNU AGPL-3.0; see the `LICENSE` file in the source repository. The datasets use CC BY-SA 4.0.
