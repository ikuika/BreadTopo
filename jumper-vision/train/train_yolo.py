#!/usr/bin/env python3
"""微调 YOLO，并打印训练耗时。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="xpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--project", type=Path, default=Path("out/runs"))
    parser.add_argument("--name", default="endpoint")
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cache", choices=("none", "ram", "disk"), default="none")
    parser.add_argument("--plots", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--patience", type=int, default=20, help="验证指标连续多少轮不提升就早停")
    parser.add_argument("--resume", action="store_true", help="从 --model 指向的 last.pt 继续训练")
    parser.add_argument("--channels-last", action="store_true", help="NHWC 内存格式，部分卷积更快")
    parser.add_argument("--compile", action="store_true", help="torch.compile 融合算子")
    parser.add_argument("--fraction", type=float, default=1.0, help="只取部分训练样本，用于吞吐对照")
    options = parser.parse_args()

    model = YOLO(options.model)
    start = time.time()
    model.train(
        data=str(options.data.resolve()),
        epochs=options.epochs,
        imgsz=options.imgsz,
        batch=options.batch,
        device=options.device,
        workers=options.workers,
        project=str(options.project.resolve()),
        name=options.name,
        exist_ok=True,
        amp=options.amp,
        cache=False if options.cache == "none" else options.cache,
        plots=options.plots,
        patience=options.patience,
        resume=options.resume,
        channels_last=options.channels_last,
        compile=options.compile,
        fraction=options.fraction,
        verbose=True,
    )
    elapsed = time.time() - start
    print(f"TRAIN_SECONDS={elapsed:.2f}", flush=True)
    print(f"TRAIN_SECONDS_PER_EPOCH={elapsed / options.epochs:.2f}", flush=True)


if __name__ == "__main__":
    main()
