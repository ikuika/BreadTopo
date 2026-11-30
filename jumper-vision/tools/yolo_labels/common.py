"""Pixel geometry and label formatting shared by the YOLO exporters."""

from pathlib import Path

import numpy as np
from PIL import Image

MIN_SEG_AREA = 20


def read_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"))


def normalized_box(box, width: int, height: int) -> str:
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2.0 / width
    cy = (y0 + y1) / 2.0 / height
    bw = (x1 - x0 + 1) / width
    bh = (y1 - y0 + 1) / height
    return f"{cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"
