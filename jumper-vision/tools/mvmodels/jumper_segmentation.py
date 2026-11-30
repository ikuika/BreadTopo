"""Inference adapter for jumper instance-segmentation checkpoints.

This module owns the model call and conversion from Ultralytics masks to
original-frame boolean masks. Endpoint pairing and evaluation remain in their
respective shared libraries and pipelines.
"""

from __future__ import annotations

import numpy as np

from vision.mask_pairing import mask_array
from vision.rotation import inverse_mask, rotate_image


def predict_masks(model, source, device: str, *, conf: float, imgsz: int, iou: float | None = None,
                  width: int | None = None, height: int | None = None, turns: int = 0,
                  fallback_to_cpu: bool = False, native: bool = False
                  ) -> tuple[list[np.ndarray], str]:
    """Run jumper segmentation and return boolean masks in the source frame.

    ``source`` may be an image array or a path accepted by Ultralytics. Arrays
    can be rotated before inference; path inputs should provide their original
    ``width`` and ``height`` and use ``turns=0``. Applications can opt into the
    historical CPU fallback used by the photo pipeline.
    """
    turns %= 4
    pixels = source
    is_array = isinstance(source, np.ndarray)
    if turns:
        if not is_array:
            raise ValueError("旋转分割输入必须是图像数组")
        pixels = rotate_image(source, turns)

    if is_array:
        output_height, output_width = pixels.shape[:2]
        source_height, source_width = source.shape[:2]
    else:
        if width is None or height is None:
            raise ValueError("路径分割输入必须提供 width 和 height")
        output_width, output_height = int(width), int(height)
        source_width, source_height = output_width, output_height

    options = {"conf": conf, "imgsz": imgsz}
    if iou is not None:
        options["iou"] = iou
    if native:
        options["retina_masks"] = True

    def run(selected_device: str):
        return model.predict(pixels, device=selected_device, verbose=False, **options)[0]

    try:
        result = run(device)
        actual_device = device
    except Exception:
        if not fallback_to_cpu or device == "cpu":
            raise
        result = run("cpu")
        actual_device = "cpu"

    masks = mask_array(result, output_width, output_height, native=native)
    if turns:
        masks = [inverse_mask(mask, turns) for mask in masks]
    if any(mask.shape != (source_height, source_width) for mask in masks):
        raise ValueError("分割适配器输出掩膜尺寸与原图不一致")
    return masks, actual_device
