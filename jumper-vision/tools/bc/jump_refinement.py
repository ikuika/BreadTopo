"""Local landing proposals for BC jumps using a predicted instance mask."""

from __future__ import annotations

import numpy as np

from .geometry import direction_vector


def _supports_landing(mask: np.ndarray, position: np.ndarray,
                      heading: np.ndarray) -> bool:
    """Require target-mask support at the landing and just beyond it."""
    locations = position + np.array([0.0, 4.0, 8.0])[:, None] * heading
    pixels = np.rint(locations).astype(np.intp)
    height, width = mask.shape
    x, y = pixels.T
    inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    if not inside[0] or not mask[y[0], x[0]]:
        return False
    return bool(mask[y[1:][inside[1:]], x[1:][inside[1:]]].any())


def mask_supports(mask: np.ndarray, position: np.ndarray, heading: np.ndarray) -> bool:
    """落点及其前方一小段都在目标线掩膜上；与 landing_candidates 用同一判据。"""
    return _supports_landing(mask, position, heading)


def mask_has_gap(mask: np.ndarray, position: np.ndarray, heading: np.ndarray,
                 length: float, step: float = 4.0) -> bool:
    """朝向 length 像素内是否出现目标线掩膜缺口（遮挡或已离线）。"""
    samples = np.arange(step, length, step)
    if len(samples) == 0:
        return False
    points = position[None] + samples[:, None] * heading[None]
    pixels = np.rint(points).astype(np.intp)
    height, width = mask.shape
    x, y = pixels.T
    inside = (0 <= x) & (x < width) & (0 <= y) & (y < height)
    supported = np.zeros(len(samples), dtype=bool)
    supported[inside] = mask[y[inside], x[inside]].astype(bool)
    return bool((~supported).any())


def landing_candidates(mask: np.ndarray, departure: np.ndarray, nominal: np.ndarray,
                       heading: np.ndarray, min_step: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Propose nearby mask-supported landings when the original jump lacks support."""
    if _supports_landing(mask, nominal, heading):
        return []

    length = float(np.linalg.norm(nominal - departure))
    candidates = []
    seen = set()
    for turn in (0, -1, 1, -2, 2):
        direction = direction_vector(turn, heading)
        for offset in (0.0, -4.0, 4.0, -8.0, 8.0):
            distance = length + offset
            if not min_step <= distance <= 64.0:
                continue
            target = departure + distance * direction
            pixel = tuple(np.rint(target).astype(np.intp))
            if pixel in seen:
                continue
            seen.add(pixel)
            if _supports_landing(mask, target, direction):
                candidates.append((target, direction))
    return sorted(candidates, key=lambda item: np.linalg.norm(item[0] - nominal))
