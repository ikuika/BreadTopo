"""Photos taken with the board sideways: upright rotation and inverse mapping.

The segmentation and pose models are trained on boards whose long edge is
horizontal, so a board rotated by 90° is out of distribution. These helpers
estimate the nearest 90° rotation from the board quad and map every predicted
coordinate back to the original (unrotated) photo frame.
"""

from __future__ import annotations

import math

import numpy as np


def quad_rotation(quad, min_aspect=1.2):
    """Return k in {0, 1, 2, 3} so ``np.rot90(image, k)`` puts the long edge on +x.

    ``quad`` follows board-map's corner order (top-left, top-right,
    bottom-right, bottom-left). A 180° result is folded back to 0 because the
    segmentation model is insensitive to it and resampling is unnecessary.
    """
    points = np.asarray(quad, dtype=float).reshape(-1, 2)
    if points.shape[0] != 4 or not np.isfinite(points).all():
        return 0
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    longest = int(np.argmax(lengths))
    shortest = float(lengths.min())
    if shortest <= 1e-6 or float(lengths[longest]) / shortest < min_aspect:
        return 0
    dx, dy = edges[longest]
    k = int(round(math.atan2(dy, dx) / (math.pi / 2.0))) % 4
    return 0 if k == 2 else k


def quad_residual_deg(quad, k):
    """Long-edge angle left after applying ``k``, wrapped to [-90, 90] degrees."""
    points = np.asarray(quad, dtype=float).reshape(-1, 2)
    if points.shape[0] != 4:
        return None
    edges = np.roll(points, -1, axis=0) - points
    dx, dy = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
    angle = math.degrees(math.atan2(dy, dx)) - 90.0 * int(k)
    return abs((angle + 90.0) % 180.0 - 90.0)


def rotate_image(image, k):
    """Apply the estimated upright rotation (counter-clockwise in ``np.rot90`` terms)."""
    k %= 4
    return image if k == 0 else np.ascontiguousarray(np.rot90(image, k))


def inverse_points(points, k, width, height):
    """Map points from the rotated frame back to the original frame.

    ``width`` and ``height`` are the original image dimensions.
    """
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    if array.size == 0:
        return array.reshape(0, 2)
    k %= 4
    out = np.empty_like(array)
    if k == 0:
        out[:] = array
    elif k == 1:
        out[:, 0] = width - 1.0 - array[:, 1]
        out[:, 1] = array[:, 0]
    elif k == 2:
        out[:, 0] = width - 1.0 - array[:, 0]
        out[:, 1] = height - 1.0 - array[:, 1]
    else:
        out[:, 0] = array[:, 1]
        out[:, 1] = height - 1.0 - array[:, 0]
    return out


def inverse_point(u, v, k, width, height):
    x, y = inverse_points([[u, v]], k, width, height)[0]
    return float(x), float(y)


def inverse_vector(dx, dy, k):
    """Rotate a direction vector back to the original frame."""
    k %= 4
    if k == 0:
        return float(dx), float(dy)
    if k == 1:
        return float(-dy), float(dx)
    if k == 2:
        return float(-dx), float(-dy)
    return float(dy), float(-dx)


def inverse_box(box, k, width, height):
    """Map an axis-aligned box back to the original frame, keeping x0<=x1, y0<=y1."""
    corners = inverse_points([[box[0], box[1]], [box[2], box[3]]], k, width, height)
    return np.array(
        [corners[:, 0].min(), corners[:, 1].min(), corners[:, 0].max(), corners[:, 1].max()],
        dtype=float,
    )


def inverse_mask(mask, k):
    """Rotate a segmentation mask back to the original frame."""
    k %= 4
    return mask if k == 0 else np.ascontiguousarray(np.rot90(mask, -k))


def inverse_affine(k, width, height):
    """3x3 affine matrix mapping rotated-frame pixels to original-frame pixels."""
    k %= 4
    if k == 0:
        return np.eye(3)
    if k == 1:
        return np.array([[0.0, -1.0, width - 1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    if k == 2:
        return np.array(
            [[-1.0, 0.0, width - 1.0], [0.0, -1.0, height - 1.0], [0.0, 0.0, 1.0]]
        )
    return np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, height - 1.0], [0.0, 0.0, 1.0]])
