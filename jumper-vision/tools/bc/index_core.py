"""Build ground-truth BC trace indexes from rendered samples or frozen manifests."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from vision.frozen_data import jumper_instances, load_frozen_split, read_frozen_sample

from .geometry import resample, runs


def _jumpers(data: dict) -> list[dict]:
    return jumper_instances(data)


def _image_info(data: dict) -> tuple[str, int, int]:
    raw = data.get("image_path") or data.get("image")
    if isinstance(raw, dict):
        return raw.get("path"), int(raw["width"]), int(raw["height"])
    return raw, int(data["width"]), int(data["height"])


def _mask_path(src: Path, stem: str, instance_id: int, multi: bool) -> Path | None:
    masks = src / "masks"
    if multi:
        candidate = masks / f"{stem}_j{instance_id:03d}.png"
        if candidate.is_file():
            return candidate
    single = masks / f"{stem}.png"
    return single if single.is_file() else None


def _binary_mask(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 127


def _start_endpoint(record: dict) -> str | None:
    """Return the exit nearest to points[0], the BC trace's initial endpoint."""
    origin = record["points"][0]
    best, best_distance = None, math.inf
    for item in record["candidates"]:
        if item["endpoint_id"] not in record["exits"]:
            continue
        distance = math.hypot(item["u"] - origin[0], item["v"] - origin[1])
        if distance < best_distance:
            best, best_distance = item["endpoint_id"], distance
    return best


def _image_endpoints(candidates: list[dict]) -> list[dict]:
    """Convert indexed exits to the shared endpoint-assignment input structure."""
    endpoints = []
    for item in candidates:
        if not item.get("in_frame", True):
            continue
        base = item.get("housing_base") or (item["u"], item["v"])
        endpoints.append({
            "u": float(item["u"]), "v": float(item["v"]), "conf": 1.0,
            "box": (float(base[0]), float(base[1]), float(base[0]), float(base[1])),
            "exit_u": float(item["u"]), "exit_v": float(item["v"]),
            "endpoint_id": item["endpoint_id"],
        })
    return endpoints


def _endpoint_id(stem: str, instance_id: int, index: int) -> str:
    return f"{stem}_j{instance_id}_e{index}"


def _visibility(points: list[tuple[float, float]], mask: np.ndarray | None,
                radius: int = 1) -> list[bool]:
    """Sample line visibility; slightly dilate masks to tolerate raster edges."""
    if mask is None:
        return [True] * len(points)
    if radius > 0:
        padded = np.pad(mask, radius, mode="constant", constant_values=False)
        grown = np.zeros_like(mask)
        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                grown |= padded[radius + dy:radius + dy + mask.shape[0],
                                radius + dx:radius + dx + mask.shape[1]]
        mask = grown
    height, width = mask.shape
    flags = []
    for u, v in points:
        x, y = int(round(u)), int(round(v))
        flags.append(bool(mask[y, x]) if 0 <= x < width and 0 <= y < height else False)
    return flags


def _render_samples(srcs: list[Path]):
    for src in srcs:
        for label_path in sorted((src / "labels").glob("*.json")):
            yield src, label_path, None, json.loads(label_path.read_text(encoding="utf-8")), {}


def _frozen_samples(root: Path, manifest_path: Path, subsets: tuple[str, ...]):
    for split in subsets:
        manifest, rows = load_frozen_split(manifest_path, split)
        for row in rows:
            image_path, label_path, label = read_frozen_sample(root, row)
            yield label_path.parent.parent, label_path, image_path, label, {
                "sample_id": row["sample_id"],
                "dataset_id": manifest["dataset_id"],
                "split": split,
                "split_sha256": manifest["splits"][split]["sha256"],
            }


def _build_index(samples, out_path: Path, step: float, *, require_masks: bool = False) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counters = {"images": 0, "lines": 0, "points": 0, "hidden": 0, "skipped": 0, "trimmed": 0}
    with out_path.open("w", encoding="utf-8") as handle:
        for src, label_path, image_path, data, provenance in samples:
            image_rel, width, height = _image_info(data)
            jumpers = _jumpers(data)
            if not image_rel or not jumpers:
                counters["skipped"] += 1
                continue
            # v3 mixed labels use instance-suffixed masks even for a single jumper.
            multi = len(jumpers) > 1 or data.get("schema_version", 1) >= 3
            candidates = []
            for jumper in jumpers:
                for endpoint in jumper.get("endpoints") or []:
                    exit_point = endpoint.get("wire_exit") or {}
                    base = endpoint.get("housing_base") or {}
                    if not exit_point or not base:
                        continue
                    candidates.append({
                        "endpoint_id": _endpoint_id(label_path.stem, jumper["instance_id"],
                                                    int(endpoint.get("index", 0))),
                        "u": float(exit_point["u"]),
                        "v": float(exit_point["v"]),
                        "in_frame": bool(exit_point.get("in_frame", True)),
                        "hole_id": endpoint.get("hole_id"),
                        "housing_base": [float(base["u"]), float(base["v"])],
                    })
            counters["images"] += 1
            for jumper in jumpers:
                centerline = jumper.get("centerline") or []
                kept = [point for point in centerline if point.get("in_frame", True)]
                if len(kept) < 2:
                    counters["skipped"] += 1
                    continue
                points = resample([(point["u"], point["v"]) for point in kept], step)
                mask_file = _mask_path(src, label_path.stem, jumper["instance_id"], multi)
                if require_masks and mask_file is None:
                    raise ValueError(f"{label_path}: instance mask missing for jumper {jumper['instance_id']}")
                mask_path = str(mask_file.resolve()) if mask_file is not None else None
                mask = _binary_mask(mask_file) if mask_file is not None else None
                visible = _visibility(points, mask)
                instance_id = jumper["instance_id"]
                exits = [
                    _endpoint_id(label_path.stem, instance_id, int(endpoint.get("index", 0)))
                    for endpoint in jumper.get("endpoints") or []
                ]
                record = {
                    "image": str((image_path if image_path is not None else src / image_rel).resolve()),
                    "stem": label_path.stem,
                    "instance_id": instance_id,
                    "mask": mask_path,
                    "color": jumper.get("color"),
                    "group": data.get("group"),
                    "width": width,
                    "height": height,
                    "points": [[round(u, 3), round(v, 3)] for u, v in points],
                    "visible": visible,
                    "runs": runs(visible),
                    "exits": exits,
                    **provenance,
                    "candidates": candidates,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                counters["lines"] += 1
                counters["points"] += len(points)
                counters["hidden"] += sum(1 for flag in visible if not flag)
    return counters


def build(srcs: list[Path], out_path: Path, step: float = 4.0) -> dict:
    return _build_index(_render_samples(srcs), out_path, step)


def build_frozen(manifest_path: Path, root: Path, subsets: tuple[str, ...],
                 out_path: Path, step: float = 4.0, *, require_masks: bool = False) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".bc-index-", dir=out_path.parent) as temporary:
        stage = Path(temporary) / out_path.name
        counters = _build_index(_frozen_samples(root, manifest_path, subsets), stage, step,
                                require_masks=require_masks)
        os.replace(stage, out_path)
    return counters
