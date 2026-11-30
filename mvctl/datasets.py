"""Read and verify versioned MV sample manifests."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath


SPLITS = ("train", "val", "test")
SHA256 = re.compile(r"[0-9a-f]{64}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def relative_path(value: str) -> PurePosixPath:
    """Accept a portable path relative to whichever root the caller supplies."""
    if not isinstance(value, str) or not value or "\\" in value or ":" in value:
        raise ValueError(f"invalid relative path: {value!r}")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or path.as_posix() != value or value == ".":
        raise ValueError(f"invalid relative path: {value!r}")
    return path


def load_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not manifest.get("dataset_id"):
        raise ValueError(f"{path}: expected dataset manifest schema version 1")
    splits = manifest.get("splits")
    if not isinstance(splits, dict) or set(splits) != set(SPLITS):
        raise ValueError(f"{path}: expected train, val and test split records")
    assigned_groups = set()
    for split, item in splits.items():
        groups = item.get("groups") if isinstance(item, dict) else None
        if not isinstance(groups, list) or any(type(group) is not int or group < 0 for group in groups):
            raise ValueError(f"{path}: invalid groups for {split}")
        if len(set(groups)) != len(groups) or assigned_groups.intersection(groups):
            raise ValueError(f"{path}: duplicate scene groups in {split}")
        assigned_groups.update(groups)
        count = item.get("count")
        if type(count) is not int or count < 0:
            raise ValueError(f"{path}: invalid sample count for {split}")
        relative_path(item.get("file"))
        if not SHA256.fullmatch(str(item.get("sha256"))):
            raise ValueError(f"{path}: invalid split checksum for {split}")
    return manifest


def load_split(path: Path, split: str) -> list[dict]:
    manifest = load_manifest(path)
    if split not in manifest["splits"]:
        raise ValueError(f"{path}: unknown split {split!r}")
    spec = manifest["splits"][split]
    split_path = path.parent / spec["file"]
    raw = split_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["sha256"]:
        raise ValueError(f"{split_path}: split checksum mismatch")
    rows = []
    seen = set()
    for line_number, line in enumerate(raw.splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"{split_path}:{line_number}: expected sample object")
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen:
            raise ValueError(f"{split_path}:{line_number}: invalid or duplicate sample ID")
        seen.add(sample_id)
        if type(row.get("group")) is not int or row["group"] not in spec["groups"]:
            raise ValueError(f"{split_path}:{line_number}: sample group is outside {split}")
        if row.get("schema_version") not in (1, 2, 3) or not row.get("source"):
            raise ValueError(f"{split_path}:{line_number}: expected source and render label schema 1, 2 or 3")
        for key in ("image", "label"):
            relative_path(row.get(key))
            if not SHA256.fullmatch(str(row.get(f"{key}_sha256"))):
                raise ValueError(f"{split_path}:{line_number}: invalid {key} checksum")
        rows.append(row)
    if len(rows) != spec["count"]:
        raise ValueError(f"{split_path}: expected {spec['count']} records, got {len(rows)}")
    return rows


def verify_sample(root: Path, row: dict) -> None:
    for key in ("image", "label"):
        path = root / relative_path(row[key])
        try:
            digest = sha256_file(path)
        except OSError as error:
            raise ValueError(f"{row['sample_id']}: cannot read {key} {path}: {error.strerror}") from error
        if digest != row[f"{key}_sha256"]:
            raise ValueError(f"{row['sample_id']}: {key} checksum mismatch at {path}")


def validate_manifest(path: Path, root: Path | None = None) -> dict:
    """Validate split identities, and optionally verify all image and label bytes."""
    manifest = load_manifest(path)
    owners = {}
    counts = {}
    digests = {}
    for split in SPLITS:
        rows = load_split(path, split)
        counts[split] = len(rows)
        digests[split] = manifest["splits"][split]["sha256"]
        for row in rows:
            for field in ("sample_id", "image", "label", "image_sha256", "label_sha256"):
                key = (field, row[field])
                owner = owners.setdefault(key, split)
                if owner != split:
                    raise ValueError(f"{field} {row[field]!r} overlaps {owner} and {split}")
            if root is not None:
                verify_sample(root, row)
    return {
        "dataset_id": manifest["dataset_id"],
        "counts": counts,
        "split_sha256": digests,
        "files_verified": root is not None,
    }
