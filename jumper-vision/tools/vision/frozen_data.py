"""Resolve verified inputs for direct scripts using the repository's dataset registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def load_frozen_split(path: Path, split: str) -> tuple[dict, list[dict]]:
    from mvctl.datasets import load_manifest, load_split, validate_manifest

    validate_manifest(path)
    return load_manifest(path), load_split(path, split)


def read_frozen_sample(root: Path, row: dict) -> tuple[Path, Path, dict]:
    from mvctl.datasets import verify_sample

    verify_sample(root, row)
    image_path = root / row["image"]
    label_path = root / row["label"]
    label = json.loads(label_path.read_text(encoding="utf-8"))
    label_group = label.get("group")
    if row.get("source") == "photo":
        # 照片标签的 group 是 session 名，导出清单行写的是 session 映射后的整数场景组。
        session = str(row.get("sample_id", "")).split("/", 1)[0]
        group_ok = label_group == row["group"] or (
            isinstance(label_group, str) and label_group and label_group == session
        )
    else:
        group_ok = label_group == row["group"]
    if label.get("schema_version", 1) != row["schema_version"] or not group_ok:
        raise ValueError(f"{row['sample_id']} 的标签版本或场景组与清单不一致")
    return image_path, label_path, label


def jumper_instances(label: dict) -> list[dict]:
    """兼容 schema 1/2/3：取跳线实例列表，忽略混合标签中的电阻。"""
    if label.get("schema_version", 1) == 1:
        jumper = label.get("jumper")
        return [jumper] if jumper else []
    return label.get("jumpers") or []


# Direct `python tools/<script>.py` and `python -m bc.index_build` put tools/ on
# sys.path. The registry sits in the repository root alongside jumper-vision/.
_REPO_ROOT = str(Path(__file__).resolve().parents[3])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
