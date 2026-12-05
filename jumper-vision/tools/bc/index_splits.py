"""Split a BC JSONL index using frozen split metadata or the legacy group rule."""

from __future__ import annotations

import json
from pathlib import Path


def record_split(record: dict, val_group: int = 6, test_group: int = 7) -> str:
    """单条索引记录属于哪个划分：显式 split 优先，缺省时沿用 group 6/7 旧规则。"""
    if "split" in record:
        return str(record["split"])
    group = record.get("group")
    return "test" if group == test_group else "val" if group == val_group else "train"


def split_index(index: Path, out_dir: Path, val_group: int = 6, test_group: int = 7) -> dict:
    explicit_splits = None
    with index.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            record = json.loads(line)
            present = "split" in record
            if explicit_splits is None:
                explicit_splits = present
            elif explicit_splits != present:
                raise ValueError(
                    f"{index}:{line_number}: split 字段必须在整个索引中全部存在或全部缺省"
                )
            if present and record["split"] not in ("train", "val", "test"):
                raise ValueError(
                    f"{index}:{line_number}: split 必须是 train、val 或 test"
                )

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {name: out_dir / f"{name}.jsonl" for name in ("train", "val", "test")}
    handles = {name: path.open("w", encoding="utf-8") for name, path in paths.items()}
    counts = {name: 0 for name in paths}
    with index.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            name = record_split(record, val_group, test_group)
            handles[name].write(line)
            counts[name] += 1
    for handle in handles.values():
        handle.close()
    return {"paths": {name: str(path) for name, path in paths.items()}, "counts": counts}
