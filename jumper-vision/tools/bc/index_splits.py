"""Split a BC JSONL index using frozen split metadata or the legacy group rule."""

from __future__ import annotations

import json
from pathlib import Path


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
            if explicit_splits:
                name = record["split"]
            else:
                group = record.get("group")
                name = "test" if group == test_group else "val" if group == val_group else "train"
            handles[name].write(line)
            counts[name] += 1
    for handle in handles.values():
        handle.close()
    return {"paths": {name: str(path) for name, path in paths.items()}, "counts": counts}
