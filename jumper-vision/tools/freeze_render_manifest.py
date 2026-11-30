#!/usr/bin/env python3
"""把渲染目录按场景组冻结成 mvctl 数据集清单。

逐图记录图像、标签和 SHA-256，清单与分片写入 `--out` 所在目录，供
`mvctl dataset build --manifest` 使用。渲染目录需包含 `images/` 和 `labels/`，
标签为 `schema_version` 1（单跳线）、2（多跳线）或 3（混合元件）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path, PurePosixPath


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_groups(value: str) -> set[int]:
    groups = set()
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            first, last = part.split("-", 1)
            groups.update(range(int(first), int(last) + 1))
        else:
            groups.add(int(part))
    return groups


def relative(path: Path, root: Path) -> str:
    return PurePosixPath(path.resolve().relative_to(root.resolve()).as_posix()).as_posix()


def freeze(root: Path, data_dirs: list[Path], dataset_id: str, split_groups: dict[str, set[int]],
           out: Path) -> dict[str, int]:
    for first in split_groups:
        for second in split_groups:
            if first < second and split_groups[first] & split_groups[second]:
                raise SystemExit(f"组 {first} 与 {second} 重叠")

    rows: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    seen = set()
    labels = sorted(label for data in data_dirs for label in (data / "labels").glob("*.json"))
    for label in labels:
        payload = json.loads(label.read_text(encoding="utf-8"))
        if payload.get("schema_version") not in (1, 2, 3):
            raise SystemExit(f"{label}: 需要 schema_version 1、2 或 3")
        group = payload.get("group")
        if type(group) is not int:
            raise SystemExit(f"{label}: 缺少整数 group")
        matches = [name for name, groups in split_groups.items() if group in groups]
        if len(matches) != 1:
            raise SystemExit(f"{label}: group {group} 不在任一划分中")
        sample_id = label.stem
        if sample_id in seen:
            raise SystemExit(f"重复 sample_id: {sample_id}")
        seen.add(sample_id)
        image = (label.parent.parent / payload["image"]["path"]).resolve()
        if not image.exists():
            raise SystemExit(f"{label}: 图像不存在 {image}")
        source_name = label.parent.parent.name
        source_name = source_name[8:] if source_name.startswith("jumpers_") else source_name
        rows[matches[0]].append({
            "sample_id": sample_id,
            "group": group,
            "schema_version": payload["schema_version"],
            "source": source_name,
            "image": relative(image, root),
            "label": relative(label, root),
            "image_sha256": sha256(image),
            "label_sha256": sha256(label),
        })

    out.parent.mkdir(parents=True, exist_ok=True)
    specs = {}
    for split, records in rows.items():
        records.sort(key=lambda row: row["sample_id"])
        split_path = out.parent / f"{dataset_id}-{split}.jsonl"
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", delete=False,
                                         dir=split_path.parent, prefix=".split-") as handle:
            handle.write(content)
            temporary = Path(handle.name)
        os.replace(temporary, split_path)
        specs[split] = {
            "file": split_path.name,
            "sha256": hashlib.sha256(content.encode()).hexdigest(),
            "groups": sorted({row["group"] for row in records}),
            "count": len(records),
        }

    manifest = {"schema_version": 1, "dataset_id": dataset_id, "splits": specs}
    temporary = out.with_suffix(out.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    os.replace(temporary, out)
    return {name: len(records) for name, records in rows.items()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True, help="数据根，图像路径相对它解析")
    parser.add_argument("--data", type=Path, nargs="+", required=True,
                        help="一个或多个渲染目录，相对 --root；各目录的 labels/ 合并冻结")
    parser.add_argument("--out", type=Path, required=True, help="清单路径")
    parser.add_argument("--dataset-id", required=True)
    parser.add_argument("--train-groups", required=True, help="如 0-5,8-11")
    parser.add_argument("--val-groups", required=True)
    parser.add_argument("--test-groups", required=True)
    options = parser.parse_args()

    root = options.root.resolve()
    counts = freeze(
        root,
        [(root / data).resolve() for data in options.data],
        options.dataset_id,
        {
            "train": parse_groups(options.train_groups),
            "val": parse_groups(options.val_groups),
            "test": parse_groups(options.test_groups),
        },
        options.out,
    )
    print(json.dumps({"counts": counts, "out": str(options.out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()