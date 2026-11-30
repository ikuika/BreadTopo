"""Build the public ground-truth BC index from a verified frozen manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .index_core import build_frozen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="冻结数据集清单")
    parser.add_argument("--root", type=Path, required=True, help="数据根目录，含图像、标签和掩膜")
    parser.add_argument("--out", type=Path, required=True, help="输出 BC JSONL 索引")
    parser.add_argument("--step", type=float, default=4.0, help="中心线采样间隔（像素）")
    options = parser.parse_args()
    if options.step <= 0:
        parser.error("--step 必须大于 0")

    counts = build_frozen(
        options.manifest,
        options.root.resolve(),
        ("train", "val", "test"),
        options.out,
        options.step,
        require_masks=True,
    )
    print(json.dumps({"counts": counts, "out": str(options.out.resolve())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
