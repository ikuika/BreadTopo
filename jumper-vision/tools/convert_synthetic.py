#!/usr/bin/env python3
"""把 image-modeling 的合成标签转换成 YOLO 数据集。

跳线（默认）：
  检测  0 wire_endpoint（part_mask 的 2/3 类）、1 wire（visible_bbox_xywh）
  分割  0 wire（可见掩膜多边形）
  分割可用 `--bridge-occlusions` 沿完整中心线补全遮挡段。中心线与管宽都来自
  渲染真值，不引入额外标注。
  pose  默认每个端点一个实例、1 个 wire_exit 关键点。

电阻（`--component resistor`，需要 schema_version 3）：
  检测  0 resistor_body（part_mask 的 1 类，排除引脚）
  分割  0 resistor_body（同上，可见本体像素的凸包）
  本体被跳线切断时凸包仍给出单一实例；引脚像素不进入标签。
  电阻 pose（`--component resistor --task pose`）：每个电阻一个实例，
  2 个关键点 = 两个引脚孔口，按 (u, v) 排序保证顺序稳定。

支持单线（schema_version 1 的 `jumper`）、多线（schema_version 2 的 `jumpers`）
和混合场景（schema_version 3，只读取被选中的元件类型）。样本带 `group` 时可按组
划分，避免同场景同时进入训练与验证。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from vision.frozen_data import load_frozen_split, read_frozen_sample
from yolo_labels import components, get_task


def _split(stems: list[str], val_ratio: float, seed: int):
    ordered = sorted(stems)
    random.Random(seed).shuffle(ordered)
    val_count = max(1, round(len(ordered) * val_ratio)) if len(ordered) > 1 else 0
    return ordered[val_count:], ordered[:val_count]


def _group_split(groups: dict[str, int | None], val_groups: set[int], test_groups: set[int]):
    if any(group is None for group in groups.values()):
        raise SystemExit("有样本缺少 group 字段，无法按组划分")
    train = [stem for stem, group in groups.items() if group not in val_groups | test_groups]
    val = [stem for stem, group in groups.items() if group in val_groups]
    test = [stem for stem, group in groups.items() if group in test_groups]
    return sorted(train), sorted(val), sorted(test)


def _training_rotations(stems):
    """Give each training image one orientation and keep half in the source frame."""
    ordered = sorted(stems, key=lambda stem: hashlib.sha256(stem.encode()).digest())
    cycle = (0, 1, 0, 2, 0, 3)
    return {stem: cycle[index % len(cycle)] for index, stem in enumerate(ordered)}


def _rotate_segment_lines(lines, width, height, quarter_turns):
    """Rotate normalized contour pixel coordinates to match np.rot90."""
    rotated = []
    for line in lines:
        class_id, *coordinates = line.split()
        points = np.asarray(coordinates, dtype=float).reshape(-1, 2)
        x, y = points.T
        right, bottom = (width - 1) / width, (height - 1) / height
        transforms = ((x, y), (y, right - x), (right - x, bottom - y), (bottom - y, x))
        points = np.clip(np.column_stack(transforms[quarter_turns]), 0, 1)
        rotated.append(class_id + " " + " ".join(f"{value:.6f}" for value in points.flat))
    return rotated


def _write_dataset(options, out, samples_by_stem, splits, provenance) -> None:
    task = get_task(options.component, options.task)
    rotations = _training_rotations(splits["train"]) if options.rotate_train_orthogonal else {}
    for split, stems in splits.items():
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        for stem in stems:
            data, image_path, source = samples_by_stem[stem]
            width = int(data["image"]["width"])
            height = int(data["image"]["height"])
            image_out = out / "images" / split / image_path.name

            lines = task.lines(data, source, width, height,
                               bridge=options.bridge_occlusions, epsilon=options.poly_epsilon)
            turns = rotations.get(stem, 0) if split == "train" else 0
            if turns:
                with Image.open(image_path) as image:
                    transpose = (None, Image.Transpose.ROTATE_90,
                                 Image.Transpose.ROTATE_180, Image.Transpose.ROTATE_270)
                    image.transpose(transpose[turns]).save(image_out)
                lines = _rotate_segment_lines(lines, width, height, turns)
            else:
                shutil.copy2(image_path, image_out)
            (out / "labels" / split / f"{stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8",
            )

    yaml = (
        f"path: {options.out.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
    )
    if splits["test"]:
        yaml += "test: images/test\n"
    (out / "data.yaml").write_text(yaml + task.yaml_fields(), encoding="utf-8")
    manifest = {"task": options.task, "component": options.component,
                **provenance, **splits}
    if task.keypoint is not None:
        manifest["pose_keypoint"] = task.keypoint
    if rotations:
        manifest["train_rotation_deg_ccw"] = {stem: 90 * k for stem, k in rotations.items()}
    (out / "split.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _convert_manifest(options, parser) -> dict:
    if options.val_groups or options.test_groups or options.val_ratio != 0.2 or options.seed != 7:
        parser.error("--manifest 已冻结划分，不能再指定分组、比例或随机种子")
    if options.out.exists() and (not options.out.is_dir() or any(options.out.iterdir())):
        parser.error("--manifest 需要新目录或空目录，避免旧图像混入")

    samples_by_stem = {}
    splits = {}
    split_sha256 = {}
    for split in ("train", "val", "test"):
        manifest, rows = load_frozen_split(options.manifest, split)
        split_sha256[split] = manifest["splits"][split]["sha256"]
        splits[split] = []
        for row in rows:
            image_path, label_path, data = read_frozen_sample(options.root, row)
            stem = image_path.stem
            if stem in samples_by_stem:
                parser.error(f"YOLO 输出文件名冲突：{stem}")
            samples_by_stem[stem] = (data, image_path, label_path.parent.parent)
            splits[split].append(stem)
    provenance = {"dataset_id": manifest["dataset_id"], "split_sha256": split_sha256}
    options.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".yolo-convert-", dir=options.out.parent) as temporary:
        stage = Path(temporary)
        _write_dataset(options, stage, samples_by_stem, splits, provenance)
        os.replace(stage, options.out)
    return splits


def _convert_source(options) -> dict:
    labels = sorted((options.src / "labels").glob("*.json"))
    if not labels:
        raise SystemExit(f"没有找到标签：{options.src / 'labels'}")
    data_by_stem = {path.stem: json.loads(path.read_text(encoding="utf-8")) for path in labels}
    if options.component == "resistor":
        from yolo_labels.resistor import SCHEMA_ERROR

        invalid = sorted(stem for stem, data in data_by_stem.items()
                         if data.get("schema_version", 1) < 3)
        if invalid:
            raise SystemExit(f"{SCHEMA_ERROR}，例如 {invalid[0]}")
    val_groups = {int(value) for value in options.val_groups.split(",") if value.strip()}
    test_groups = {int(value) for value in options.test_groups.split(",") if value.strip()}
    if val_groups or test_groups:
        groups = {stem: data.get("group") for stem, data in data_by_stem.items()}
        train_stems, val_stems, test_stems = _group_split(groups, val_groups, test_groups)
    else:
        train_stems, val_stems = _split(list(data_by_stem), options.val_ratio, options.seed)
        test_stems = []
    splits = {"train": train_stems, "val": val_stems, "test": test_stems}
    samples_by_stem = {
        stem: (data, options.src / data["image"]["path"], options.src)
        for stem, data in data_by_stem.items()
    }
    provenance = {
        "source": str(options.src.resolve()),
        "val_groups": sorted(val_groups),
        "test_groups": sorted(test_groups),
    }
    _write_dataset(options, options.out, samples_by_stem, splits, provenance)
    return splits


def main() -> None:
    parser = argparse.ArgumentParser()
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--src", type=Path, help="render.py 的输出目录（旧入口）")
    inputs.add_argument("--manifest", type=Path, help="冻结的数据集清单")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="清单的数据根目录，包含 data/")
    parser.add_argument("--out", type=Path, required=True, help="YOLO 数据集输出目录")
    parser.add_argument("--task", choices=("detect", "segment", "pose"), default="detect")
    parser.add_argument(
        "--component", choices=components(), default="jumper",
        help="选择当前源码包提供的元件标签适配器",
    )
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--val-groups", default="", help="按 group 划分时验证集的组，逗号分隔")
    parser.add_argument("--test-groups", default="", help="按 group 划分时测试集的组，逗号分隔")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--bridge-occlusions",
        action="store_true",
        help="分割任务：沿完整中心线补全遮挡段，生成整根线的标签",
    )
    parser.add_argument(
        "--poly-epsilon",
        type=float,
        default=1.25,
        help="分割多边形 approxPolyDP 阈值（像素），默认 1.25",
    )
    parser.add_argument(
        "--rotate-train-orthogonal", action="store_true",
        help="冻结分割清单：训练图约一半原向，其余均分逆时针 90/180/270 度；每张只保留一个版本",
    )
    options = parser.parse_args()
    if options.rotate_train_orthogonal and (not options.manifest or options.task != "segment"):
        parser.error("--rotate-train-orthogonal 需要 --manifest 和 --task segment")
    if options.component == "resistor" and options.bridge_occlusions:
        parser.error("电阻本体没有中心线，不能使用 --bridge-occlusions")

    splits = _convert_manifest(options, parser) if options.manifest else _convert_source(options)
    print(
        f"[{options.task}] train={len(splits['train'])} val={len(splits['val'])} "
        f"test={len(splits['test'])} out={options.out.resolve()}",
        flush=True,
    )


if __name__ == "__main__":
    main()
