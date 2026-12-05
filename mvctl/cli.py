"""Route project commands to the existing module entry points."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from .execution import launch

ROOT = Path(__file__).resolve().parents[1]

PYTHON_COMMANDS = {
    ("workbench",): ("shigou-workbench/launch.py",),
    ("board-map",): ("-m", "boardmap"),
    ("netlist", "from-vision"): ("-m", "circuit2net.vision"),
    ("netlist",): ("-m", "circuit2net"),
    ("render", "board"): ("image-modeling/tools/render_dataset.py",),
    ("render", "jumpers-parallel"): ("image-modeling/jumper/parallel.py",),
    ("dataset", "build"): ("jumper-vision/tools/convert_synthetic.py",),
    ("dataset", "freeze"): ("jumper-vision/tools/freeze_render_manifest.py",),
    ("dataset", "bc-index"): ("-m", "bc.index_build"),
    ("dataset", "pair-crops"): ("jumper-vision/tools/build_pair_dataset.py",),
    ("dataset", "centerlines"): ("jumper-vision/tools/export_centerlines.py",),
    ("train", "yolo"): ("jumper-vision/train/train_yolo.py",),
    ("train", "bc"): ("-m", "bc.train"),
    ("train", "bc-stage2"): ("-m", "bc.train_stage2"),
    ("train", "bc-dagger"): ("-m", "bc.dagger_loop"),
    ("train", "wire-foreground"): ("-m", "bc.foreground"),
    ("train", "bc-sequence"): ("-m", "bc.train_sequence"),
    ("train", "bc-rl"): ("-m", "bc.train_rl"),
    ("train", "bc-online-rl"): ("-m", "bc.train_online_rl"),
    ("eval", "yolo"): ("jumper-vision/train/validate_yolo.py",),
    ("eval", "seg-pairs"): ("jumper-vision/tools/eval_seg_pairs.py",),
    ("eval", "resistor-pose"): ("jumper-vision/tools/eval_resistor_pose.py",),
    ("eval", "mbest-pairs"): ("jumper-vision/tools/eval_mbest_pairs.py",),
    ("eval", "audit-pairing"): ("jumper-vision/tools/audit_pairing.py",),
    ("eval", "bc"): ("-m", "bc.pair_audit"),
    ("eval", "bc-merge"): ("-m", "bc.eval_merge"),
    ("eval", "bc-infer"): ("-m", "bc.infer"),
    ("eval", "bc-future-path"): ("-m", "bc.eval_future_path"),
    ("eval", "llm-pairs"): ("jumper-vision/tools/eval_llm_pairs.py",),
    ("annotate", "photo"): ("jumper-vision/tools/annotate_photo.py",),
}
COMMANDS = (*PYTHON_COMMANDS, ("render", "jumpers"))
PUBLIC_TRAINING_COMMANDS = (
    ("render", "jumpers"), ("dataset", "freeze"), ("dataset", "build"),
    ("dataset", "bc-index"),
    ("train", "yolo"), ("train", "bc"),
)
FORWARD_DATASET_ID = {("dataset", "freeze")}


def _forward(command: tuple[str, ...], argv: list[str], *, public_training=False) -> int:
    wrapper = argparse.ArgumentParser(
        add_help=False, allow_abbrev=False, prog=f"mvctl {' '.join(command)}"
    )
    wrapper.add_argument("--config", type=Path)
    wrapper.add_argument("--record-dir", type=Path)
    wrapper.add_argument("--dataset-id", help="在运行记录中注明登记的数据版本")
    wrapper.add_argument("--dry-run", action="store_true")
    if command == ("render", "jumpers"):
        wrapper.add_argument("--blender", default=os.environ.get("BLENDER", "blender"))
    if "--" in argv:
        separator = argv.index("--")
        args, before = wrapper.parse_known_args(argv[:separator])
        remaining = before + argv[separator + 1:]
    else:
        args, remaining = wrapper.parse_known_args(argv)

    config = None
    configured = []
    if args.dataset_id and command in FORWARD_DATASET_ID and "--dataset-id" not in remaining:
        remaining += ["--dataset-id", args.dataset_id]
    if args.config:
        config = json.loads(args.config.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("command") != list(command):
            wrapper.error("配置的 command 与当前子命令不一致")
        configured = config.get("args")
        if not isinstance(configured, list) or any(not isinstance(item, str) for item in configured):
            wrapper.error("配置的 args 必须是字符串数组")

    if command == ("render", "jumpers"):
        process = [
            args.blender, "-b", "--factory-startup", "--python-exit-code", "1",
            "--python", str(ROOT / "image-modeling/jumper/render.py"), "--",
        ]
        if public_training:
            process.append("--jumpers-only")
    else:
        entry = ("-m", "bc.public_index_build") if (
            public_training and command == ("dataset", "bc-index")
        ) else PYTHON_COMMANDS[command]
        target = list(entry) if entry[0] == "-m" else [str(ROOT / entry[0])]
        process = [sys.executable, *target]

    full_command = [*process, *configured, *remaining]
    if args.dry_run:
        print(json.dumps(full_command, ensure_ascii=False))
        return 0

    import_roots = [ROOT, ROOT / "board-map", ROOT / "circuit-netlist", ROOT / "jumper-vision/tools"]
    python_path = [str(path) for path in import_roots]
    if os.environ.get("PYTHONPATH"):
        python_path.append(os.environ["PYTHONPATH"])
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(python_path)}
    dataset_id = args.dataset_id or (config.get("dataset_id") if config else None)
    return launch(full_command, environment, ROOT, config, args.record_dir, dataset_id)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mvctl",
        description="MV 项目入口。业务子命令接受原始脚本参数，也支持 --config、--dry-run 和 --record-dir。",
        epilog=("业务入口：" + "，".join(" ".join(key) for key in COMMANDS)
                + "。公开训练入口见 mvctl --public-training --help。"),
    )
    subparsers = parser.add_subparsers(dest="action", required=True)
    show = subparsers.add_parser("show", help="查询基线和实验记录")
    show.add_argument("reference", nargs="?", help="省略时列出基线别名")
    show.add_argument("--verify", action="store_true", help="核对本地实验产物")
    compare = subparsers.add_parser("compare", help="仅在评测口径匹配时比较")
    compare.add_argument("left")
    compare.add_argument("right")
    compare.add_argument("--metric", default="pair_f1")
    validate = subparsers.add_parser("validate", help="校验登记字段、别名与规范 split 摘要")
    validate.add_argument("--base", help="Git 基准版本，用于严格校验新增或实质修改的 run/eval 并阻止新增登记警告")
    from .handoff import PURPOSES, RECORD_GROUPS
    handoff = subparsers.add_parser("handoff", help="按登记预览或拉取团队交接文件")
    handoff.add_argument("kind", choices=("run", "eval"))
    handoff.add_argument("record_id")
    handoff.add_argument("purpose", choices=PURPOSES)
    handoff.add_argument("--pull", action="store_true", help="下载缺少的文件，校验哈希后落位")
    handoff.add_argument("--hf", default="hf", help="指定 Hugging Face CLI 可执行文件")
    archive = subparsers.add_parser("archive", help="预览指定产物的 Bucket 归档或回读核验")
    archive.add_argument("kind", choices=RECORD_GROUPS)
    archive.add_argument("record_id")
    archive.add_argument("--bucket", required=True, help="hf://buckets/<owner>/<bucket>")
    archive.add_argument("--path", action="append", required=True, help="已登记的相对文件路径，可重复传入")
    archive.add_argument("--read-back", action="store_true", help="回读目标文件并核验哈希")
    archive.add_argument("--hf", default="hf", help="指定 Hugging Face CLI 可执行文件")
    dataset = subparsers.add_parser("dataset", help="检查冻结清单或构建派生数据")
    dataset_actions = dataset.add_subparsers(dest="dataset_action", required=True)
    verify = dataset_actions.add_parser("verify", help="核对清单及可选文件哈希")
    verify.add_argument("manifest", type=Path)
    verify.add_argument("--root", type=Path, help="实际数据所在的工作区根目录")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["--public-training"]:
        return _public_training(argv[1:])
    parser = _parser()
    try:
        if argv and (len(argv) == 1 or argv[1:] == ["--help"]):
            matches = [" ".join(key) for key in COMMANDS if len(key) > 1 and key[0] == argv[0]]
            if matches and (argv[0] != "netlist" or len(argv) == 1):
                print("\n".join(f"python -m mvctl {match} --help" for match in matches))
                if argv[0] == "dataset":
                    print("python -m mvctl dataset verify --help")
                    print("python -m mvctl dataset freeze --help")
                return 0
        for command in COMMANDS:
            if tuple(argv[:len(command)]) == command:
                return _forward(command, argv[len(command):])
        args = parser.parse_args(argv)
        if args.action == "dataset":
            from . import datasets
        else:
            from . import registry
        if args.action == "show":
            if args.reference is None and args.verify:
                parser.error("--verify 需要基线别名或实验 ID")
            result = (registry.show(ROOT, args.reference, verify=args.verify)
                      if args.reference else registry.load_registry(ROOT)["aliases"])
        elif args.action == "compare":
            result = registry.compare(ROOT, args.left, args.right, args.metric)
        elif args.action == "validate":
            result = registry.validate(ROOT, base=args.base)
        elif args.action == "handoff":
            from .handoff import restore_handoff
            result = restore_handoff(ROOT, registry.load_registry(ROOT), args.kind,
                                     args.record_id, args.purpose, pull=args.pull, hf=args.hf)
        elif args.action == "archive":
            from .handoff import archive_plan
            result = archive_plan(ROOT, registry.load_registry(ROOT), args.kind, args.record_id,
                                  args.bucket, args.path, read_back=args.read_back, hf=args.hf)
        else:
            result = datasets.validate_manifest(args.manifest, root=args.root)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        parser.exit(2, f"mvctl: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.action == "compare":
        return 2 if not result["comparable"] else 0
    if args.action in ("validate", "handoff", "archive"):
        return 2 if result["errors"] else 0
    return 0


def _public_training(argv: list[str]) -> int:
    prefix = "mvctl --public-training"
    commands = "\n".join(f"  {prefix} {' '.join(command)} --help"
                         for command in PUBLIC_TRAINING_COMMANDS)
    if not argv or argv == ["--help"]:
        print(f"公开训练入口\n{commands}")
        return 0
    for command in PUBLIC_TRAINING_COMMANDS:
        if tuple(argv[:len(command)]) == command:
            try:
                return _forward(command, argv[len(command):], public_training=True)
            except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                print(f"{prefix}: {exc}", file=sys.stderr)
                return 2
    print(f"{prefix}: 未开放此命令\n{commands}", file=sys.stderr)
    return 2
