"""Capture the configuration and exit status of explicitly recorded launches."""

from __future__ import annotations

import importlib.metadata
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

TRACKED_PACKAGES = ("numpy", "opencv-python", "opencv-python-headless", "Pillow",
                    "scipy", "torch", "torchvision", "ultralytics")


def _git(root: Path, *args: str) -> str | None:
    try:
        result = subprocess.run(["git", "-C", str(root), *args], text=True,
                                capture_output=True, check=False)
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def _environment() -> dict:
    packages = {}
    for package in TRACKED_PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return {"python": sys.version.split()[0], "packages": packages}


def _write(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def launch(command: list[str], environment: dict[str, str], root: Path,
           config: dict | None, record_dir: Path | None, dataset_id: str | None) -> int:
    if record_dir is None:
        status = subprocess.call(command, env=environment)
        return status if status >= 0 else 128 - status

    attempt_id = uuid4().hex
    directory = record_dir / "attempts" / attempt_id
    directory.mkdir(parents=True)
    receipt = directory / "launch.json"
    changes = _git(root, "status", "--porcelain")
    snapshot = {
        "schema_version": 1,
        "run_id": record_dir.resolve().name,
        "attempt_id": attempt_id,
        "state": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "cwd": str(Path.cwd()),
        "argv": command,
        "dataset_id": dataset_id,
        "git_sha": _git(root, "rev-parse", "HEAD"),
        "git_dirty": bool(changes) if changes is not None else None,
        "environment": _environment(),
        "config": config,
    }
    _write(receipt, snapshot)
    try:
        status = subprocess.call(command, env=environment)
    except (OSError, KeyboardInterrupt) as exc:
        _write(receipt, {**snapshot, "state": "interrupted", "error": type(exc).__name__,
                         "finished_at": datetime.now(timezone.utc).isoformat()})
        raise
    _write(receipt, {**snapshot, "state": "finished", "exit_code": status,
                     "finished_at": datetime.now(timezone.utc).isoformat()})
    return status if status >= 0 else 128 - status
