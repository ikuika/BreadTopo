"""Resolve provenance records and compare evaluations with matching protocols."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .datasets import SHA256, relative_path, sha256_file
from .model_catalog import catalog_errors


TRACEABILITY_LEVELS = {"verified", "partial", "known-leakage", "historical"}
# 评测器标识 → 仓库内实现脚本。None 表示外部库或历史评测器，不做文件检查。
# 新评测器必须在这里登记实现路径，否则 validate 会给出 unknown evaluator warning。
EVALUATOR_IMPLEMENTATIONS = {
    "bc-reciprocal-trace-v1": "jumper-vision/tools/bc/pair_audit.py",
    "bc.infer": "jumper-vision/tools/bc/infer.py",
    "bc.pair_audit:bc": "jumper-vision/tools/bc/pair_audit.py",
    "bc.pair_audit:seg": "jumper-vision/tools/bc/pair_audit.py",
    "bc.pose_eval": "jumper-vision/tools/bc/pose_eval.py",
    "seg-mask-pose-pairing-v1": "jumper-vision/tools/eval_seg_pairs.py",
    "mbest-skeleton-terminal-pairing-v1": "jumper-vision/tools/eval_mbest_pairs.py",
    "seg-mask-pose-pairing-v2": "jumper-vision/tools/eval_seg_pairs.py",
    "resistor-pose-pairs-v1": "jumper-vision/tools/eval_resistor_pose.py",
    "llm-pairing-v1": "jumper-vision/tools/eval_llm_pairs.py",
    "photo-gui-pairs-v1": "jumper-vision/tools/photo_gui.py",
    "circuit2net:photo-group-connectivity": "circuit-netlist/circuit2net/convert.py",
    "ultralytics.val": None,
    "ultralytics-mask-val": None,
    "legacy-eval-seg-pairs": None,
}
RUN_FIELDS = ("run_id", "estimator", "dataset_id", "training_config", "artifacts",
              "traceability", "missing")
EVAL_FIELDS = ("eval_id", "run_id", "protocol", "metrics", "artifacts")
PROTOCOL_FIELDS = ("evaluator", "metric_version", "split", "split_sha256",
                   "inputs_verified", "board_source", "settings", "auxiliary_models")


def _read_json(path: Path) -> dict:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict) or result.get("schema_version") != 1:
        raise ValueError(f"{path}: expected registry schema version 1")
    return result


def _records(directory: Path, id_field: str) -> dict:
    records = {}
    for path in sorted(directory.glob("*.json")):
        record = _read_json(path)
        identifier = record.get(id_field)
        if identifier != path.stem:
            raise ValueError(f"{path}: expected {id_field} to match file name")
        records[identifier] = record
    return records


def load_registry(root: Path) -> dict:
    directory = root / "registry"
    aliases = _read_json(directory / "baselines.json")["aliases"]
    runs = _records(directory / "runs", "run_id")
    evaluations = _records(directory / "evals", "eval_id")
    datasets = _read_json(directory / "datasets" / "index.json")["datasets"]
    for alias, run_id in aliases.items():
        if run_id not in runs:
            raise ValueError(f"baseline {alias}: unknown training run {run_id}")
    for run_id, run in runs.items():
        if run["dataset_id"] not in datasets:
            raise ValueError(f"run {run_id}: unknown dataset {run['dataset_id']}")
    for eval_id, record in evaluations.items():
        if record["run_id"] not in runs:
            raise ValueError(f"evaluation {eval_id}: unknown training run {record['run_id']}")
    return {"aliases": aliases, "runs": runs, "evaluations": evaluations, "datasets": datasets}


def _check_artifacts(root: Path, artifacts: list[dict]) -> list[dict]:
    checks = {}
    for item in artifacts:
        if item.get("path"):
            name = item["path"]
            path = root / relative_path(name)
            expected = item.get("sha256")
            if path.is_file():
                measured = sha256_file(path) if expected else None
                status = "unverified" if expected is None else "verified" if measured == expected else "mismatch"
            else:
                measured, status = None, "missing"
            checks[name] = {"path": name, "status": status, "expected_sha256": expected,
                            "actual_sha256": measured}
        elif item.get("uri"):
            name = item["uri"]
            available = item.get("available")
            checks[name] = {
                "uri": name,
                "status": "unavailable" if available is False else "remote-unverified",
                "available": available,
                "expected_sha256": item.get("sha256"),
            }
    return list(checks.values())


def _canonical_splits(root: Path) -> dict[str, str]:
    path = root / "registry/datasets/clean-groups-v1.json"
    if not path.is_file():
        return {}
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return {
        split: item["sha256"]
        for split, item in manifest.get("splits", {}).items()
        if SHA256.fullmatch(str(item.get("sha256")))
    }


def _missing_fields(record: dict, fields: tuple[str, ...]) -> list[str]:
    return [field for field in fields
            if field not in record or record[field] in (None, "", {}, [])]


def _validate_run(run: dict, registry: dict) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    run_id = run["run_id"]
    for field in _missing_fields(run, RUN_FIELDS):
        errors.append(f"run {run_id}: missing required field {field!r}")
    if run.get("traceability") not in TRACEABILITY_LEVELS:
        errors.append(f"run {run_id}: unknown traceability {run.get('traceability')!r}")
    missing = run.get("missing") or []
    if run.get("git_sha") is None and not any(
        "git" in str(item).lower() and "sha" in str(item).lower() for item in missing
    ):
        errors.append(f"run {run_id}: git_sha is null but not listed in missing")
    if run.get("correction_dataset_id") and run["correction_dataset_id"] not in registry["datasets"]:
        errors.append(f"run {run_id}: unknown correction dataset {run['correction_dataset_id']}")
    if run.get("parent_run_id") and run["parent_run_id"] not in registry["runs"]:
        errors.append(f"run {run_id}: unknown parent run {run['parent_run_id']}")
    cloud_released = run.get("cloud_state") == "released"
    for artifact in run.get("artifacts", []):
        if not artifact.get("role"):
            errors.append(f"run {run_id}: artifact without role")
        if not artifact.get("path") and not artifact.get("uri"):
            errors.append(f"run {run_id}: artifact {artifact.get('role')!r} has neither path nor uri")
        if artifact.get("uri") and "available" not in artifact and not cloud_released:
            warnings.append(
                f"run {run_id}: remote artifact {artifact['uri']} has no availability state"
            )
    return errors, warnings


def _validate_eval(record: dict, registry: dict, canonical: dict[str, str],
                   root: Path) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    eval_id = record["eval_id"]
    for field in _missing_fields(record, EVAL_FIELDS):
        errors.append(f"evaluation {eval_id}: missing required field {field!r}")
    protocol = record.get("protocol")
    if not isinstance(protocol, dict):
        errors.append(f"evaluation {eval_id}: protocol must be an object")
        return errors, warnings
    for field in PROTOCOL_FIELDS:
        if field not in protocol:
            errors.append(f"evaluation {eval_id}: protocol missing {field!r}")
    split = protocol.get("split")
    if split not in ("train", "val", "test"):
        errors.append(f"evaluation {eval_id}: invalid split {split!r}")
    if not isinstance(protocol.get("evaluator"), str) or not protocol["evaluator"]:
        errors.append(f"evaluation {eval_id}: evaluator must be a non-empty string")
    elif protocol["evaluator"] not in EVALUATOR_IMPLEMENTATIONS:
        warnings.append(
            f"evaluation {eval_id}: unknown evaluator {protocol['evaluator']!r} "
            "(not in EVALUATOR_IMPLEMENTATIONS)"
        )
    else:
        implementation = EVALUATOR_IMPLEMENTATIONS[protocol["evaluator"]]
        if implementation is not None and not (root / implementation).is_file():
            errors.append(
                f"evaluation {eval_id}: evaluator implementation missing: {implementation}"
            )
    if not isinstance(protocol.get("metric_version"), str) or not protocol["metric_version"]:
        errors.append(f"evaluation {eval_id}: metric_version must be a non-empty string")
    settings = protocol.get("settings")
    if not isinstance(settings, dict):
        errors.append(f"evaluation {eval_id}: settings must be an object")
    elif any(value is None for value in settings.values()):
        warnings.append(f"evaluation {eval_id}: settings contains null values")
    metrics = record.get("metrics")
    if not isinstance(metrics, dict) or not any(_numeric(value) for value in metrics.values()):
        errors.append(f"evaluation {eval_id}: metrics must contain at least one numeric value")
    verified = protocol.get("inputs_verified")
    if not isinstance(verified, bool):
        errors.append(f"evaluation {eval_id}: inputs_verified must be a boolean")
    dataset_id = record.get("dataset_id")
    dataset = registry["datasets"].get(dataset_id, {})
    if dataset_id is not None and dataset_id not in registry["datasets"]:
        errors.append(f"evaluation {eval_id}: unknown evaluation dataset {dataset_id}")
    dataset_splits = dataset.get("canonical_split_sha256")
    if dataset_splits is not None:
        canonical = dataset_splits
        if not isinstance(canonical, dict) or not SHA256.fullmatch(str(canonical.get(split))):
            errors.append(f"evaluation {eval_id}: dataset {dataset_id} has no canonical {split} digest")
            canonical = {}
    split_sha = protocol.get("split_sha256")
    if split_sha is None:
        message = f"evaluation {eval_id}: split_sha256 is null"
        (errors if verified is True else warnings).append(message)
    elif not SHA256.fullmatch(str(split_sha)):
        errors.append(f"evaluation {eval_id}: invalid split_sha256")
    elif split in canonical and split_sha != canonical[split]:
        message = (
            f"evaluation {eval_id}: split_sha256 is not the canonical {split} digest "
            f"({split_sha})"
        )
        (errors if verified is True else warnings).append(message)
    auxiliaries = protocol.get("auxiliary_models")
    if not isinstance(auxiliaries, dict):
        errors.append(f"evaluation {eval_id}: auxiliary_models must be an object")
    elif verified is True and any(not SHA256.fullmatch(str(value)) for value in auxiliaries.values()):
        errors.append(f"evaluation {eval_id}: verified evaluation needs auxiliary model SHA-256")
    if verified is False:
        warnings.append(f"evaluation {eval_id}: exact sample bytes were not verified")
    if verified is True:
        role = ("implementation_artifact" if protocol.get("evaluator") == "mbest-skeleton-terminal-pairing-v1"
                else "checkpoint")
        artifact = record.get(role)
        if not isinstance(artifact, dict) or not SHA256.fullmatch(str(artifact.get("sha256"))):
            errors.append(f"evaluation {eval_id}: verified evaluation has no {role} SHA-256")
    run = registry["runs"].get(record.get("run_id"), {})
    if run.get("leakage") or record.get("leakage"):
        warnings.append(f"evaluation {eval_id}: known training/evaluation leakage")
    sample_count = record.get("sample_count")
    images = metrics.get("images") if isinstance(metrics, dict) else None
    if type(sample_count) is int and type(images) is int and sample_count != images:
        warnings.append(
            f"evaluation {eval_id}: sample_count {sample_count} != metrics.images {images}"
        )
    return errors, warnings


def _reconcile_runs_dirs(root: Path, registry: dict) -> tuple[list[str], dict]:
    """对账本地 runs/ 目录与登记产物引用；只在 runs/ 存在时执行。

    含 checkpoint 权重却未被任何登记产物引用的目录给一条汇总 warning；
    全部未引用目录列表放进 summary 供排查，不逐目录刷 warning。
    """
    runs_dir = root / "runs"
    if not runs_dir.is_dir():
        return [], {}
    referenced: set[str] = set()

    def note(path) -> None:
        if not isinstance(path, str) or not path:
            return
        try:
            parts = relative_path(path).parts
        except ValueError:
            return
        if len(parts) > 1 and parts[0] == "runs":
            referenced.add(parts[1])

    records = [*registry["runs"].values(), *registry["evaluations"].values(),
               *registry["datasets"].values()]
    for record in records:
        for artifact in record.get("artifacts", []):
            note(artifact.get("path"))
        checkpoint = record.get("checkpoint")
        if isinstance(checkpoint, dict):
            note(checkpoint.get("path"))
        protocol = record.get("protocol")
        if isinstance(protocol, dict):
            split_artifact = protocol.get("split_artifact")
            if isinstance(split_artifact, dict):
                note(split_artifact.get("path"))
    directories = sorted(item.name for item in runs_dir.iterdir() if item.is_dir())
    unregistered = [name for name in directories if name not in referenced]
    with_checkpoint = [
        name for name in unregistered
        if any((runs_dir / name).rglob("*.pt"))
    ]
    warnings = []
    if with_checkpoint:
        warnings.append(
            f"runs/: {len(with_checkpoint)} directories hold checkpoint weights but no "
            f"registry artifact references them: {', '.join(with_checkpoint)}"
        )
    return warnings, {
        "total": len(directories),
        "unregistered": unregistered,
        "unregistered_with_checkpoint": with_checkpoint,
    }


def validate(root: Path) -> dict:
    """Check registered records for required fields and canonical split identities."""
    registry = load_registry(root)
    canonical = _canonical_splits(root)
    errors = catalog_errors(root / "registry", registry["runs"], registry["datasets"])
    warnings = []
    for run_id, run in registry["runs"].items():
        run_errors, run_warnings = _validate_run(run, registry)
        errors.extend(run_errors)
        warnings.extend(run_warnings)
    for record in registry["evaluations"].values():
        eval_errors, eval_warnings = _validate_eval(record, registry, canonical, root)
        errors.extend(eval_errors)
        warnings.extend(eval_warnings)
    runs_warnings, runs_summary = _reconcile_runs_dirs(root, registry)
    warnings.extend(runs_warnings)
    summary = {
        "runs": len(registry["runs"]),
        "evaluations": len(registry["evaluations"]),
        "datasets": len(registry["datasets"]),
        "aliases": len(registry["aliases"]),
        "canonical_splits": canonical,
    }
    if runs_summary:
        summary["runs_dirs"] = runs_summary
    return {
        "root": str(root),
        "errors": errors,
        "warnings": warnings,
        "summary": summary,
    }


def show(root: Path, ref: str, verify: bool = False) -> dict:
    registry = load_registry(root)
    entry = registry["evaluations"].get(ref)
    run_id = entry["run_id"] if entry else registry["aliases"].get(ref, ref)
    run = registry["runs"].get(run_id)
    if run is None:
        raise ValueError(f"unknown run, evaluation or baseline alias: {ref}")
    evaluations = [r for r in registry["evaluations"].values() if r["run_id"] == run_id]
    if entry is not None:
        evaluations = [entry]
    dataset = registry["datasets"][run["dataset_id"]]
    result = {"reference": ref, "run": run, "dataset": dataset, "evaluations": evaluations}
    if verify:
        artifacts = [*run.get("artifacts", []), *dataset.get("artifacts", [])]
        for evaluation in evaluations:
            artifacts.extend(evaluation.get("artifacts", []))
        if run.get("cloud_state") == "released":
            artifacts = [
                {**item, "available": False}
                if item.get("uri") and "available" not in item else item
                for item in artifacts
            ]
        result["artifact_checks"] = _check_artifacts(root, artifacts)
    return result


def _evaluation(root: Path, registry: dict, ref: str, metric: str) -> dict:
    if ref in registry["evaluations"]:
        return registry["evaluations"][ref]
    run_id = registry["aliases"].get(ref, ref)
    if run_id in registry["runs"]:
        candidates = [
            item for item in registry["evaluations"].values()
            if item["run_id"] == run_id and metric in item["metrics"]
        ]
        if len(candidates) != 1:
            choices = ", ".join(item["eval_id"] for item in candidates) or "none"
            raise ValueError(f"{ref}: {metric!r} needs an explicit evaluation ID (matches: {choices})")
        return candidates[0]
    path = Path(ref)
    if not path.is_absolute():
        path = root / path
    if path.is_file() and path.suffix == ".json":
        direct = _read_json(path)
        direct.setdefault("eval_id", ref)
        return direct
    raise ValueError(f"unknown evaluation, run, baseline alias or JSON report: {ref}")


def _protocol(record: dict) -> dict:
    if isinstance(record.get("protocol"), dict):
        return record["protocol"]
    auxiliaries = record.get("auxiliary_models")
    if isinstance(auxiliaries, dict):
        auxiliaries = {
            key: (value.get("sha256") if isinstance(value, dict) else value)
            for key, value in auxiliaries.items()
        }
    return {
        "metric_version": record.get("metric_version"),
        "split": record.get("split"),
        "split_sha256": record.get("split_sha256"),
        "board_source": record.get("board_source"),
        "evaluator": record.get("estimator"),
        "settings": record.get("config"),
        "auxiliary_models": auxiliaries,
        "inputs_verified": record.get("inputs_verified"),
    }


def _complete(value) -> bool:
    if isinstance(value, dict):
        return all(_complete(item) for item in value.values())
    if isinstance(value, list):
        return all(_complete(item) for item in value)
    return value is not None and value != ""


def _numeric(value) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def compare(root: Path, left: str, right: str, metric: str) -> dict:
    """Compare only reports with verified inputs and identical evaluation settings."""
    registry = load_registry(root)
    first = _evaluation(root, registry, left, metric)
    second = _evaluation(root, registry, right, metric)
    first_protocol, second_protocol = _protocol(first), _protocol(second)
    leaked_checkpoints = {
        item["sha256"] for run in registry["runs"].values() if run.get("leakage")
        for item in run["artifacts"] if item.get("role") == "checkpoint" and item.get("sha256")
    }
    reasons = []
    for record, protocol in ((first, first_protocol), (second, second_protocol)):
        eval_id = record["eval_id"]
        run = registry["runs"].get(record.get("run_id"), {})
        checkpoint_record = record.get("checkpoint")
        checkpoint = checkpoint_record.get("sha256") if isinstance(checkpoint_record, dict) else None
        if record.get("leakage") or run.get("leakage") or checkpoint in leaked_checkpoints:
            reasons.append(f"{eval_id}: known training/evaluation leakage")
        if protocol.get("inputs_verified") is not True:
            reasons.append(f"{eval_id}: exact evaluation sample bytes were not verified")
        if not SHA256.fullmatch(str(protocol.get("split_sha256"))):
            reasons.append(f"{eval_id}: missing verified split SHA-256")
        auxiliaries = protocol.get("auxiliary_models")
        if isinstance(auxiliaries, dict) and any(
            not SHA256.fullmatch(str(value)) for value in auxiliaries.values()
        ):
            reasons.append(f"{eval_id}: missing auxiliary model SHA-256")
        if not _numeric(record.get("metrics", {}).get(metric)):
            reasons.append(f"{eval_id}: missing numeric metric {metric!r}")

    for field in ("metric_version", "split", "split_sha256", "board_source", "evaluator", "settings", "auxiliary_models"):
        one, two = first_protocol.get(field), second_protocol.get(field)
        if not _complete(one) or not _complete(two):
            reasons.append(f"incomplete evaluation protocol: {field}")
        elif one != two:
            reasons.append(f"different evaluation protocol: {field}")

    one = first.get("metrics", {}).get(metric)
    two = second.get("metrics", {}).get(metric)
    return {
        "metric": metric,
        "left": {"eval_id": first["eval_id"], "value": one},
        "right": {"eval_id": second["eval_id"], "value": two},
        "comparable": not reasons,
        "reasons": reasons,
        "delta_right_minus_left": None if reasons else two - one,
    }
