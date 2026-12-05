"""Validate team handoffs and restore their registered files."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from .datasets import SHA256, load_split, relative_path, sha256_file


RECORD_GROUPS = {"dataset": "datasets", "run": "runs", "eval": "evaluations"}
BUCKET_GROUPS = {"dataset": "datasets", "run": "runs", "eval": "evals"}
PURPOSES = ("reevaluate", "resume-training", "review-results")
PURPOSE_GROUP = {"reevaluate": "eval", "resume-training": "run", "review-results": "eval"}
SHARED_STATES = ("shared", "verified-by-teammate")
REQUIRED_HANDOFF = {"run": "resume-training", "eval": "reevaluate"}
EXEMPTION = "diagnostic"
DATASET_MANIFEST = "dataset-file-manifest"
PRIMARY_REPORTS = {"per-image-evaluation", "evaluation-result-and-per-image", "per-image-report"}
BUCKET = re.compile(r"hf://buckets/[^/\s?#]+/[^/\s?#]+/([^\s?#]+)")
BUCKET_ROOT = re.compile(r"hf://buckets/[\w.-]+/[\w.-]+")
SHA_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")
PINNED_REPO = re.compile(
    r"hf://(?:(datasets)/)?([^/@\s?#]+/[^/@\s?#]+)@([0-9a-f]{40})/([^\s?#]+)"
)


def _download_command(uri: object) -> list[str] | None:
    if not isinstance(uri, str):
        return None
    bucket = BUCKET.fullmatch(uri)
    repo = PINNED_REPO.fullmatch(uri)
    try:
        if bucket:
            relative_path(bucket[1])
            return ["hf", "buckets", "cp", uri]
        if repo:
            dataset, repo_id, revision, file = repo.groups()
            relative_path(file)
            return ["hf", "download", "--repo-type", "dataset" if dataset else "model",
                    "--revision", revision, repo_id, file]
    except ValueError:
        pass
    return None


def _registered_artifact(registry: dict, reference: object) -> dict:
    if not isinstance(reference, dict):
        raise ValueError("artifact reference must be an object")
    kind, record_id, role, sha = (reference.get(key) for key in ("kind", "record_id", "role", "sha256"))
    if not all(isinstance(value, str) and value for value in (kind, record_id, role, sha)):
        raise ValueError("artifact reference needs kind, record_id, role and sha256")
    if kind not in RECORD_GROUPS or not SHA256.fullmatch(sha):
        raise ValueError("artifact reference has invalid kind or SHA-256")
    record = registry[RECORD_GROUPS[kind]].get(record_id, {})
    artifacts = record.get("artifacts")
    matches = [item for item in (artifacts if isinstance(artifacts, list) else [])
               if isinstance(item, dict) and (item.get("role"), item.get("sha256")) == (role, sha)]
    if len(matches) != 1:
        raise ValueError(f"{kind} {record_id} artifact {role!r} with SHA-256 {sha} must match exactly one entry")
    return matches[0]


def _verification_error(root: Path, verification: object, scope_sha256: str) -> str | None:
    if not isinstance(verification, dict):
        return "verified-by-teammate requires verification"
    login = verification.get("github_login")
    if not isinstance(login, str) or not re.fullmatch(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})", login):
        return "verification needs a valid github_login"
    try:
        date = datetime.fromisoformat(str(verification.get("verified_at")).replace("Z", "+00:00"))
        if date.utcoffset() != timedelta(0):
            return "verification.verified_at must be a UTC timestamp"
    except ValueError:
        return "verification.verified_at must be a UTC timestamp"
    try:
        evidence = root / relative_path(verification.get("evidence_path"))
    except ValueError:
        return "verification needs a repository-relative evidence_path"
    if not evidence.is_file() or not evidence.resolve().is_relative_to(root.resolve()):
        return "verification.evidence_path must name an evidence file in the repository"
    if verification.get("scope_sha256") != scope_sha256:
        return "verification.scope_sha256 does not match the current handoff; repeat acceptance"
    return None


def _frozen_dataset_source(dataset: dict) -> dict:
    return next((item for item in dataset.get("artifacts", [])
                 if item.get("role") in {"render-sample-manifest", "split-file-index"}), {})


def _scope_digest(registry: dict, kind: str, record_id: str, purpose: str, record: dict,
                  acceptance: object, resolved: list) -> str:
    scope = {
        "kind": kind, "record_id": record_id, "purpose": purpose, "acceptance": acceptance,
        "record": {field: record.get(field) for field in (
            "run_id", "dataset_id", "git_sha", "checkpoint", "implementation_artifact",
            "protocol", "metrics", "sample_count", "by_source", "variants", "test_selection",
            "training_config",
        )},
        "dataset_sources": {
            ref["record_id"]: _frozen_dataset_source(registry["datasets"][ref["record_id"]]).get("sha256")
            for ref, _ in resolved if ref["kind"] == "dataset" and ref["role"] == DATASET_MANIFEST
        },
        "files": sorted(
            [(ref["kind"], ref["record_id"], ref["role"], ref["sha256"], item["path"],
              item.get("uri") or "", item.get("split") or "") for ref, item in resolved]
        ),
    }
    return hashlib.sha256(json.dumps(scope, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _coverage_errors(registry: dict, kind: str, record_id: str, purpose: str, resolved: list) -> list[str]:
    record = registry[RECORD_GROUPS[kind]][record_id]
    own_roles = {ref["role"] for ref, _ in resolved if (ref["kind"], ref["record_id"]) == (kind, record_id)}
    if purpose == "review-results":
        return ([] if PRIMARY_REPORTS & own_roles else
                ["review-results requires the primary per-image report from this evaluation"])

    run = registry["runs"].get(record.get("run_id"), {}) if kind == "eval" else record
    dataset_id = record.get("dataset_id") or run.get("dataset_id")
    protocol = record.get("protocol")
    if kind == "eval" and not isinstance(protocol, dict):
        return ["reevaluate requires the registered evaluation protocol"]
    dataset = registry["datasets"].get(dataset_id, {})
    if kind == "eval":
        splits = (protocol.get("split"),)
    else:
        splits = ("train", "val") if dataset.get("counts", {}).get("val") else ("train",)
    errors = []
    if not SHA256.fullmatch(str(_frozen_dataset_source(dataset).get("sha256"))):
        errors.append(f"{purpose} requires a registered frozen dataset source for {dataset_id!r}")
    available_splits = {item["split"] for ref, item in resolved if ref["kind"] == "dataset"
                        and ref["record_id"] == dataset_id and ref["role"] == DATASET_MANIFEST}
    errors.extend(f"{purpose} requires the {split} dataset-file-manifest for {dataset_id!r}"
                  for split in splits if split not in available_splits)
    if "launch-record" not in own_roles:
        errors.append(f"{purpose} requires this record's launch-record")
    if purpose == "resume-training":
        if not {"last-checkpoint", "resume-checkpoint"} & own_roles:
            errors.append("resume-training requires this run's last-checkpoint or resume-checkpoint")
        if not record.get("training_config"):
            errors.append("resume-training requires the registered training_config")
        registered_roles = {item.get("role") for item in record.get("artifacts", [])}
        index_role = "portable-index" if "portable-index" in registered_roles else "index"
        if index_role in registered_roles and index_role not in own_roles:
            errors.append(f"resume-training requires this run's registered {index_role}")
        if record.get("git_sha") is None and (
            "base-git-head" not in own_roles or not {"source-diff", "source-snapshot"} & own_roles
        ):
            errors.append("resume-training without a clean Git SHA requires base-git-head and source-diff or source-snapshot")
    else:
        weights = record.get("checkpoint") or record.get("implementation_artifact") or {}
        auxiliary = protocol.get("auxiliary_models")
        if not isinstance(weights, dict) or not isinstance(auxiliary, dict):
            return [*errors, "reevaluate requires a checkpoint or implementation and auxiliary model map"]
        expected = {"main checkpoint or implementation": weights.get("sha256"), **auxiliary}
        hashes = {ref["sha256"] for ref, _ in resolved}
        errors.extend(f"reevaluate requires the registered hash for {role}"
                      for role, sha in expected.items() if not isinstance(sha, str) or sha not in hashes)
    return errors


def inspect_handoff(root: Path, registry: dict, kind: str, record_id: str, purpose: str,
                    handoff: object) -> tuple[list, list, str | None]:
    """Return schema errors and the resolved, ordered artifact references."""
    if PURPOSE_GROUP.get(purpose) != kind or not isinstance(handoff, dict):
        return ["invalid handoff purpose for this record or invalid declaration"], [], None
    errors, resolved = [], []
    state = handoff.get("status")
    if state not in ("local", *SHARED_STATES):
        errors.append("status must be local, shared or verified-by-teammate")
    missing = handoff.get("missing", [])
    if not isinstance(missing, list) or any(not isinstance(item, str) or not item.strip() for item in missing):
        errors.append("missing must be an array of non-empty explanations")
    elif missing and state in SHARED_STATES:
        errors.append("handoff with missing items must stay local")
    if state != "verified-by-teammate" and "verification" in handoff:
        errors.append("verification requires verified-by-teammate status")
    exemption = handoff.get("exemption")
    if exemption is not None:
        if exemption != EXEMPTION:
            errors.append(f"exemption must be {EXEMPTION!r}")
        if state != "local":
            errors.append("exemption requires local status")
        if not handoff.get("missing"):
            errors.append("exemption requires missing reasons")

    references = handoff.get("required_artifacts")
    if not isinstance(references, list) or (not references and (state in SHARED_STATES or not missing)):
        return [*errors, "required_artifacts must list files, or use missing for a local handoff"], [], None
    paths = set()
    for reference in references:
        try:
            artifact = _registered_artifact(registry, reference)
            path = str(relative_path(artifact.get("path")))
        except ValueError as exc:
            errors.append(str(exc))
            continue
        if path in paths:
            errors.append(f"{path}: duplicate or conflicting handoff destination")
            continue
        paths.add(path)
        if state in SHARED_STATES and (
            artifact.get("available") is not True or _download_command(artifact.get("uri")) is None
        ):
            errors.append(f"{path}: shared handoff requires an available Bucket URI or pinned HF file")
        if reference["role"] == DATASET_MANIFEST and (
            reference["kind"] != "dataset" or artifact.get("split") not in ("train", "val", "test")
            or ((state in SHARED_STATES or artifact.get("uri") is not None)
                and (not isinstance(artifact.get("uri"), str) or not BUCKET.fullmatch(artifact["uri"])))
        ):
            errors.append(f"{path}: dataset-file-manifest requires a dataset split and a Bucket URI for sharing")
        resolved.append((reference, artifact))
    acceptance = handoff.get("acceptance")
    if state in SHARED_STATES:
        if not isinstance(acceptance, str) or not acceptance.strip():
            errors.append("shared handoff requires an acceptance check")
        if not errors:
            errors.extend(_coverage_errors(registry, kind, record_id, purpose, resolved))
    scope_sha256 = _scope_digest(registry, kind, record_id, purpose, registry[RECORD_GROUPS[kind]][record_id],
                                 acceptance, resolved)
    if state == "verified-by-teammate":
        problem = _verification_error(root, handoff.get("verification"), scope_sha256)
        if problem:
            errors.append(problem)
    return errors, resolved, scope_sha256


def validation_errors(root: Path, registry: dict) -> list[str]:
    errors = []
    for kind, group in RECORD_GROUPS.items():
        for record_id, record in registry[group].items():
            if "handoffs" not in record:
                continue
            label = f"{kind} {record_id} handoffs"
            handoffs = record["handoffs"]
            if not isinstance(handoffs, dict) or not handoffs:
                errors.append(f"{label}: must be a non-empty object")
                continue
            for purpose, handoff in handoffs.items():
                problems, _, _ = inspect_handoff(root, registry, kind, record_id, purpose, handoff)
                errors.extend(f"{label}.{purpose}: {problem}" for problem in problems)
    return errors


def new_record_errors(registry: dict, kind: str, record_id: str) -> list[str]:
    """Gate for records new relative to the validation base.

    A new formal run/eval must declare its continuation handoff and share the
    required artifacts before push; a one-off diagnostic record may stay local
    with an explicit exemption and missing reasons.
    """
    record = registry[RECORD_GROUPS[kind]][record_id]
    purpose = REQUIRED_HANDOFF[kind]
    label = f"{kind} {record_id}"
    handoffs = record.get("handoffs")
    handoff = handoffs.get(purpose) if isinstance(handoffs, dict) else None
    if not isinstance(handoff, dict):
        return [f"{label}: new record requires a handoffs.{purpose} declaration"]
    if handoff.get("status") in SHARED_STATES:
        return []
    if handoff.get("exemption") == EXEMPTION and handoff.get("missing"):
        return []
    return [f"{label}: handoffs.{purpose} must be shared before push, "
            f"or declare exemption {EXEMPTION!r} with missing reasons"]


def _local_status(root: Path, destination: Path, sha: str) -> str:
    resolved = destination.resolve()
    if not resolved.is_relative_to(root) or ".git" in resolved.relative_to(root).parts:
        return "outside-root"
    if destination.is_file():
        return "verified" if sha256_file(destination) == sha else "conflict"
    return "conflict" if destination.exists() or destination.is_symlink() else "missing"


class _HFClient:
    def __init__(self, executable: str) -> None:
        self.executable = executable
        self.checks: dict[tuple[str, ...], str | None] = {}

    def require(self, command: list[str]) -> None:
        feature = ("buckets", "cp") if command[1] == "buckets" else ("download",)
        if feature not in self.checks:
            try:
                subprocess.run([self.executable, *feature, "--help"], check=True,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
            except OSError as exc:
                self.checks[feature] = f"cannot run HF CLI {self.executable!r}: {exc.strerror}; use --hf"
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                self.checks[feature] = (
                    f"HF CLI {self.executable!r} cannot run `hf {' '.join(feature)}`; "
                    "use --hf with a compatible executable"
                )
            else:
                self.checks[feature] = None
        if problem := self.checks[feature]:
            raise ValueError(problem)

    def download(self, command: list[str], stage: Path) -> Path:
        self.require(command)
        command = [self.executable, *command[1:]]
        if command[1] == "buckets":
            downloaded = stage / "artifact"
            subprocess.run([*command, str(downloaded)], check=True, stdout=subprocess.DEVNULL)
            return downloaded
        subprocess.run([*command[:-2], "--local-dir", str(stage), "--", *command[-2:]],
                       check=True, stdout=subprocess.DEVNULL)
        return stage / relative_path(command[-1])


def _restore(root: Path, destination: Path, sha: str, command: list[str], client: _HFClient) -> None:
    status = _local_status(root, destination, sha)
    if status == "verified":
        return
    if status != "missing":
        raise ValueError(f"destination changed: {status}")
    client.require(command)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".mv-handoff-", dir=destination.parent) as directory:
        downloaded = client.download(command, Path(directory))
        if not downloaded.is_file() or sha256_file(downloaded) != sha:
            raise ValueError("downloaded bytes do not match the registered SHA-256")
        if not destination.resolve().is_relative_to(root):
            raise ValueError("destination moved outside the repository")
        try:
            os.link(downloaded, destination)
        except FileExistsError:
            if _local_status(root, destination, sha) != "verified":
                raise ValueError("destination changed during download")


def _dataset_members(root: Path, dataset: dict, split: str) -> dict[str, str]:
    frozen = _frozen_dataset_source(dataset)
    frozen_file = root / relative_path(frozen.get("path"))
    if _local_status(root, frozen_file, frozen.get("sha256")) != "verified":
        raise ValueError("the registered frozen dataset manifest must be available and verified locally")
    members = {}
    if frozen["role"] == "split-file-index":
        files = []
        for line in frozen_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if not isinstance(row, dict) or row.get("split") not in ("train", "val", "test"):
                raise ValueError("split-file-index needs a split on every file entry")
            if row["split"] == split:
                files.append((row.get("path"), row.get("sha256")))
    else:
        files = [(sample[role], sample[f"{role}_sha256"])
                 for sample in load_split(frozen_file, split) for role in ("image", "label")]
    for path, sha in files:
        relative_path(path)
        if not SHA256.fullmatch(str(sha)) or members.setdefault(path, sha) != sha:
            raise ValueError("invalid or conflicting hashes in the frozen split")
    return members


def _dataset_files(root: Path, dataset: dict, manifest: dict) -> list[dict]:
    checksum_file = root / relative_path(manifest["path"])
    members = _dataset_members(root, dataset, manifest["split"])
    supplied = {}
    for line in checksum_file.read_text(encoding="utf-8").splitlines():
        match = SHA_LINE.fullmatch(line)
        if not match:
            raise ValueError("expected a GNU SHA256SUMS line")
        sha, path = match.groups()
        relative_path(path)
        if path in supplied:
            raise ValueError(f"duplicate dataset file {path}")
        supplied[path] = sha
    if not members or supplied != members:
        raise ValueError("SHA256SUMS must match the frozen split's paths and hashes exactly")
    prefix = manifest["uri"].rsplit("/", 1)[0] if manifest.get("uri") else None
    return [{"path": path, "uri": f"{prefix}/{path}" if prefix else None, "sha256": sha,
             "available": manifest.get("available") is True}
            for path, sha in supplied.items()]


def _inspect_or_restore(root: Path, artifact: dict, pull: bool, errors: list, client: _HFClient) -> str:
    destination = root / artifact["path"]
    sha = artifact["sha256"]
    status = _local_status(root, destination, sha)
    command = _download_command(artifact.get("uri")) if artifact.get("available") is True else None
    if status == "missing" and command:
        if not pull:
            return "downloadable"
        try:
            _restore(root, destination, sha, command, client)
            return "verified"
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            errors.append(f"{artifact['path']}: {exc}")
            return "failed"
    if status != "verified":
        errors.append(f"{artifact['path']}: {status} and cannot be restored safely")
    return status


def restore_handoff(root: Path, registry: dict, kind: str, record_id: str, purpose: str,
                    pull: bool = False, hf: str = "hf") -> dict:
    record = registry[RECORD_GROUPS[kind]].get(record_id, {})
    handoffs = record.get("handoffs")
    if not isinstance(handoffs, dict) or purpose not in handoffs:
        raise ValueError(f"{kind} {record_id}: no {purpose!r} handoff declared")
    handoff = handoffs[purpose]
    errors, resolved, scope_sha256 = inspect_handoff(root, registry, kind, record_id, purpose, handoff)
    result = {"kind": kind, "record_id": record_id, "purpose": purpose,
              "mode": "pull" if pull else "inspect", "errors": errors, "artifacts": [],
              "scope_sha256": scope_sha256}
    if errors:
        return result
    result.update(status=handoff["status"], missing=handoff.get("missing", []))
    root = root.resolve()
    client = _HFClient(hf)
    for reference, artifact in resolved:
        status = _inspect_or_restore(root, artifact, pull, errors, client)
        item = {**reference, "path": artifact["path"], "uri": artifact.get("uri"), "status": status}
        result["artifacts"].append(item)
        if reference["role"] == DATASET_MANIFEST:
            if status == "downloadable":
                item["dataset_files"] = "pending manifest download"
            elif status == "verified":
                try:
                    files = _dataset_files(root, registry["datasets"][reference["record_id"]], artifact)
                except (OSError, ValueError, KeyError) as exc:
                    errors.append(f"{artifact['path']}: {exc}")
                    item["status"] = "failed"
                    continue
                item["dataset_files"] = [
                    {"path": file["path"], "sha256": file["sha256"],
                     "status": _inspect_or_restore(root, file, pull, errors, client)} for file in files
                ]
    if handoff.get("missing"):
        errors.extend(f"missing: {item}" for item in handoff["missing"])
    return result


def archive_plan(root: Path, registry: dict, kind: str, record_id: str, bucket: str,
                 paths: list[str], read_back: bool = False, hf: str = "hf") -> dict:
    if not BUCKET_ROOT.fullmatch(bucket) or not re.fullmatch(r"[\w.-]+", record_id) or record_id in (".", ".."):
        raise ValueError("archive requires a Bucket root URI and a portable record ID")
    record = registry[RECORD_GROUPS[kind]].get(record_id)
    if record is None:
        raise ValueError(f"unknown {kind} {record_id}")
    if len(set(paths)) != len(paths):
        raise ValueError("archive paths must be unique")
    registrations = record.get("artifacts")
    if not isinstance(registrations, list):
        raise ValueError(f"{kind} {record_id}: no artifact list")
    prefix = f"{bucket}/{BUCKET_GROUPS[kind]}/{record_id}"
    root = root.resolve()
    errors, files = [], []
    for path in paths:
        relative_path(path)
        matches = [item for item in registrations if isinstance(item, dict) and item.get("path") == path]
        if len(matches) != 1 or not SHA256.fullmatch(str(matches[0].get("sha256"))):
            errors.append(f"{path}: requires exactly one registered artifact with SHA-256")
            continue
        item = matches[0]
        uri = f"{prefix}/{path}"
        command = _download_command(uri)
        if command is None or (item.get("uri") and item["uri"] != uri):
            errors.append(f"{path}: invalid archive destination or conflicts with the registered URI")
            continue
        status = _local_status(root, root / path, item["sha256"])
        if status != "verified":
            errors.append(f"{path}: local source is {status}")
        files.append({"role": item["role"], "path": path, "uri": uri, "sha256": item["sha256"],
                      "local_status": status})
    if read_back and not errors:
        client = _HFClient(hf)
        for item in files:
            try:
                with TemporaryDirectory(prefix="mv-archive-readback-") as directory:
                    downloaded = client.download(_download_command(item["uri"]), Path(directory))
                    if not downloaded.is_file() or sha256_file(downloaded) != item["sha256"]:
                        raise ValueError("remote bytes do not match the registered SHA-256")
                item["available"] = True
            except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                errors.append(f"{item['path']}: {exc}")
    return {"kind": kind, "record_id": record_id, "prefix": prefix, "files": files,
            "mode": "read-back" if read_back else "preview", "errors": errors}
