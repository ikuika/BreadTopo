"""Read model task assignments without loading checkpoints or ML dependencies."""

import json
import re
from dataclasses import dataclass
from pathlib import Path


SUPPORTED_MODEL_APIS = {
    "jumper-instance-segmentation": 1,
    "jumper-endpoint-pose": 1,
    "resistor-body-segmentation": 1,
    "resistor-hole-pose": 1,
    "jumper-trace-policy": 1,
    "jumper-semantic-foreground": 1,
}
# Keep these identifiers aligned with the inference modules named in the catalog.
# Adding a task requires an explicit family, loader, and adapter declaration here.
TASK_IMPLEMENTATIONS = {
    "jumper-instance-segmentation": {
        "model_family": "ultralytics-yolo-segmentation",
        "loader_id": "ultralytics.YOLO",
        "adapter_id": "mvmodels.jumper_segmentation.predict_masks",
    },
    "jumper-endpoint-pose": {
        "model_family": "ultralytics-yolo-pose",
        "loader_id": "ultralytics.YOLO",
        "adapter_id": "ultralytics.YOLO.predict",
    },
    "resistor-body-segmentation": {
        "model_family": "ultralytics-yolo-segmentation",
        "loader_id": "ultralytics.YOLO",
        "adapter_id": "ultralytics.YOLO.predict",
    },
    "resistor-hole-pose": {
        "model_family": "ultralytics-yolo-pose",
        "loader_id": "ultralytics.YOLO",
        "adapter_id": "mvmodels.resistor_pose.predicted_instances",
    },
    "jumper-trace-policy": {
        "model_family": "bc-trace-policy",
        "loader_id": "bc.model.load_policy",
        "adapter_id": "bc.tracking.run_image",
    },
    "jumper-semantic-foreground": {
        "model_family": "pytorch-binary-segmentation",
        "loader_id": "bc.foreground.ForegroundPredictor",
        "adapter_id": "bc.foreground.ForegroundPredictor.__call__",
    },
}
TASK_MODEL_DEPENDENCIES = {
    "jumper-instance-segmentation": {"required_tasks": [], "optional_tasks": []},
    "jumper-endpoint-pose": {"required_tasks": [], "optional_tasks": []},
    "resistor-body-segmentation": {"required_tasks": [], "optional_tasks": []},
    "resistor-hole-pose": {"required_tasks": [], "optional_tasks": []},
    "jumper-trace-policy": {
        "required_tasks": ["jumper-endpoint-pose"],
        "optional_tasks": ["jumper-instance-segmentation", "jumper-semantic-foreground"],
    },
    "jumper-semantic-foreground": {"required_tasks": [], "optional_tasks": []},
}
BC_TASK = "jumper-trace-policy"
# BC 运行时在 bc.checkpoint 内联同一张表（训练闭包不能依赖 mvctl），由
# jumper-vision/tests/test_bc_checkpoint.py 交叉核对，改这里要同步改那边。
# 掩膜契约校验函数 validate_bc_mask_input 也下沉到 bc.checkpoint，供照片 BC 路线
# 复用，推理运行时不再导入 mvctl.model_catalog。
BC_MASK_CHANNELS = {"none": 5, "instance": 6, "instance-union": 6, "semantic-foreground": 6}
BC_MASK_AUXILIARY = {
    "instance": "jumper-instance-segmentation",
    "instance-union": "jumper-instance-segmentation",
    "semantic-foreground": "jumper-semantic-foreground",
}
MODEL_CHECKPOINT_ROLES = {
    "checkpoint", "last-checkpoint", "best-single-step-checkpoint",
    "alternate-checkpoint", "checkpoint-duplicate",
}
HF_ORGANIZATION = "BreadTopo"
SOURCE_RELEASE_STATUSES = ("pending", "candidate", "published")
SOURCE_PROFILE_KINDS = ("inference", "training")
SOURCE_ROLE_BY_TASK = {
    "jumper-instance-segmentation": "seg",
    "jumper-endpoint-pose": "pose",
    "jumper-trace-policy": "policy",
}
SOURCE_VERSION_PATTERN = re.compile(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


@dataclass
class ModelCatalog:
    tasks: dict[str, list[str]]
    bc_masks: dict[str, str]
    contracts: dict[str, dict]


def load_catalog(registry_dir: Path) -> ModelCatalog:
    path = registry_dir / "model-catalog.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict) or document.get("schema_version") not in (1, 2, 3):
        raise ValueError(f"{path}: expected model catalog schema version 1, 2, or 3")
    schema_version = document["schema_version"]
    tasks = document.get("tasks")
    if not isinstance(tasks, dict):
        raise ValueError(f"{path}: expected a tasks object")
    if schema_version == 3 and set(tasks) != set(TASK_IMPLEMENTATIONS):
        missing = sorted(set(TASK_IMPLEMENTATIONS) - set(tasks))
        extra = sorted(set(tasks) - set(TASK_IMPLEMENTATIONS))
        raise ValueError(f"{path}: schema 3 task registry mismatch; missing={missing}, extra={extra}")
    runtime_profiles = document.get("runtime_profiles", {})
    if schema_version == 3:
        if not isinstance(runtime_profiles, dict) or not runtime_profiles:
            raise ValueError(f"{path}: schema 3 requires a runtime_profiles object")
        for profile_id, profile in runtime_profiles.items():
            if (not isinstance(profile_id, str) or not profile_id
                    or not isinstance(profile, dict)
                    or not isinstance(profile.get("python_range"), str)
                    or not profile["python_range"].strip()
                    or profile.get("package_version_source") != "registry-run-observed-environment"):
                raise ValueError(f"{path}: invalid runtime profile {profile_id!r}")
            packages = profile.get("packages")
            if (not isinstance(packages, list) or not packages
                    or any(not isinstance(item, str) or not item.strip() for item in packages)
                    or len(set(packages)) != len(packages)):
                raise ValueError(f"{path}: runtime profile {profile_id} requires unique package names")
    assignments: dict[str, list[str]] = {}
    task_contracts: dict[str, dict] = {}
    assigned: set[str] = set()
    for task, entry in tasks.items():
        version = SUPPORTED_MODEL_APIS.get(task)
        if (version is None or not isinstance(entry, dict)
                or entry.get("model_api_version") != version):
            raise ValueError(f"{path}: unsupported model API for task {task}")
        run_ids = entry.get("run_ids")
        if not isinstance(run_ids, list):
            raise ValueError(f"{path}: {task} requires a run_ids list")
        for run_id in run_ids:
            if (not isinstance(run_id, str) or not run_id or run_id in (".", "..")
                    or "/" in run_id or "\\" in run_id):
                raise ValueError(f"{path}: {task} has an invalid run ID {run_id!r}")
            if run_id in assigned:
                raise ValueError(f"{path}: duplicate model assignment for {run_id}")
            assigned.add(run_id)
        assignments[task] = run_ids
        if schema_version == 3:
            expected = TASK_IMPLEMENTATIONS.get(task)
            if expected is None:
                raise ValueError(f"{path}: {task} has no registered model implementation")
            for field, expected_value in expected.items():
                if entry.get(field) != expected_value:
                    raise ValueError(
                        f"{path}: {task} requires {field}={expected_value!r}")
            for field in ("input_schema", "preprocessing_id", "output_schema"):
                if not isinstance(entry.get(field), str) or not entry[field].strip():
                    raise ValueError(f"{path}: {task} requires {field}")
            formats = entry.get("checkpoint_formats")
            if (not isinstance(formats, list) or not formats
                    or any(not isinstance(item, str) or not item.strip() for item in formats)
                    or len(set(formats)) != len(formats)):
                raise ValueError(f"{path}: {task} requires unique checkpoint_formats")
            if entry.get("weight_source") != "registry-run-checkpoint-artifact":
                raise ValueError(f"{path}: {task} has an unsupported weight_source")
            profile_id = entry.get("runtime_profile_id")
            if not isinstance(profile_id, str) or profile_id not in runtime_profiles:
                raise ValueError(f"{path}: {task} references unknown runtime profile {profile_id!r}")
            dependencies = entry.get("model_dependencies")
            if not isinstance(dependencies, dict):
                raise ValueError(f"{path}: {task} requires model_dependencies")
            required = dependencies.get("required_tasks")
            optional = dependencies.get("optional_tasks")
            if any(not isinstance(group, list) for group in (required, optional)):
                raise ValueError(f"{path}: {task} model_dependencies require task lists")
            for group in (required, optional):
                if any(not isinstance(item, str) or not item for item in group):
                    raise ValueError(f"{path}: {task} has an invalid model dependency")
                if len(set(group)) != len(group):
                    raise ValueError(f"{path}: {task} has duplicate model dependencies")
            if set(required).intersection(optional):
                raise ValueError(f"{path}: {task} repeats a dependency as both required and optional")
            expected_dependencies = TASK_MODEL_DEPENDENCIES[task]
            if (set(required) != set(expected_dependencies["required_tasks"])
                    or set(optional) != set(expected_dependencies["optional_tasks"])):
                raise ValueError(f"{path}: {task} model_dependencies conflict with registered implementation")
            task_contracts[task] = entry
    if schema_version == 3:
        for task, contract in task_contracts.items():
            dependencies = contract["model_dependencies"]
            for dependency in (*dependencies["required_tasks"], *dependencies["optional_tasks"]):
                if dependency not in task_contracts:
                    raise ValueError(f"{path}: {task} references unknown model task {dependency}")
                if dependency == task:
                    raise ValueError(f"{path}: {task} cannot depend on itself")
    bc_masks: dict[str, str] = {}
    if schema_version in (2, 3):
        groups = document.get("bc_mask_inputs")
        if not isinstance(groups, dict):
            raise ValueError(f"{path}: expected a bc_mask_inputs object")
        policies = set(assignments.get(BC_TASK, ()))
        for mask, run_ids in groups.items():
            if mask not in BC_MASK_CHANNELS or not isinstance(run_ids, list):
                raise ValueError(f"{path}: invalid BC mask input {mask}")
            for run_id in run_ids:
                if not isinstance(run_id, str) or run_id not in policies or run_id in bc_masks:
                    raise ValueError(f"{path}: invalid or duplicate BC mask input for {run_id!r}")
                bc_masks[run_id] = mask
        missing = policies - bc_masks.keys()
        if missing:
            raise ValueError(f"{path}: missing BC mask input for {', '.join(sorted(missing))}")
    return ModelCatalog(assignments, bc_masks, task_contracts)


def checkpoint_contracts(registry_dir: Path, catalog: ModelCatalog, runs: dict | None = None):
    """Map checkpoint digests to (task, BC mask input), including renamed copies."""
    contracts: dict[str, tuple[str, str | None]] = {}
    for task, run_ids in catalog.tasks.items():
        for run_id in run_ids:
            if runs is None:
                path = registry_dir / "runs" / f"{run_id}.json"
                try:
                    run = json.loads(path.read_text(encoding="utf-8"))
                except FileNotFoundError:
                    continue
            else:
                run = runs.get(run_id, {})
            for artifact in run.get("artifacts", []):
                digest = artifact.get("sha256")
                if artifact.get("role") not in MODEL_CHECKPOINT_ROLES or not digest:
                    continue
                contract = (task, catalog.bc_masks.get(run_id))
                if digest in contracts and contracts[digest] != contract:
                    raise ValueError(f"conflicting checkpoint contracts for sha256 {digest}")
                contracts[digest] = contract
    return contracts


def catalog_errors(registry_dir: Path, runs: dict, datasets: dict | None = None) -> list[str]:
    try:
        catalog = load_catalog(registry_dir)
        checkpoint_contracts(registry_dir, catalog, runs)
    except (OSError, ValueError) as exc:
        return [f"model catalog: {exc}"]
    errors = []
    for task, run_ids in catalog.tasks.items():
        for run_id in run_ids:
            run = runs.get(run_id)
            if run is None:
                errors.append(f"model catalog: {task} references unknown run {run_id}")
            elif not any(item.get("role") == "checkpoint" and (item.get("path") or item.get("uri"))
                         for item in run.get("artifacts", [])):
                errors.append(f"model catalog: {run_id} has no checkpoint artifact")
            if run is not None and run_id in catalog.bc_masks:
                channels = run.get("training_config", {}).get("in_channels")
                if channels is not None and channels != BC_MASK_CHANNELS[catalog.bc_masks[run_id]]:
                    errors.append(f"model catalog: {run_id} mask input conflicts with {channels} channels")
    errors.extend(public_release_errors(registry_dir, runs, catalog, datasets))
    return errors


def public_release_errors(registry_dir: Path, runs: dict, catalog: ModelCatalog,
                          datasets: dict | None = None) -> list[str]:
    """Validate draft/public model identities against registered tasks and artifacts."""
    path = registry_dir / "public-release-plan.json"
    try:
        plan = json.loads(path.read_text(encoding="utf-8"))
        if plan.get("schema_version") != 1 or plan.get("plan_status") not in ("draft", "published"):
            raise ValueError("unsupported release plan schema or status")
        dataset_ids = set(datasets or _dataset_index(registry_dir))
    except (OSError, ValueError, TypeError) as exc:
        return [f"public release plan: {exc}"]

    errors = []
    repo_root = registry_dir.parent
    source_profiles = _load_optional_config(
        repo_root / "configs/public-source-profiles.json", "public source profiles", errors)
    public_catalog = _load_optional_config(
        repo_root / "configs/public-model-catalog.json", "public model catalog", errors)
    target_repositories: dict[str, tuple[str | None, str]] = {}
    model_versions: dict[tuple[str, str], str] = {}
    plan_status = plan.get("plan_status")
    planned_datasets = plan.get("datasets")
    models = plan.get("models")
    if not isinstance(planned_datasets, dict) or not isinstance(models, list):
        return ["public release plan: datasets must be an object and models must be a list"]
    for dataset_id, entry in planned_datasets.items():
        if dataset_id not in dataset_ids:
            errors.append(f"public release plan: unknown dataset {dataset_id}")
        if not isinstance(entry, dict) or entry.get("publication_status") not in ("candidate", "published"):
            errors.append(f"public release plan: invalid dataset publication status for {dataset_id}")
        else:
            _validate_release_metadata(entry, f"dataset {dataset_id}", errors)
            target_repo_id = entry.get("target_repo_id")
            _validate_huggingface_target(target_repo_id, f"dataset {dataset_id}", errors)
            if isinstance(target_repo_id, str):
                if target_repo_id in target_repositories:
                    errors.append(
                        f"public release plan: {target_repo_id} is shared by "
                        f"{target_repositories[target_repo_id][1]} and dataset {dataset_id}")
                target_repositories.setdefault(target_repo_id, (None, f"dataset {dataset_id}"))
            if entry.get("publication_status") == "published":
                _validate_huggingface_pin(
                    entry.get("huggingface"), f"dataset {dataset_id}", errors,
                    expected_repo_id=target_repo_id if isinstance(target_repo_id, str) else None)
        if plan_status == "published" and isinstance(entry, dict) and entry.get("publication_status") != "published":
            errors.append(f"public release plan: published plan contains candidate dataset {dataset_id}")

    by_id = {}
    for model in models:
        if not isinstance(model, dict):
            errors.append("public release plan: each model entry must be an object")
            continue
        model_id = model.get("model_id")
        if not isinstance(model_id, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", model_id):
            errors.append(f"public release plan: invalid model_id {model_id!r}")
            continue
        if model_id in by_id:
            errors.append(f"public release plan: duplicate model_id {model_id}")
        by_id[model_id] = model
        _validate_release_metadata(model, f"model {model_id}", errors)
        _validate_source_release(model, model_id, f"model {model_id}", errors, source_profiles)
        target_repo_id = model.get("target_repo_id")
        _validate_huggingface_target(target_repo_id, f"model {model_id}", errors)
        task, run_id, dataset_id = model.get("task"), model.get("run_id"), model.get("dataset_id")
        if isinstance(target_repo_id, str):
            previous_task, previous_label = target_repositories.setdefault(
                target_repo_id, (task if isinstance(task, str) else None, f"model {model_id}"),
            )
            if previous_task is None or previous_task != task:
                errors.append(
                    f"public release plan: {target_repo_id} is shared by "
                    f"{previous_label} and model {model_id}")
            elif isinstance(version := model.get("release_version"), str):
                key = (target_repo_id, version)
                if key in model_versions:
                    errors.append(
                        f"public release plan: {target_repo_id} release {version} is shared by "
                        f"model {model_versions[key]} and model {model_id}")
                else:
                    model_versions[key] = model_id
        run = runs.get(run_id) if isinstance(run_id, str) else None
        if (not isinstance(task, str) or task not in catalog.tasks
                or model.get("model_api_version") != SUPPORTED_MODEL_APIS.get(task)
                or not isinstance(run_id, str) or run_id not in catalog.tasks.get(task, ())):
            errors.append(f"public release plan: {model_id} task/run assignment is not registered")
        if run is None:
            errors.append(f"public release plan: {model_id} references unknown run {run_id}")
        else:
            if not isinstance(dataset_id, str) or run.get("dataset_id") != dataset_id:
                errors.append(f"public release plan: {model_id} dataset conflicts with run {run_id}")
            if not isinstance(dataset_id, str) or dataset_id not in dataset_ids:
                errors.append(f"public release plan: {model_id} references unknown dataset {dataset_id}")
            role = model.get("checkpoint_role")
            artifacts = [item for item in run.get("artifacts", [])
                         if item.get("role") == role and item.get("sha256")]
            if role not in MODEL_CHECKPOINT_ROLES or not artifacts:
                errors.append(f"public release plan: {model_id} has no hashed checkpoint role {role!r}")
            policy = model.get("inference_policy")
            if policy is not None and (
                task != BC_TASK or not isinstance(policy, dict)
                or policy.get("mask_input") != catalog.bc_masks.get(run_id)
                or not isinstance(policy.get("display_name"), str)
                or not policy["display_name"].strip()
                or ("bc_preset" in policy and (
                    not isinstance(policy["bc_preset"], str) or not policy["bc_preset"].strip()))
                or policy.get("sha256") not in {item["sha256"] for item in artifacts}
            ):
                errors.append(f"public release plan: {model_id} inference policy conflicts with the run")
            if model.get("publication_status") == "published":
                pin = model.get("huggingface")
                _validate_huggingface_pin(
                    pin, f"model {model_id}", errors,
                    expected_repo_id=target_repo_id if isinstance(target_repo_id, str) else None)
                if isinstance(pin, dict):
                    digests = {item.get("sha256") for item in pin.get("files", [])
                               if isinstance(item, dict)}
                    expected = {item.get("sha256") for item in artifacts}
                    if not digests.intersection(expected):
                        errors.append(f"public release plan: {model_id} Hugging Face files omit the checkpoint hash")
        if model.get("publication_status") not in ("candidate", "published"):
            errors.append(f"public release plan: invalid publication status for {model_id}")
        elif plan_status == "published" and model.get("publication_status") != "published":
            errors.append(f"public release plan: published plan contains candidate model {model_id}")
        dependencies = model.get("auxiliary_model_ids")
        if not isinstance(dependencies, list) or any(not isinstance(value, str) for value in dependencies):
            errors.append(f"public release plan: {model_id} auxiliary_model_ids must be a string list")

    if source_profiles is not None:
        _validate_source_profile_index(source_profiles, by_id, errors)
    public_models = {}
    for model_id, model in by_id.items():
        public_id = model.get("public_model_id", model_id)
        if not isinstance(public_id, str) or not re.fullmatch(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", public_id):
            errors.append(f"public release plan: {model_id} has an invalid public_model_id")
        elif public_id in public_models:
            errors.append(f"public release plan: duplicate public model ID {public_id}")
        else:
            public_models[public_id] = model
    if public_catalog is not None:
        _validate_public_catalog(public_catalog, public_models, errors)

    for model_id, model in by_id.items():
        dependencies = model.get("auxiliary_model_ids")
        for dependency in dependencies if isinstance(dependencies, list) else ():
            if dependency not in by_id:
                errors.append(f"public release plan: {model_id} references unknown auxiliary model {dependency}")
            elif dependency == model_id:
                errors.append(f"public release plan: {model_id} cannot depend on itself")
        if model.get("dataset_id") not in planned_datasets:
            errors.append(f"public release plan: {model_id} dataset is not in the publication plan")
        run_id = model.get("run_id")
        mask = catalog.bc_masks.get(run_id) if isinstance(run_id, str) else None
        if model.get("task") == BC_TASK and mask in BC_MASK_AUXILIARY:
            required = BC_MASK_AUXILIARY[mask]
            auxiliary = dependencies if isinstance(dependencies, list) else ()
            if not any(by_id.get(item, {}).get("task") == required for item in auxiliary):
                errors.append(
                    f"public release plan: {model_id} {mask} mask input requires an "
                    f"{required} auxiliary model")
    return errors


def _load_optional_config(path: Path, label: str, errors: list[str]) -> dict | None:
    if not path.is_file():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        errors.append(f"{label}: {exc}")
        return None
    if not isinstance(document, dict):
        errors.append(f"{label}: expected a JSON object")
        return None
    return document


def _validate_source_release(model: dict, model_id: str, label: str, errors: list[str],
                             source_profiles: dict | None) -> None:
    release = model.get("source_release")
    if not isinstance(release, dict):
        errors.append(f"public release plan: {label} has no source_release block")
        return
    status = release.get("status")
    if status not in SOURCE_RELEASE_STATUSES:
        errors.append(f"public release plan: {label} has an invalid source release status")
    version = release.get("version")
    if not isinstance(version, str) or not SOURCE_VERSION_PATTERN.fullmatch(version):
        errors.append(f"public release plan: {label} source_release.version must be MAJOR.MINOR.PATCH")
    profiles = release.get("profiles")
    if (not isinstance(profiles, list) or not profiles
            or any(kind not in SOURCE_PROFILE_KINDS for kind in profiles)
            or len(set(profiles)) != len(profiles)):
        errors.append(
            f"public release plan: {label} source_release.profiles must list inference/training")
        profiles = []
    git_sha, tag = release.get("git_sha"), release.get("tag")
    manifest_sha = release.get("manifest_sha256")
    dirty = release.get("dirty")
    if git_sha is not None and (not isinstance(git_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", git_sha)):
        errors.append(f"public release plan: {label} source_release.git_sha must be a full commit SHA")
    if tag is not None and (not isinstance(tag, str) or not tag.strip()):
        errors.append(f"public release plan: {label} source_release.tag must be a non-empty string")
    if manifest_sha is not None and (
            not isinstance(manifest_sha, str) or not SHA256_PATTERN.fullmatch(manifest_sha)):
        errors.append(f"public release plan: {label} source_release.manifest_sha256 must be SHA-256")
    if dirty is not None and not isinstance(dirty, bool):
        errors.append(f"public release plan: {label} source_release.dirty must be a boolean")
    if status == "published":
        if git_sha is None:
            errors.append(f"public release plan: {label} published source release has no git_sha")
        if not isinstance(tag, str) or not tag.strip():
            errors.append(f"public release plan: {label} published source release has no tag")
        elif isinstance(version, str) and tag != f"v{version}":
            errors.append(f"public release plan: {label} source tag must be v{version}")
        if manifest_sha is None:
            errors.append(f"public release plan: {label} published source release has no manifest_sha256")
        if dirty is not False:
            errors.append(f"public release plan: {label} published source release must be clean")
    if source_profiles is None:
        return
    config_models = source_profiles.get("models")
    if not isinstance(config_models, dict):
        return
    entry = config_models.get(model_id)
    if not isinstance(entry, dict):
        errors.append(f"public release plan: {label} is missing from the source profile config")
        return
    config_version = entry.get("release_version", source_profiles.get("release_version"))
    if version != config_version:
        errors.append(
            f"public release plan: {label} source version does not match "
            f"configs/public-source-profiles.json release_version")
    profile_kinds = [kind for kind in SOURCE_PROFILE_KINDS if kind in entry]
    if profiles and set(profiles) != set(profile_kinds):
        errors.append(
            f"public release plan: {label} source profiles do not match "
            f"configs/public-source-profiles.json")
    role = SOURCE_ROLE_BY_TASK.get(model.get("task"))
    if role is not None and entry.get("roles") != [role]:
        errors.append(
            f"public release plan: {label} source roles do not match its task role {role}")


def _validate_source_profile_index(config: dict, by_id: dict[str, dict],
                                   errors: list[str]) -> None:
    if config.get("schema_version") != 1:
        errors.append("public source profiles: schema_version must be 1")
    version = config.get("release_version")
    if not isinstance(version, str) or not SOURCE_VERSION_PATTERN.fullmatch(version):
        errors.append("public source profiles: release_version must be MAJOR.MINOR.PATCH")
    models = config.get("models")
    if not isinstance(models, dict):
        errors.append("public source profiles: models must be an object")
        return
    for model_id, entry in models.items():
        label = f"public source profiles: model {model_id}"
        if model_id not in by_id:
            errors.append(f"{label} is not registered in the release plan")
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        model_version = entry.get("release_version", version)
        if not isinstance(model_version, str) or not SOURCE_VERSION_PATTERN.fullmatch(model_version):
            errors.append(f"{label} release_version must be MAJOR.MINOR.PATCH")
        roles = entry.get("roles")
        if (not isinstance(roles, list) or len(roles) != 1
                or roles[0] not in SOURCE_ROLE_BY_TASK.values()):
            errors.append(f"{label} requires exactly one source role")
        elif model_id in by_id:
            expected = SOURCE_ROLE_BY_TASK.get(by_id[model_id].get("task"))
            if expected is not None and roles[0] != expected:
                errors.append(f"{label} role conflicts with its release plan task")
        for kind in SOURCE_PROFILE_KINDS:
            profile = entry.get(kind)
            if not isinstance(profile, dict):
                errors.append(f"{label} requires a {kind} profile")
                continue
            if profile.get("base") != kind:
                errors.append(f"{label} {kind} base must be {kind}")
            remove = profile.get("remove")
            if (not isinstance(remove, list)
                    or any(not isinstance(item, str) or not item for item in remove)
                    or len(set(remove)) != len(remove)):
                errors.append(f"{label} {kind} remove must be a unique string list")


def _validate_public_catalog(catalog: dict, by_id: dict[str, dict], errors: list[str]) -> None:
    if catalog.get("schema_version") != 1:
        errors.append("public model catalog: schema_version must be 1")
    models = catalog.get("models")
    if not isinstance(models, dict) or not models:
        errors.append("public model catalog: models must be a non-empty object")
        return
    seen_models: set[str] = set()
    for role, entry in models.items():
        label = f"public model catalog: role {role}"
        if not isinstance(entry, dict):
            errors.append(f"{label} must be an object")
            continue
        model_id = entry.get("model_id")
        model = by_id.get(model_id) if isinstance(model_id, str) else None
        if model is None:
            errors.append(f"{label} advertises a model outside the release plan")
            continue
        if model_id in seen_models:
            errors.append(f"public model catalog: duplicate model_id {model_id}")
        seen_models.add(model_id)
        pin = model.get("huggingface") if isinstance(model.get("huggingface"), dict) else {}
        if entry.get("task") != model.get("task"):
            errors.append(f"{label} task does not match the release plan")
        if (entry.get("repo_id") != model.get("target_repo_id")
                or entry.get("repo_id") != pin.get("repo_id")):
            errors.append(f"{label} repo_id does not match the release plan")
        if entry.get("release_version") != model.get("release_version"):
            errors.append(f"{label} release_version does not match the release plan")
        if entry.get("license") != model.get("license"):
            errors.append(f"{label} license does not match the release plan")
        if entry.get("revision") != pin.get("revision"):
            errors.append(f"{label} revision does not match the Hugging Face pin")
        pinned_files = {item.get("sha256"): item.get("path")
                        for item in pin.get("files", []) if isinstance(item, dict)}
        sha = entry.get("sha256")
        if sha not in pinned_files:
            errors.append(f"{label} sha256 is not pinned in the release plan")
        elif entry.get("filename") != pinned_files[sha]:
            errors.append(f"{label} filename does not match the pinned weight path")
        policy = model.get("inference_policy")
        if isinstance(policy, dict) and any(
            entry.get(key) != policy.get(key) for key in ("bc_preset", "mask_input", "sha256")
        ):
            errors.append(f"{label} inference settings do not match the release plan")
    dependencies = catalog.get("route_dependencies")
    if not isinstance(dependencies, dict):
        errors.append("public model catalog: route_dependencies must be an object")


def _dataset_index(registry_dir: Path) -> dict:
    path = registry_dir / "datasets" / "index.json"
    return json.loads(path.read_text(encoding="utf-8"))["datasets"]


def _validate_huggingface_target(repo_id: object, label: str, errors: list[str]) -> None:
    pattern = rf"{re.escape(HF_ORGANIZATION)}/[a-z0-9]+(?:-[a-z0-9]+)*"
    if not isinstance(repo_id, str) or not re.fullmatch(pattern, repo_id):
        errors.append(
            f"public release plan: {label} target_repo_id must be a valid "
            f"{HF_ORGANIZATION}/<repo-name> ID")


def _validate_release_metadata(entry: dict, label: str, errors: list[str]) -> None:
    version = entry.get("release_version")
    if (entry.get("version_scheme") != "GENERATION.REVISION"
            or not isinstance(version, str)
            or not re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)", version)):
        errors.append(
            f"public release plan: {label} release_version must use GENERATION.REVISION")
    license_id = entry.get("license")
    if not isinstance(license_id, str) or not re.fullmatch(r"[A-Za-z0-9.+-]+", license_id):
        errors.append(f"public release plan: {label} must declare a license identifier")


def _validate_huggingface_pin(pin: dict | None, label: str, errors: list[str],
                             *, expected_repo_id: str | None = None) -> None:
    if not isinstance(pin, dict):
        errors.append(f"public release plan: {label} is published without a Hugging Face pin")
        return
    repo_id, revision, files = pin.get("repo_id"), pin.get("revision"), pin.get("files")
    if not isinstance(repo_id, str) or not repo_id.strip():
        errors.append(f"public release plan: {label} has no Hugging Face repo_id")
    elif expected_repo_id is not None and repo_id != expected_repo_id:
        errors.append(
            f"public release plan: {label} Hugging Face repo_id does not match "
            f"target_repo_id {expected_repo_id}")
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        errors.append(f"public release plan: {label} revision must be a full commit SHA")
    if not isinstance(files, list) or not files:
        errors.append(f"public release plan: {label} has no pinned files")
        return
    for item in files:
        if (not isinstance(item, dict) or not isinstance(item.get("path"), str)
                or not isinstance(item.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", item["sha256"])):
            errors.append(f"public release plan: {label} has an invalid file hash entry")
