"""Resolve the small, version-pinned model set used by the public photo GUI."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CATALOG = ROOT / "configs" / "public-model-catalog.json"
PUBLIC_ROLES = ("seg", "pose", "policy")
ROLE_TASKS = {
    "seg": "jumper-instance-segmentation",
    "pose": "jumper-endpoint-pose",
    "policy": "jumper-trace-policy",
}
ROLE_FLAGS = {"seg": "--seg", "pose": "--pose", "policy": "--policy"}
RELEASE_VERSION = re.compile(r"^[0-9]+\.[0-9]+$")
COMMIT_REVISION = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_public_catalog(path: Path | None = None) -> dict:
    """Load and validate the public-only model allowlist."""
    source = Path(path) if path is not None else DEFAULT_CATALOG
    try:
        document = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"无法读取公开模型目录 {source}: {exc}") from exc
    if not isinstance(document, dict) or document.get("schema_version") != 1:
        raise ValueError(f"{source}: 需要公开模型目录 schema_version=1")

    models = document.get("models")
    if (not isinstance(models, dict) or not models
            or not set(models).issubset(PUBLIC_ROLES)):
        raise ValueError(
            f"{source}: models 必须是非空的公开职责子集：{', '.join(PUBLIC_ROLES)}")

    repos: set[str] = set()
    model_ids: set[str] = set()
    for role, model in models.items():
        if not isinstance(model, dict):
            raise ValueError(f"{source}: models.{role} 必须是对象")
        if model.get("task") != ROLE_TASKS[role]:
            raise ValueError(f"{source}: models.{role}.task 必须为 {ROLE_TASKS[role]}")
        model_id = model.get("model_id")
        repo_id = model.get("repo_id")
        if not isinstance(model_id, str) or not model_id or model_id in model_ids:
            raise ValueError(f"{source}: models.{role}.model_id 缺失或重复")
        model_ids.add(model_id)
        if (not isinstance(repo_id, str) or not repo_id.startswith("BreadTopo/")
                or repo_id.count("/") != 1 or repo_id in repos):
            raise ValueError(f"{source}: models.{role}.repo_id 必须是唯一的 BreadTopo 仓库")
        repos.add(repo_id)
        version = model.get("release_version")
        if not isinstance(version, str) or not RELEASE_VERSION.fullmatch(version):
            raise ValueError(f"{source}: models.{role}.release_version 必须使用 GENERATION.REVISION")
        if model.get("license") != "AGPL-3.0":
            raise ValueError(f"{source}: models.{role}.license 必须为 AGPL-3.0")
        filename = model.get("filename")
        parts = PurePosixPath(filename).parts if isinstance(filename, str) else ()
        if not filename or not parts or filename.startswith("/") or ".." in parts:
            raise ValueError(f"{source}: models.{role}.filename 必须是仓库内相对路径")
        if not isinstance(model.get("sha256"), str) or not SHA256.fullmatch(model["sha256"]):
            raise ValueError(f"{source}: models.{role}.sha256 必须是完整 SHA-256")
        revision = model.get("revision")
        if revision is not None and (
            not isinstance(revision, str) or not COMMIT_REVISION.fullmatch(revision)
        ):
            raise ValueError(f"{source}: models.{role}.revision 必须为空或完整 Hugging Face commit SHA")
        if "bc_preset" in model and (role != "policy"
                                     or not isinstance(model["bc_preset"], str)
                                     or not model["bc_preset"].strip()):
            raise ValueError(f"{source}: models.{role}.bc_preset 必须是 BC 策略的非空预设")

    dependencies = document.get("route_dependencies")
    expected_dependencies = {
        "seg": ["seg", "pose"],
        "bc": ["policy", "pose", "seg"],
        "board": [],
    }
    if dependencies != expected_dependencies:
        raise ValueError(f"{source}: route_dependencies 与公开 GUI 模型契约不一致")
    for route, primary in (("seg", "seg"), ("bc", "policy")):
        if primary in models and not set(expected_dependencies[route]).issubset(models):
            raise ValueError(
                f"{source}: {primary} 角色缺少路线依赖："
                f"{', '.join(expected_dependencies[route])}")
    if "policy" in models and models["policy"].get("mask_input") != "instance":
        raise ValueError(f"{source}: 公开 BC 权重必须声明 mask_input=instance")
    return document


def public_roles(catalog_path: Path | None = None) -> tuple[str, ...]:
    """Return the model roles present in this public source slice."""
    models = load_public_catalog(catalog_path)["models"]
    return tuple(role for role in PUBLIC_ROLES if role in models)


def public_routes(catalog_path: Path | None = None) -> tuple[str, ...]:
    """Return GUI routes that are fully backed by this public source slice."""
    roles = set(public_roles(catalog_path))
    routes = []
    if {"seg", "pose"}.issubset(roles):
        routes.append("seg")
    if {"policy", "seg", "pose"}.issubset(roles):
        routes.append("bc")
    routes.append("board")
    return tuple(routes)


def public_model_entry(role: str, local_path: str | Path | None = None, *,
                       catalog_path: Path | None = None, downloader=None) -> dict:
    """Resolve one allowlisted weight locally or from its immutable HF commit."""
    if role not in PUBLIC_ROLES:
        raise ValueError(f"未知公开模型职责：{role}")
    models = load_public_catalog(catalog_path)["models"]
    if role not in models:
        raise ValueError(f"公开源码切片的模型目录不包含职责：{role}")
    model = models[role]
    if local_path is not None:
        path = Path(local_path).expanduser().absolute()
        if not path.is_file():
            raise ValueError(f"本地权重不存在：{path}")
    else:
        revision = model.get("revision")
        if revision is None:
            raise ValueError(
                f"{model['model_id']} 尚无已发布的 Hugging Face commit；"
                f"发布前请用 {ROLE_FLAGS[role]} 指定本地权重"
            )
        if downloader is None:
            try:
                from huggingface_hub import hf_hub_download
            except ImportError as exc:
                raise ValueError(
                    "公开模型自动下载需要 huggingface_hub；请安装 "
                    "configs/requirements-public-inference.txt"
                ) from exc
            downloader = hf_hub_download
        try:
            # Hub snapshots link to hash-named blobs. Keep the .pt name for model loaders.
            path = Path(downloader(
                repo_id=model["repo_id"], filename=model["filename"],
                revision=revision,
            )).expanduser().absolute()
        except Exception as exc:
            raise ValueError(
                f"下载 {model['repo_id']}@{revision} 失败：{exc}"
            ) from exc
        if not path.is_file():
            raise ValueError(f"Hugging Face 没有返回权重文件：{path}")

    actual_sha256 = sha256_file(path)
    if actual_sha256 != model["sha256"]:
        raise ValueError(
            f"{model['model_id']} 权重 SHA-256 不匹配：期望 {model['sha256']}，"
            f"实际 {actual_sha256}"
        )
    channels = 6 if role == "policy" and model.get("mask_input") == "instance" else None
    return {
        "label": f"{model['display_name']} · v{model['release_version']}",
        "group": "公开发行",
        "path": str(path),
        "run_id": None,
        "model_id": model["model_id"],
        "task": model["task"],
        "repo_id": model["repo_id"],
        "revision": model.get("revision"),
        "release_version": model["release_version"],
        "channels": channels,
        "mask_input": model.get("mask_input"),
        **({"bc_preset": model["bc_preset"]} if "bc_preset" in model else {}),
    }


def public_model_entries(role: str, local_paths, *, catalog_path: Path | None = None,
                         downloader=None) -> list[dict]:
    if role not in PUBLIC_ROLES:
        raise ValueError(f"未知公开模型职责：{role}")
    paths = list(local_paths or [])
    if len(paths) > 1:
        raise ValueError(f"公开目录的 {role} 职责固定为一个模型；{ROLE_FLAGS[role]} 只能指定一次")
    return [public_model_entry(
        role, paths[0] if paths else None, catalog_path=catalog_path,
        downloader=downloader,
    )]
