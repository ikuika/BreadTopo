"""Versioned checkpoint construction and compatibility checks for BC policies."""

from __future__ import annotations

BC_CHECKPOINT_SCHEMA_VERSION = 1
BC_MODEL_API_VERSION = 1
# 已登记的掩膜通道以 mvctl.model_catalog.BC_MASK_CHANNELS 为准（训练运行要保持
# 无第三方依赖，这里内联同一张表，由 test_bc_checkpoint 交叉核对）；unknown 只存在于
# 尚未补齐语义的六通道 checkpoint。
MASK_INPUT_CHANNELS = {
    "none": 5,
    "instance": 6,
    "instance-union": 6,
    "semantic-foreground": 6,
    "unknown": 6,
}
MASK_INPUT_CHOICES = tuple(MASK_INPUT_CHANNELS)


def normalize_mask_input(in_channels: int, mask_input: str | None) -> str:
    """Return a valid mask-channel contract for five- or six-channel policies."""
    in_channels = int(in_channels)
    if in_channels == 5:
        if mask_input not in (None, "none"):
            raise ValueError(f"五通道策略不能声明掩膜输入 {mask_input}")
        return "none"
    if in_channels != 6:
        raise ValueError(f"BC 策略只支持 5 或 6 个输入通道，收到 {in_channels}")
    mask_input = "unknown" if mask_input is None else str(mask_input)
    if MASK_INPUT_CHANNELS.get(mask_input) != in_channels or mask_input == "none":
        raise ValueError(f"六通道策略不支持掩膜契约 {mask_input}")
    return mask_input


def ensure_checkpoint_schema(checkpoint: dict, *, mask_input: str | None = None) -> dict:
    """Add the current metadata to a legacy policy checkpoint without changing weights."""
    schema = checkpoint.get("checkpoint_schema_version")
    if schema is not None and schema != BC_CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"不支持的 BC checkpoint schema {schema}")
    api = checkpoint.get("model_api_version")
    if api is not None and api != BC_MODEL_API_VERSION:
        raise ValueError(f"不支持的 BC model API {api}")

    in_channels = int(checkpoint.get("in_channels", 5))
    declared = checkpoint.get("mask_input")
    if mask_input is not None:
        if declared not in (None, "unknown", mask_input):
            raise ValueError(
                f"不能把已有 checkpoint 掩膜契约从 {declared} 改为 {mask_input}"
            )
        declared = mask_input
    normalized = normalize_mask_input(in_channels, declared)
    return {
        **checkpoint,
        "checkpoint_schema_version": BC_CHECKPOINT_SCHEMA_VERSION,
        "model_api_version": BC_MODEL_API_VERSION,
        "in_channels": in_channels,
        "mask_input": normalized,
    }


def make_policy_checkpoint(model_state: dict, *, bins: int, in_channels: int = 5,
                           center: int = 5, mask_input: str | None = None,
                           **fields) -> dict:
    """Build a versioned checkpoint with a shared architecture/input envelope."""
    checkpoint = {
        **fields,
        "model": model_state,
        "bins": int(bins),
        "in_channels": int(in_channels),
        "center": int(center),
    }
    return ensure_checkpoint_schema(checkpoint, mask_input=mask_input)


def validate_checkpoint_schema(checkpoint: dict) -> None:
    """Validate versioned metadata; checkpoints predating the schema stay readable."""
    if "checkpoint_schema_version" not in checkpoint:
        return
    normalized = ensure_checkpoint_schema(checkpoint)
    if normalized["mask_input"] != checkpoint.get("mask_input"):
        raise ValueError("BC checkpoint 的 mask_input 与输入通道数不匹配")


def validate_bc_mask_input(channels: int, supplied: str, expected: str | None = None,
                           *, allow_mismatch: bool = False) -> dict | None:
    """Validate tensor shape and mask semantics independently.

    Shared by the photo BC route and the registry validator so the inference
    runtime does not import the ``mvctl`` command package. ``unknown`` marks a
    legacy six-channel checkpoint without semantics and is not a valid contract.
    """
    for mask in (supplied, expected):
        if mask is not None and (mask == "unknown" or MASK_INPUT_CHANNELS.get(mask) != channels):
            raise ValueError(f"BC checkpoint 有 {channels} 个输入通道，与掩膜契约 {mask} 不兼容")
    if expected is not None and supplied != expected:
        if not allow_mismatch:
            raise ValueError(f"BC 策略要求 {expected}，当前提供 {supplied}")
        return {"expected": expected, "supplied": supplied}
    return None


def check_init_mask_input(checkpoint: dict, mask_input: str, *,
                          in_channels: int | None = None) -> None:
    """Refuse to inherit weights while relabeling their mask contract.

    ``mask_input`` is the contract of the new policy. Channel changes (5→6 zero-fill
    or dropping the mask channel) carry no inherited mask semantics and are allowed;
    unknown legacy six-channel checkpoints can be completed explicitly.
    """
    source = int(checkpoint.get("in_channels", 5))
    target = source if in_channels is None else int(in_channels)
    if source != target:
        return
    declared = checkpoint.get("mask_input", "none" if source == 5 else "unknown")
    if declared not in ("unknown", mask_input):
        raise ValueError(
            f"初始权重的掩膜契约是 {declared}，与新策略的 {mask_input} 不一致；"
            "请省略 --mask-input 或使用相同契约"
        )
