"""Photo route adapter for jumper segmentation and mask-based pairing."""

from __future__ import annotations

from vision.mask_pairing import pair_endpoints

ROUTE = "seg"
USES_POSE_ENDPOINTS = True
USES_SEG_UPRIGHT = True
SEGMENTATION_MODEL_KEY = "seg_model"


def infer_pairs(image, endpoints, request: dict, *, context: dict) -> dict:
    """Predict jumper masks and pair detected endpoints using those masks."""
    device = context["device"]
    turns = context["segmentation_turns"]
    warnings = []
    masks = []
    pairs = []
    unpaired = list(endpoints)
    settings = None
    turns_applied = None
    try:
        model = context["load_model"](request["seg_model"])
        masks, device = context["predict_segment_masks"](
            model, image, device, turns=turns, conf=context["seg_conf"],
            imgsz=context["imgsz"], iou=context["seg_iou"],
        )
        turns_applied = turns
    except Exception as exc:
        warnings.append(f"分割失败：{exc}")
    try:
        capacity = int(min(max(int(request.get("capacity", 2)), 1), 8))
        align_weight = float(min(max(float(request.get("align_weight", 4.0)), 0.0), 20.0))
        settings = {
            "pair_mode": "nearest" if context["pair_mode"] == "nearest" else "evidence",
            "radius": context["radius"],
            "capacity": capacity,
            "align_weight": align_weight,
        }
        pairs, unpaired = pair_endpoints(
            endpoints, masks, context["work_width"], context["work_height"],
            context["radius"], pair_mode=settings["pair_mode"], capacity=capacity,
            align_weight=align_weight,
        )
    except Exception as exc:
        warnings.append(f"掩膜配对失败：{exc}")
    return {
        "pairs": pairs,
        "unpaired": unpaired,
        "masks": masks,
        "device": device,
        "bc_scale": 1.0,
        "bc_settings": None,
        "seg_settings": settings,
        "seg_turns_applied": turns_applied,
        "traces": [],
        "failed": [],
        "warnings": warnings,
    }


def result_fields(instances, request: dict, *, board=None, traces=(), failed=(),
                  round_value=None) -> dict:
    pair_mode = request.get("pair_mode", "evidence")
    return {"models": {
        "seg": request.get("seg_model"),
        "pose": request.get("pose_model"),
        "pair_mode": pair_mode,
    }}
