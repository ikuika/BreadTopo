"""Compatibility defaults and extension fields for photo diagnostic results."""


def round_value(value, digits: int = 2):
    if value is None:
        return None
    try:
        return round(float(value), digits)
    except (TypeError, ValueError):
        return None


def route_fields(adapter, request: dict, instances: list[dict], *, board=None,
                 traces=(), failed=(), round_value=None) -> dict:
    """Build route-owned fields while preserving the existing diagnostic schema.

    The resistor fields remain present with empty values on non-resistor routes
    for compatibility with existing GUI clients and saved diagnostic JSON.
    """
    fields = {
        "result": {"resistors": [], "failed_traces": []},
        "stats": {
            "resistors": 0,
            "resistors_complete": 0,
            "resistor_keypoints": 0,
            "resistor_keypoints_snapped": 0,
        },
        "models": {
            "seg": None, "pose": None, "policy": None, "resistor": None,
            "pair_mode": None,
        },
        "render_data": {"resistors": []},
    }
    if adapter is None or not callable(getattr(adapter, "result_fields", None)):
        return fields

    extension = adapter.result_fields(
        instances, request, board=board, traces=traces, failed=failed,
        round_value=round_value,
    )
    for section in fields:
        fields[section].update(extension.get(section) or {})
    return fields
