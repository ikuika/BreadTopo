"""Photo route adapter for board-only hole-map output."""

ROUTE = "board"
USES_POSE_ENDPOINTS = False
USES_SEG_UPRIGHT = False


def result_fields(instances, request: dict, *, board=None, traces=(), failed=(),
                  round_value=None) -> dict:
    if not board:
        return {}
    rounding = round_value or (lambda value: round(float(value), 2))
    return {"result": {"holes": [
        {"id": hole["id"], "u": rounding(hole["u"]), "v": rounding(hole["v"])}
        for hole in board["holes"]
    ]}}
