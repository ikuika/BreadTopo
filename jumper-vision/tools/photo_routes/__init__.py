"""Optional, task-specific photo recognition routes."""

from importlib import import_module


_INFERENCE_ADAPTERS = {
    "seg": ".seg", "bc": ".bc", "board": ".board", "resistor": ".resistor",
}
_ROUTE_ORDER = ("seg", "bc", "board", "resistor")
if set(_ROUTE_ORDER) != set(_INFERENCE_ADAPTERS):
    raise RuntimeError("photo route order and adapter registration do not match")


def route_names():
    """Return the accepted shared and lazily registered route identifiers."""
    return _ROUTE_ORDER


def route_adapter(route):
    """Load a declared route adapter only when its route is requested."""
    module = _INFERENCE_ADAPTERS.get(route)
    if module is None:
        raise KeyError(route)
    adapter = import_module(module, __name__)
    if getattr(adapter, "ROUTE", None) != route:
        raise RuntimeError(
            f"photo inference adapter {module} declares ROUTE="
            f"{getattr(adapter, 'ROUTE', None)!r}, expected {route!r}"
        )
    return adapter


def inference_adapter(route):
    """Compatibility alias for the former optional inference adapter lookup."""
    return route_adapter(route)


def development_plugins():
    """Return route extensions enabled by the development GUI profile."""
    from . import resistor_gui

    return (resistor_gui,)
