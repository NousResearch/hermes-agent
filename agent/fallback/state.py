"""Bounded cooldown state parsing; v1 deadlines remain valid during migration."""
from __future__ import annotations

import json
import math


def reset_epoch(value) -> float | None:
    """Adapter input is absolute epoch seconds, never milliseconds or clock text."""
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    try:
        stamp = float(value)
    except (ValueError, OverflowError):
        return None
    return stamp if math.isfinite(stamp) and 0 < stamp <= 253402300799 else None


def read_state(raw: str | None) -> tuple[dict, dict, dict]:
    if raw is not None and len(raw) > 262144:
        raise ValueError("cooldown state exceeds bounds")
    state = json.loads(raw) if raw is not None else {"version": 2, "entries": {}, "providers": {}, "clears": {}}
    if not isinstance(state, dict) or type(state["version"]) is not int or state["version"] not in (1, 2):
        raise ValueError("unsupported cooldown state")
    entries = state["entries"]
    providers = state["providers"] if state["version"] == 2 else {}
    clears = state["clears"] if state["version"] == 2 else {}
    if not isinstance(entries, dict) or not isinstance(providers, dict) or not isinstance(clears, dict):
        raise ValueError("invalid cooldown maps")
    if any(len(v) > 256 for v in (entries, providers, clears)):
        raise ValueError("cooldown state exceeds bounds")
    if any(not isinstance(k, str) or len(k) != 64 or reset_epoch(v) is None for k, v in entries.items()):
        raise ValueError("invalid cooldown entry")
    if any(k not in entries or not isinstance(v, str) or len(v) > 256 for k, v in providers.items()):
        raise ValueError("invalid cooldown provider")
    # The empty label is reserved for an explicit unreadable-store recovery.
    if any(not isinstance(k, str) or len(k) > 256 or type(v) is not int or v < 0 for k, v in clears.items()):
        raise ValueError("invalid clear generation")
    return entries, providers, clears
