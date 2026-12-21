"""Idle-exit policy for the classic prompt_toolkit CLI (``display.cli_idle_exit_seconds``)."""

from __future__ import annotations

import math
from typing import Any


def idle_exit_seconds(config: Any) -> float:
    """Configured idle limit in seconds; ``0`` disables the timer.

    Accepts a finite positive number (or numeric string) under
    ``display.cli_idle_exit_seconds``. Booleans, negative values, NaN/inf and
    malformed values fall back to ``0`` so a bad config never exits a live
    session on its own.
    """
    display = config.get("display") if isinstance(config, dict) else None
    raw = display.get("cli_idle_exit_seconds", 0) if isinstance(display, dict) else 0
    if isinstance(raw, bool):
        return 0.0
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= 0:
        return 0.0
    return value
