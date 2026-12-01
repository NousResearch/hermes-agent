"""Timestamp parsing shared by credential-pool status, refresh, and cooldown bookkeeping."""

from __future__ import annotations

import math
from datetime import datetime
from typing import Any, Optional


def _parse_absolute_timestamp(value: Any) -> Optional[float]:
    """Best-effort parse of epoch seconds / epoch ms / ISO-8601 into epoch seconds."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        numeric = float(value)
        if numeric <= 0:
            return None
        return numeric / 1000.0 if numeric > 1_000_000_000_000 else numeric
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        try:
            numeric = float(raw)
            return numeric / 1000.0 if numeric > 1_000_000_000_000 else numeric
        except ValueError:
            pass
        try:
            return datetime.fromisoformat(raw).timestamp()
        except ValueError:
            return None
    return None


def reset_epoch_from_context(context: Any) -> Optional[float]:
    """A provider's reset time in Unix seconds, when it has a usable timestamp."""
    value = context.get("reset_at") if isinstance(context, dict) else None
    if isinstance(value, bool):
        return None
    try:
        epoch = _parse_absolute_timestamp(value)
    except (OSError, OverflowError, ValueError):
        return None
    return epoch if epoch is not None and math.isfinite(epoch) and epoch > 0 else None
