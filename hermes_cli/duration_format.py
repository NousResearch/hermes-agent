"""Compact duration text for CLI and agent output (sibling of ``hermes_cli.timefmt``). A module of its own: a process
started before an update still holds the old ``timefmt`` when it first imports ``cli`` or ``agent.insights``."""

from __future__ import annotations


def format_duration_compact(seconds: float) -> str:
    """``45s`` / ``13m`` / ``1h 5m`` / ``2.0d``."""
    # Round to the displayed precision first, then pick the unit: rounding after the pick
    # printed "60s" for 59.6 s and "60m" for 59.6 min.
    total = round(seconds)
    if total < 60:
        return f"{total}s"
    minutes = round(total / 60)
    if minutes < 60:
        return f"{minutes}m"
    hours, remaining_min = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {remaining_min}m" if remaining_min else f"{hours}h"
    return f"{total / 86400:.1f}d"
