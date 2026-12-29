"""Shared time/filter parsing for `hermes sessions prune` / `archive`."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone, UTC
from typing import Any, Dict, Optional

from hermes_cli.timefmt import coerce_epoch

_DURATION_RE = re.compile(
    r"^(\d+(?:\.\d+)?)\s*"
    r"(s|sec|secs|second|seconds|"
    r"m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|"
    r"d|day|days|"
    r"w|wk|wks|week|weeks)$"
)

_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800}


def parse_duration_seconds(value: str) -> Optional[float]:
    """Parse ``5h`` / ``30m`` / ``2d`` / ``1w`` / ``90`` (bare = days, backward compatible with
    ``--older-than 90``) into seconds. Returns None when the value doesn't look like a duration."""
    s = str(value).strip().lower()
    if re.fullmatch(r"\d+(?:\.\d+)?", s):
        return float(s) * 86400
    m = _DURATION_RE.match(s)
    return None if not m else float(m.group(1)) * _UNIT_SECONDS[m.group(2)[0]]


def parse_point_in_time(value: str, flag: str) -> float:
    """Parse a CLI time value into an epoch timestamp.

    Durations mean "that long ago" (``5h`` = now minus 5 hours); ISO timestamps are taken as-is
    (naive = local time). Raises ``ValueError`` with a user-facing message on bad input.
    """
    s = str(value).strip()
    dur = parse_duration_seconds(s)
    if dur is not None:
        return time.time() - dur
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        raise ValueError(
            f"Invalid value for {flag}: '{value}'. Use a duration like '5h', "
            f"'30m', '2d', '1w', a bare number of days, or an ISO timestamp "
            f"like '2026-07-05' or '2026-07-05 14:30'."
        ) from None
    return dt.timestamp() if dt.tzinfo is None else dt.astimezone(UTC).timestamp()


def format_epoch(ts: Optional[float]) -> str:
    """Render an epoch timestamp as a short local-time string; ``-`` when unset or corrupt."""
    return "-" if (ts := coerce_epoch(ts)) is None else datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")


# (filter key, argparse attr, CLI flag, description template) for the four epoch bounds.
_TIME_BOUNDS = (
    ("last_active_before", "older_than", "--older-than", "last active before {v}"),
    ("last_active_after", "newer_than", "--newer-than", "last active after {v}"),
    ("started_before", "before", "--before", "started before {v}"),
    ("started_after", "after", "--after", "started after {v}"),
)
# (lower key, upper key, window label, lower flag, upper flag); checked in this order.
_WINDOWS = (
    ("started_after", "started_before", "start-time", "--after", "--before"),
    ("last_active_after", "last_active_before", "activity", "--newer-than", "--older-than"),
)
# (filter key, argparse attr, description template) for pass-through filters, in describe order.
# Numeric (min_/max_) filters are described when not None, text filters only when truthy.
_ARG_FILTERS = (
    ("source", "source", "source '{v}'"),
    ("title_like", "title", "title contains '{v}'"),
    ("end_reason", "end_reason", "end reason '{v}'"),
    ("cwd_prefix", "cwd", "cwd under '{v}'"),
    ("min_messages", "min_messages", ">= {v} messages"),
    ("max_messages", "max_messages", "<= {v} messages"),
    ("model_like", "model", "model contains '{v}'"),
    ("provider", "provider", "provider '{v}'"),
    ("user_id", "user", "user '{v}'"),
    ("chat_id", "chat_id", "chat '{v}'"),
    ("chat_type", "chat_type", "chat type '{v}'"),
    ("branch_like", "branch", "git branch contains '{v}'"),
    ("min_tokens", "min_tokens", ">= {v} tokens"),
    ("max_tokens", "max_tokens", "<= {v} tokens"),
    ("min_tool_calls", "min_tool_calls", ">= {v} tool calls"),
    ("max_tool_calls", "max_tool_calls", "<= {v} tool calls"),
)


#: Retired cost bounds. They select sessions to DELETE, so a caller that still sends one is refused, never ignored.
REMOVED_COST_FILTERS = ("min_cost", "max_cost")


def removed_cost_filter_error(name: str) -> str:
    """Why *name* (a flag or request field) is refused, and what to use instead."""
    return (f"{name} was removed because Hermes cannot know what a session cost. No sessions were changed. "
            "Filter by tokens or age instead.")


def build_prune_filters(args: Any) -> dict[str, Any]:
    """Translate argparse Namespace flags into SessionDB filter kwargs.

    ``--older-than`` / ``--newer-than`` bound last activity (freshest of ``last_activity_at`` /
    latest message / ``started_at``); ``--before`` / ``--after`` bound session start time.
    """
    for name in REMOVED_COST_FILTERS:  # a script that builds its own args skips the parser's refusal
        if getattr(args, name, None) is not None:
            raise ValueError(removed_cost_filter_error(name))
    bounds: dict[str, Optional[float]] = {
        key: None if (raw := getattr(args, attr, None)) is None else parse_point_in_time(raw, flag)
        for key, attr, flag, _ in _TIME_BOUNDS
    }
    for lo, hi, label, lo_flag, hi_flag in _WINDOWS:
        lo_val, hi_val = bounds[lo], bounds[hi]
        if hi_val is not None and lo_val is not None and lo_val >= hi_val:
            raise ValueError(
                f"Empty {label} window: the {lo_flag} bound "
                f"({format_epoch(lo_val)}) is not earlier than the "
                f"{hi_flag} bound ({format_epoch(hi_val)})."
            )

    # older_than_days=None: the epoch bounds are the whole story; otherwise prune_sessions' default
    # 90-day cutoff would silently cap an --after/--newer-than-only window.
    return {
        "older_than_days": None,
        **bounds,
        **{key: getattr(args, attr, None) for key, attr, _ in _ARG_FILTERS},
        "archived": True if getattr(args, "archived_only", False) else None,
    }


def describe_filters(filters: dict[str, Any]) -> str:
    """Human-readable summary of active filters for confirmation prompts."""
    parts = [
        template.format(v=format_epoch(filters[key])) for key, _, _, template in _TIME_BOUNDS
        if filters.get(key) is not None
    ] + [
        template.format(v=filters[key]) for key, _, template in _ARG_FILTERS
        if ((filters.get(key) is not None) if key.startswith(("min_", "max_")) else bool(filters.get(key)))
    ]
    if filters.get("archived") is True:
        parts.append("archived only")
    return ", ".join(parts) if parts else "no filters (all ended sessions)"
