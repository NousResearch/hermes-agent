"""Public room child activity is derived only from native indices, states and clocks."""

from __future__ import annotations

MAX_ROOM_CHILDREN = 128
PUBLIC_STATES = frozenset(
    {"queued", "running", "completed", "failed", "cancelled", "unknown"}
)


def indexes(task):
    if not isinstance(task, dict) or not task.get("is_batch"):
        return (0,)
    raw = task.get("task_indexes")
    if raw is None:
        raw = range(min(len(task.get("goals") or ()), MAX_ROOM_CHILDREN))
    return sorted(set(i for i in raw if type(i) is int and i >= 0))[:MAX_ROOM_CHILDREN]


def terminal_status(value):
    if value == "completed":
        return "completed"
    if value in ("error", "failed", "stalled"):
        return "failed"
    if value in ("interrupted", "cancelled", "canceled"):
        return "cancelled"
    return "unknown"


def finish_rows(states, result, overall):
    """A missing child result in a partially successful batch has an unknown outcome."""
    entries = result.get("results") if isinstance(result, dict) else None
    by_index = {
        e["task_index"]: terminal_status(e.get("status"))
        for e in entries or ()
        if isinstance(e, dict) and type(e.get("task_index")) is int
    }
    return [
        (
            idx,
            by_index.get(
                idx,
                "unknown"
                if isinstance(entries, list) and overall == "completed"
                else terminal_status(overall),
            ),
        )
        for idx in states
    ]
