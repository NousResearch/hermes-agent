"""Runtime route and roster fields shared by delegation observers."""

from typing import Any


def child_runtime_route(child: Any) -> dict[str, str]:
    """The current route, including a fallback, from the same fields used for session accounting."""
    return {key: value for key in ("model", "provider")
            if isinstance(value := getattr(child, key, None), str) and value}


def subagent_snapshot(record: dict[str, Any]) -> dict[str, Any]:
    """The allowlisted subagent.list row shared by the gateway transports."""
    fields = ("subagent_id", "parent_id", "depth", "goal", "delegation_id", "model", "provider",
              "started_at", "status", "tool_count", "last_tool", "accepting_steer")
    child = record.get("agent")
    session_id = getattr(child, "session_id", None)
    return {**{key: record.get(key) for key in fields}, **child_runtime_route(child),
            "child_session_id": session_id if isinstance(session_id, str) and session_id else None}


def shared_route_value(tasks: list[dict], key: str, default: str | None) -> str | None:
    """Return a unanimous label, the default if none were reported, or None for a mixed batch."""
    values = {task.get(key) for task in tasks}
    if not any(values):
        return default
    return values.pop() if len(values) == 1 else None
