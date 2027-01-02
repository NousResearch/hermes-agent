"""Native agent tools for the classic /goal, /loop and /heartbeat managers.

The managers already back the CLI commands and the gateway pollers; these tools
expose the same persisted per-session state to the model without a wrapper
backend. They only mutate state through the managers, so all existing authority,
compression-rotation and restart behavior stays intact.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from tools.registry import registry


def _session_id(kw: dict[str, Any]) -> str:
    value = kw.get("session_id")
    return value.strip() if isinstance(value, str) else ""


def _json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)


def _error(message: str) -> str:
    return _json({"ok": False, "error": message})


def _state_json(state: Any) -> Optional[dict[str, Any]]:
    if state is None:
        return None
    if hasattr(state, "to_json"):
        return state.to_json()
    if hasattr(state, "to_dict"):
        return state.to_dict()
    return None


def _parse_seconds(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip().lower()
    if text.isdigit():
        return int(text)
    from hermes_cli.heartbeat import interval_seconds
    parsed = interval_seconds(text)
    if parsed is not None:
        return int(parsed)
    from hermes_cli.loops import parse_interval_token
    parsed = parse_interval_token(text)
    return int(parsed) if parsed is not None else None


GOAL_SCHEMA: dict[str, Any] = {
    "name": "goal_manage",
    "description": (
        "Manage this chat's persistent goal (the same state as /goal). Actions: status, set, pause, "
        "resume, clear. Use status before acting if you do not already know the current goal. "
        "Setting a goal makes the gateway continue it across turns and judge progress."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["status", "set", "pause", "resume", "clear"]},
            "goal": {"type": "string", "description": "Required for set: the objective, with success criteria."},
            "max_turns": {"type": "integer", "description": "Optional turn budget for set."},
            "reason": {"type": "string", "description": "Optional pause reason."},
        },
        "required": ["action"],
    },
}

LOOP_SCHEMA: dict[str, Any] = {
    "name": "loop_manage",
    "description": (
        "Manage this chat's recurring loop (the same state as /loop). Actions: status, set, pause, "
        "resume, clear. A loop wakes the chat on its interval until its cap or clear."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["status", "set", "pause", "resume", "clear"]},
            "prompt": {"type": "string", "description": "Required for set: what to do on every tick."},
            "interval": {
                "type": "string",
                "description": "Optional interval such as '10m', '2h' or 'every 30m'; omit for self-paced.",
            },
            "times": {"type": "integer", "description": "Optional run cap for set."},
            "until": {"type": "string", "description": "Optional stop condition for set."},
            "forever": {"type": "boolean", "description": "Remove the loop's max-tick cap for set."},
        },
        "required": ["action"],
    },
}

HEARTBEAT_SCHEMA: dict[str, Any] = {
    "name": "heartbeat_manage",
    "description": (
        "Manage this chat's heartbeat (the same state as /heartbeat). Actions: status, set, pause, "
        "resume, clear. A heartbeat wakes the chat on an interval while idle."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["status", "set", "pause", "resume", "clear"]},
            "prompt": {"type": "string", "description": "Required for set: the instruction on each tick."},
            "interval": {"type": "string", "description": "Required for set: interval such as '30m' or '1h'."},
        },
        "required": ["action"],
    },
}


def goal_manage(args: dict[str, Any], **kw: Any) -> str:
    session_id = _session_id(kw)
    if not session_id:
        return _error("This tool needs an active session.")
    action = str(args.get("action") or "").strip().lower()
    from hermes_cli.goals import GoalManager
    mgr = GoalManager(session_id=session_id)
    try:
        if action == "status":
            mgr.refresh()
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(mgr.state)})
        if action == "set":
            goal = str(args.get("goal") or "").strip()
            if not goal:
                return _error("goal is required for action=set")
            max_turns = args.get("max_turns")
            state = mgr.set(goal, max_turns=int(max_turns) if max_turns else None)
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "pause":
            state = mgr.pause(str(args.get("reason") or "user-paused"))
            if state is None:
                return _error("There is no active goal to pause.")
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "resume":
            state = mgr.resume()
            if state is None:
                return _error("There is no paused goal to resume.")
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "clear":
            mgr.clear()
            return _json({"ok": True, "status": "Goal cleared."})
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    return _error(f"Unknown goal action: {action}")


def loop_manage(args: dict[str, Any], **kw: Any) -> str:
    session_id = _session_id(kw)
    if not session_id:
        return _error("This tool needs an active session.")
    action = str(args.get("action") or "").strip().lower()
    from hermes_cli.loops import LoopManager
    mgr = LoopManager(session_id=session_id)
    try:
        if action == "status":
            mgr.refresh()
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(mgr.state)})
        if action == "set":
            prompt = str(args.get("prompt") or "").strip()
            if not prompt:
                return _error("prompt is required for action=set")
            interval = _parse_seconds(args.get("interval"))
            times = args.get("times")
            state = mgr.set(
                prompt,
                interval_seconds=interval,
                times=int(times) if times else 0,
                until=str(args.get("until") or ""),
                forever=bool(args.get("forever")),
            )
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "pause":
            state = mgr.pause(str(args.get("reason") or "user-paused"))
            if state is None:
                return _error("There is no active loop to pause.")
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "resume":
            state = mgr.resume()
            if state is None:
                return _error("There is no paused loop to resume.")
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "clear":
            cleared = mgr.clear()
            return _json({"ok": True, "cleared": bool(cleared), "status": mgr.status_line()})
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    return _error(f"Unknown loop action: {action}")


def heartbeat_manage(args: dict[str, Any], **kw: Any) -> str:
    session_id = _session_id(kw)
    if not session_id:
        return _error("This tool needs an active session.")
    action = str(args.get("action") or "").strip().lower()
    from hermes_cli.heartbeat import HeartbeatManager
    mgr = HeartbeatManager(session_id=session_id)
    try:
        if action == "status":
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(mgr.state)})
        if action == "set":
            prompt = str(args.get("prompt") or "").strip()
            interval = _parse_seconds(args.get("interval"))
            if not prompt or interval is None:
                return _error("prompt and interval are required for action=set")
            state = mgr.set(prompt, interval)
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "pause":
            state = mgr.pause()
            if state is None:
                return _error("There is no active heartbeat to pause.")
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "resume":
            state = mgr.resume()
            if state is None:
                return _error("There is no paused heartbeat to resume.")
            return _json({"ok": True, "status": mgr.status_line(), "state": _state_json(state)})
        if action == "clear":
            cleared = mgr.clear()
            return _json({"ok": True, "cleared": bool(cleared), "status": mgr.status_line()})
    except (RuntimeError, ValueError) as exc:
        return _error(str(exc))
    return _error(f"Unknown heartbeat action: {action}")


def _handler(args: dict[str, Any], **kw: Any) -> str:
    name = str(args.get("tool") or "").strip()
    if name == "goal_manage":
        return goal_manage(args, **kw)
    if name == "loop_manage":
        return loop_manage(args, **kw)
    if name == "heartbeat_manage":
        return heartbeat_manage(args, **kw)
    return _error("Unknown automation tool.")


registry.register(
    name="goal_manage",
    toolset="automation",
    schema=GOAL_SCHEMA,
    handler=goal_manage,
    emoji="🎯",
)
registry.register(
    name="loop_manage",
    toolset="automation",
    schema=LOOP_SCHEMA,
    handler=loop_manage,
    emoji="🔁",
)
registry.register(
    name="heartbeat_manage",
    toolset="automation",
    schema=HEARTBEAT_SCHEMA,
    handler=heartbeat_manage,
    emoji="💓",
)
