"""Single owner for ``/swarm [on|off|status]`` slash-command parsing and replies."""

from __future__ import annotations

from typing import Any

from agent.swarm.runtime import load_state, toggle_session

_USAGE = "Usage: /swarm [on|off|status]"


def _delegation_available(agent: Any) -> bool:
    if agent is None:
        return True
    names = getattr(agent, "valid_tool_names", None)
    return names is None or "delegate_task" in names


def handle_swarm_command(
    db: Any,
    session_id: str | None,
    arg: str,
    *,
    persistence: Any = None,
    agent: Any = None,
) -> str:
    """Single owner for ``/swarm [on|off|status]`` across CLI and gateway."""
    if not session_id:
        return "Swarm mode requires an active session."
    sub = (arg or "").strip().lower()
    if sub in ("", "status"):
        state = load_state(db, session_id, persistence=persistence)
        return f"Swarm mode is {'ON' if state.role == 'swarm' else 'OFF'}."
    if sub in ("on", "enable", "true"):
        if not _delegation_available(agent):
            return "Cannot enable Swarm mode: delegate_task is disabled in this session."
        res, saved = toggle_session(db, session_id, True, persistence=persistence)
        if not saved:
            return "Could not save Swarm mode (send a first message or connect to a writable session store)."
        return (
            "Swarm mode enabled for this session (takes effect on the next turn; workers keep full tools)."
            if res.changed
            else "Swarm mode is already ON for this session."
        )
    if sub in ("off", "disable", "false"):
        res, saved = toggle_session(db, session_id, False, persistence=persistence)
        if not saved:
            return "Could not save Swarm mode change (session store is not writable)."
        return (
            "Swarm mode disabled for this session (takes effect on the next turn; running workers continue)."
            if res.changed
            else "Swarm mode is already OFF for this session."
        )
    return _USAGE
