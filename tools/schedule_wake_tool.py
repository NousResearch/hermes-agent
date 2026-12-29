"""schedule_wake: the agent sets a one-shot alarm for the chat it is working in (#122444).

Offered only where the gateway can start a later turn. The toolset is dropped for one-shot runs
(``agent.oneshot_footprint``), cron runs and subagents; the check below covers stateless surfaces (API
server, Kanban and managed workers). The firing side is ``hermes_cli/wake.py``.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Optional

from gateway.session_context import async_delivery_supported, get_session_env
from gateway.session_finite import is_finite_turn
from hermes_cli.wake import schedule_wake
from hermes_time import get_timezone
from tools.registry import no_cache_check_fn, registry, tool_error

MIN_WAKE_DELAY_SECONDS = 60


@no_cache_check_fn  # the answer belongs to the session being built, not to the process
def check_schedule_wake_requirements() -> bool:
    return async_delivery_supported()


def _fires_at(args: dict) -> float:
    delay, at_iso = args.get("delay_secs"), str(args.get("at_iso") or "").strip()
    if (delay is None) == (not at_iso):
        raise ValueError("pass exactly one of delay_secs or at_iso")
    now = time.time()
    if delay is not None:
        fires_at = now + float(delay)
    else:
        at = datetime.fromisoformat(at_iso)  # without an offset: the profile's clock, which the prompt shows
        fires_at = (at if at.tzinfo else at.replace(tzinfo=get_timezone())).timestamp()
    if not fires_at - now >= MIN_WAKE_DELAY_SECONDS - 1:  # 1 s slack for clock reads; NaN fails too
        raise ValueError(f"the wake must be at least {MIN_WAKE_DELAY_SECONDS}s from now")
    datetime.fromtimestamp(fires_at)  # an unrepresentable time would never come due
    return fires_at


def schedule_wake_tool(args: dict, session_id: Optional[str] = None) -> str:
    prompt = str(args.get("prompt") or "").strip()
    session_id = session_id or get_session_env("HERMES_SESSION_ID", "")
    if not prompt or not session_id:
        return tool_error("schedule_wake needs a non-empty prompt, inside a session")
    # A resumed chat's pinned tool list can still have this tool in a run that has no later turn.
    if is_finite_turn():  # ``chat -q --resume`` on an interactive chat
        return tool_error("schedule_wake is unavailable: this is a one-shot run and its chat closes after this reply")
    if not check_schedule_wake_requirements():
        return tool_error("schedule_wake is unavailable: this session ends with its reply")
    try:
        state = schedule_wake(session_id, prompt, _fires_at(args), session_key=get_session_env("HERMES_SESSION_KEY", ""))
    except (ValueError, TypeError, OverflowError, OSError, RuntimeError) as exc:
        return tool_error(f"schedule_wake: {exc}")
    fires_at = datetime.fromtimestamp(state.fires_at).astimezone(get_timezone())
    return json.dumps({"success": True, "fires_at": fires_at.isoformat(timespec="seconds")})


SCHEDULE_WAKE_SCHEMA = {
    "name": "schedule_wake",
    "description": (
        "Wake yourself in this chat once, at a later time. The prompt then arrives as a new turn, with no user "
        "input. Use it when the next useful step is waiting on something that will not notify you. One wake per "
        "chat: a new one replaces it. Background processes and subagents already wake you when they finish; a "
        "reminder for the user belongs in cronjob_manage."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "prompt": {"type": "string", "description": "What to do when you wake."},
            "delay_secs": {"type": "number", "description": "Seconds from now (min 60). Pass this or at_iso."},
            "at_iso": {"type": "string", "description": "ISO timestamp, local time unless it has an offset."},
        },
        "required": ["prompt"],
    },
}


registry.register(
    name="schedule_wake",
    toolset="wake",
    schema=SCHEDULE_WAKE_SCHEMA,
    handler=lambda args, **kw: schedule_wake_tool(args, session_id=kw.get("session_id")),
    check_fn=check_schedule_wake_requirements,
)
