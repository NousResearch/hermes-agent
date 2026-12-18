#!/usr/bin/env python3
"""Bridge desktop-only tools to Hermes-desktop renderer events.

The desktop ``tui_gateway`` installs an emitter via :func:`set_emitter`; elsewhere it
stays ``None`` and tools report "desktop only". Routing keys off ``HERMES_UI_SESSION_ID``
so the event lands on the window that owns the turn (the sink is lock-guarded).

Window-level events (``pane.reveal``, ``preview.open``) route by
``HERMES_UI_SESSION_ID`` — the window/socket that owns the turn.
Session-scoped events (``message.reaction``) route by ``HERMES_SESSION_ID``
so the renderer's gateway-event stream, keyed on the chat session, receives
the frame on the correct transcript transport (#80678).
"""

import json
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, FrozenSet, Iterator, Optional

from gateway.session_context import get_session_env
from tools.registry import tool_error

# (sid, event, payload) sink, installed by the desktop gateway.
_emit: Optional[Callable[[str, str, dict], None]] = None

# Events that target a specific chat session rather than a window/socket.
# The renderer's gateway-event stream is keyed on the session id, so
# routing these through HERMES_UI_SESSION_ID (the window identity) means
# the frame lands on a stream that doesn't own the transcript and is
# never painted (#80678).
_SESSION_SCOPED_EVENTS: frozenset[str] = frozenset({"message.reaction"})

# The delegated worker a tool call runs for ('' = the chat's own agent). Set by the runtime around a
# worker's conversation (agent/subagents/child_run.py), never from tool arguments: the Desktop gives
# each worker its own Browser tab and keeps it out of its siblings' tabs by this id.
_PREVIEW_LANE: ContextVar[str] = ContextVar("hermes_preview_lane", default="")
# Events that carry the lane: a worker's open lands in that worker's own tab.
_LANE_EVENTS: frozenset[str] = frozenset({"preview.open"})


def preview_lane() -> str:
    """The worker lane of the current tool call, '' for the chat's own agent."""
    return _PREVIEW_LANE.get()


def with_preview_lane(params: dict) -> dict:
    """``params`` for a Browser read/action request carrying the runtime's lane: a ``lane`` the
    caller (tool arguments) supplied is dropped, the current worker's lane is stamped."""
    stamped = {k: v for k, v in params.items() if k != "lane"}
    if lane := preview_lane():
        stamped["lane"] = lane
    return stamped


@contextmanager
def preview_lane_scope(lane: str) -> Iterator[None]:
    """Run a delegated worker's conversation as Browser lane ``lane``."""
    token = _PREVIEW_LANE.set(str(lane or ""))
    try:
        yield
    finally:
        _PREVIEW_LANE.reset(token)


def set_emitter(fn: Optional[Callable[[str, str, dict], None]]) -> None:
    """Install (or clear) the renderer-event sink. Called by the desktop gateway."""
    global _emit
    _emit = fn


def user_enabled(setting: str, default: bool) -> bool:
    """Read a desktop Appearance switch from ``display.<setting>``. The renderer mirrors
    these toggles onto the CONNECTED gateway's config, so this is the user's real answer
    for local/SSH/URL/cloud gateways alike; ``check_fn``s use it to withdraw a tool from
    the schema. Unreadable config -> ``default`` so a shipped-on feature does not vanish
    on a transient read error."""
    try:
        from hermes_cli.config import load_config_readonly
        display = load_config_readonly().get("display")
    except Exception:
        return default
    if not isinstance(display, dict) or setting not in display:
        return default
    return bool(display.get(setting))


def emit(event: str, payload: dict) -> bool:
    """Route ``event`` to the window owning the current turn; False when no emitter."""
    if _emit is None:
        return False
    if event in _SESSION_SCOPED_EVENTS:
        sid = get_session_env("HERMES_SESSION_ID", "")
        if not sid:
            sid = get_session_env("HERMES_UI_SESSION_ID", "")
    else:
        sid = get_session_env("HERMES_UI_SESSION_ID", "")
    if event in _LANE_EVENTS and (lane := preview_lane()):
        payload = {**payload, "lane": lane}
    _emit(sid, event, payload)
    return True


def emit_or_error(event: str, payload: dict, fail_prefix: str, desktop_only: str, result: dict) -> str:
    """Emit ``event``; ``tool_error`` text on failure (``fail_prefix`` + exception, or
    ``desktop_only`` when no emitter), else ``result`` as JSON. Calls ``emit`` via the
    module attribute so tests can patch it."""
    try:
        ok = emit(event, payload)
    except Exception as exc:
        return tool_error(f"{fail_prefix}{exc}")
    return json.dumps(result, ensure_ascii=False) if ok else tool_error(desktop_only)


def passthrough_json(raw) -> str:
    """Desktop answers with a JSON object; pass it through, else wrap the raw text."""
    try:
        return json.dumps(json.loads(raw), ensure_ascii=False)
    except (TypeError, ValueError):
        return json.dumps({"text": str(raw)}, ensure_ascii=False)
