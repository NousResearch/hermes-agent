"""Per-conversation delegation mode: ``auto`` (default, the model may spawn subagents whenever it
decides to) or ``explicit`` (a NEW spawn runs only when the user's own message this turn asks for one).

The mode is checked where the model's ``delegate_task`` call is dispatched, never by changing the
tool list: the tool schema stays in ``tools[]`` either way, so switching modes mid-conversation does
not invalidate the prompt cache. Control actions (list, steer, stop) always run so the user can
still manage subagents that already exist.

State lives in this process, keyed by the gateway's per-chat session key, else the conversation's
root session id (the CLI), so it lasts until changed, ``/new`` in the CLI, or a restart.
"""
from __future__ import annotations

import re
import threading
from typing import Any, Optional

AUTO, EXPLICIT = "auto", "explicit"
MODES = (AUTO, EXPLICIT)

_lock = threading.Lock()
_modes: dict[str, str] = {}

# Words a user writes when they actually want helpers started. Kept narrow on purpose: project
# instructions and tool output never reach this check, only the user's own message for the turn.
_REQUEST_RE = re.compile(
    r"\b(?:delegat\w*|sub-?agents?|spawn\w*|fan[- ]?out|in parallel|parallel (?:agents?|workers?|lanes?)"
    r"|helper agents?)\b",
    re.IGNORECASE,
)


def set_mode(session_key: str, mode: str) -> str:
    """Store *mode* for *session_key* (``auto`` drops the entry); returns the stored mode."""
    if mode not in MODES:
        raise ValueError(f"unknown delegation mode {mode!r}; use one of {', '.join(MODES)}")
    with _lock:
        if mode == AUTO:
            _modes.pop(session_key, None)
        else:
            _modes[session_key] = mode
    return mode


def get_mode(session_key: Optional[str]) -> str:
    if not session_key:
        return AUTO
    with _lock:
        return _modes.get(session_key, AUTO)


def session_key_for(agent: Any) -> str:
    """The key this agent's mode is stored under: the gateway chat key, else the conversation's root
    session id (stable across compaction rotating ``session_id``), else the approval session key."""
    if key := getattr(agent, "_gateway_session_key", None):
        return key
    if callable(root := getattr(agent, "_conversation_root_id", None)) and (key := root()):
        return key
    from approval.context import get_current_session_key
    return get_current_session_key(default="") or getattr(agent, "session_id", "") or ""


def user_asked_for_delegation(text: str) -> bool:
    return bool(text and _REQUEST_RE.search(text))


def spawn_refusal(agent: Any, action: Optional[str]) -> Optional[str]:
    """Refusal text for a model-made ``delegate_task`` call that would start a subagent the user did
    not ask for in an explicit-mode conversation, else ``None``. Nested orchestrators (depth > 0) were
    started by an allowed call, so they are never re-checked."""
    if (action or "").strip().lower() in {"list", "steer", "stop"}:
        return None
    if getattr(agent, "_delegate_depth", 0) > 0:
        return None
    if get_mode(session_key_for(agent)) != EXPLICIT:
        return None
    if user_asked_for_delegation(getattr(agent, "_delegation_request_text", "") or ""):
        return None
    return (
        "Delegation is explicit-only in this conversation (/delegation explicit): subagents start only when "
        "the user's message asks for them, and this one did not. No subagent was started. Do the work "
        "yourself, or ask the user whether they want it delegated."
    )


def describe(mode: str) -> str:
    """One-line status shown by the /delegation slash command on every surface."""
    if mode == EXPLICIT:
        return ("Delegation: explicit — subagents start only when your message asks for them "
                "(e.g. 'delegate this', 'use subagents'). /delegation auto restores the default.")
    return ("Delegation: auto (default) — Hermes may start subagents when it decides to. "
            "/delegation explicit limits that to messages that ask for it.")


def handle_command(session_key: str, arg: str) -> str:
    """Shared ``/delegation [auto|explicit]`` handler: bare shows the mode, an argument sets it."""
    arg = (arg or "").strip().lower()
    if not arg:
        return describe(get_mode(session_key))
    if arg not in MODES:
        return "Usage: /delegation [auto|explicit]"
    return describe(set_mode(session_key, arg))
