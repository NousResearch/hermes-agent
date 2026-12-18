"""Approvals that last only for the task the person just asked for.

``Allow until my next message`` (answer ``task``) sits between ``once`` (this one call) and ``session`` (the whole chat). The
answer approves the same approval keys a session answer would (so it never reaches a different kind
of action), but only until the task ends: the start of the next top-level turn in that chat, which
is the person's next message or any other turn the chat runs on its own, or the chat ending
(``/new``, reset). Subagents and background forks working for the current turn keep it: they are
part of the same task. Nothing is written to disk, so a restart also ends it.
"""

from __future__ import annotations

import threading

_lock = threading.Lock()
_grants: dict[object, set[str]] = {}


def grant(grant_key: object, pattern_keys: list[str]) -> None:
    """Approve *pattern_keys* for the rest of the current task under *grant_key*."""
    with _lock:
        _grants.setdefault(grant_key, set()).update(pattern_keys)


def covers(grant_key: object, aliases) -> bool:
    """True when any of *aliases* was approved for the current task."""
    with _lock:
        held = _grants.get(grant_key, ())
        return any(alias in held for alias in aliases)


def end_task(session_key: str) -> None:
    """The task is over: every task-scoped approval in this chat (all profiles) asks again."""
    if not session_key:
        return
    with _lock:
        for key in list(_grants):
            if key == session_key or (isinstance(key, tuple) and key[0] == session_key):
                _grants.pop(key, None)
