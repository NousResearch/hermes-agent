"""Short-lived evidence of human actions that answer the agent without a user turn.

Approval taps, answered clarify questions, sudo prompts and vault one-time codes settle an
agent wait without persisting a user message. A goal paused in needs_user checks its blocker
against the transcript, so without this trace the judge never sees the action the user took.
"""
from __future__ import annotations

import threading
import time
from collections import deque
from datetime import UTC, datetime
from typing import Any

_MAX_PER_SESSION = 8
_TTL_SECONDS = 30 * 60
_MAX_SESSIONS = 256
_ENTRIES: dict[str, deque[dict[str, Any]]] = {}
_LOCK = threading.Lock()

_APPROVED = frozenset({"once", "session", "always"})
_ANSWERED = {
    "approval": _APPROVED | {"deny"},
    "clarify": frozenset({"submitted"}),
    "sudo": frozenset({"provided"}),
    "vault_code": frozenset({"provided"}),
}


def _summary(kind: str, prompt: str, outcome: str) -> str:
    if outcome not in _ANSWERED.get(kind, ()):
        return ""
    prompt = " ".join(str(prompt or "").split())
    if len(prompt) > 160:
        prompt = prompt[:157] + "..."
    if kind == "approval":
        if outcome in _APPROVED:
            return f"User approved an action (choice: {outcome}): {prompt}" if prompt else (
                f"User approved an action (choice: {outcome})")
        return f"User denied an approval request: {prompt}" if prompt else "User denied an approval request"
    if kind == "clarify":
        return f"User answered a clarifying question: {prompt}" if prompt else "User answered a clarifying question"
    if kind == "sudo":
        return f"User entered the sudo password: {prompt}" if prompt else "User entered the sudo password"
    return f"User entered a one-time code for: {prompt}" if prompt else "User entered a one-time code"


def record_human_input(*, session_id: str = "", session_key: str = "", kind: str, prompt: str = "",
                       outcome: str = "", now: float | None = None) -> bool:
    """Record an answered human prompt under the session's goal/routing identifiers. Secrets are
    never passed here: *prompt* is the force-redacted display text, never a typed password or code."""
    summary = _summary(kind, prompt, outcome)
    if not summary:
        return False
    entry = {"at": float(now if now is not None else time.time()), "kind": kind, "summary": summary}
    keys = {str(key) for key in (session_id, session_key) if key}
    with _LOCK:
        for key in keys:
            bucket = _ENTRIES.get(key)
            if bucket is None:
                if len(_ENTRIES) >= _MAX_SESSIONS:
                    _ENTRIES.pop(next(iter(_ENTRIES)))
                bucket = _ENTRIES[key] = deque(maxlen=_MAX_PER_SESSION)
            bucket.append(entry)
    return True


def user_action_evidence(session_id: str, *, since: float = 0.0, now: float | None = None) -> str:
    """Bullet lines for answered human actions recorded at or after *since*; empty when none."""
    key = str(session_id or "")
    if not key:
        return ""
    now = time.time() if now is None else float(now)
    cutoff = max(float(since or 0.0), now - _TTL_SECONDS)
    with _LOCK:
        bucket = _ENTRIES.get(key)
        if not bucket:
            return ""
        fresh = [dict(entry) for entry in bucket if entry["at"] >= cutoff]
        kept = deque((entry for entry in bucket if entry["at"] >= cutoff), maxlen=_MAX_PER_SESSION)
        if kept:
            _ENTRIES[key] = kept
        else:
            _ENTRIES.pop(key, None)
    return "\n".join(
        f"- [{datetime.fromtimestamp(entry['at'], UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}] {entry['summary']}"
        for entry in fresh
    )
