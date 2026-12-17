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

# A blocker check asks a yes/no question about the USER's action, not goal completion: the strict
# deliverable rule of JUDGE_SYSTEM_PROMPT would reject a plain "approved" / "done" reply.
BLOCKER_JUDGE_SYSTEM_PROMPT = (
    "You check whether the user has cleared the blocker a paused goal is waiting on. "
    "You receive the blocker, the user's latest message, the agent's latest response, and any "
    "recorded user actions from this turn (approval/denial taps, answered questions, entered "
    "one-time codes).\n"
    "DONE — the evidence shows the user did or answered what the blocker asked for. A plain "
    "\"done\", \"yes\", \"approved\" or \"continue\" reply counts when it answers the blocker; "
    "a recorded approval or accepted one-time code counts when it matches. Do not require proof "
    "of the overall goal or a deliverable; only the awaited user action.\n"
    "NEEDS_USER — the user has not done or answered it yet; say what is still missing.\n\n"
    "Reply ONLY with a single JSON object on one line:\n"
    '{"verdict": "done", "reason": "<one sentence>"}\n'
    '{"verdict": "needs_user", "reason": "<one sentence>"}'
)

BLOCKER_JUDGE_USER_PROMPT_TEMPLATE = (
    "{goal}\n\n"
    "{response}\n\n"
    "Current time: {current_time}\n\n"
    "Has the user done or answered what the goal was waiting on — done, or needs_user?"
)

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


def blocker_unavailable_decision(manager, state, reason: str, *, verify: bool):
    """The judge did not answer (parse/transport failure): stay paused, leave blocker_checks alone
    so a flaky judge never turns a waiting pause into a hold, and surface the skipped check."""
    from hermes_cli.goals.manager import _decision

    if verify:
        state.blocker_verify_pending = False
        state.turns_used, state.last_turn_at = state.turns_used + 1, time.time()
    state.last_reason = reason
    manager._save()
    if manager.superseded:
        return _decision(None, False, None, "superseded", "the goal changed while its blocker was checked", "")
    return _decision(
        "paused", False, None, "needs_user", reason,
        f"⏸ Still waiting on you — the blocker check did not count: the judge did not answer ({reason}). "
        "Reply again or use /goal resume.",
    )


def apply_blocker_verdict(manager, state, blocker: str, verdict: str, reason: str, *,
                          verify: bool, count_miss: bool):
    """Apply a blocker check verdict after a judge answered."""
    from hermes_cli.goals.manager import _decision, count_active_delegations

    state.last_reason = reason
    if verify:
        state.blocker_verify_pending = False
        state.turns_used, state.last_turn_at = state.turns_used + 1, time.time()
    if verdict == "done":
        manager.resume(reset_budget=False)
        if manager.superseded:
            return _decision(None, False, None, "superseded", "the goal changed while its blocker was checked", "")
        if state.turns_used >= state.max_turns:
            # The verify turn spent the last turn: cleared, but no budget left to carry on.
            return manager._budget_pause(state, "cleared", reason, " (blocker cleared)")
        if live := count_active_delegations(manager.session_id):
            return manager._subagents_decision(live)
        return _decision("active", True, manager.next_continuation_prompt(), "cleared", reason,
                         "▶ Blocker cleared, resuming the goal.")
    if verify or count_miss:
        return manager._blocker_miss(state, blocker, reason)
    manager._save()
    return _decision("paused", False, None, "needs_user", reason, "")
