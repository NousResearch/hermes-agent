"""Durable auto-decompose guard state for triage cards.

Three consumers share this module:

* ``kanban_decompose.decompose_task`` — the cheap pre-check that refuses a card
  it could never decompose (an existing ``decomposed`` event, a triage park by
  the block-loop breaker) *before* the paid auxiliary LLM call;
* the gateway dispatcher — the per-(board, task) failed-attempt streak and its
  exponential backoff, persisted as ``decompose_attempt_failed`` task events so
  a gateway restart resumes the same streak;
* ``kanban_diagnostics`` — a board diagnostic for cards auto-decompose refused
  or parked.

The ``*_from_events`` helpers are pure (no DB, no time) so rules and tests can
call them on plain event lists; the DB wrappers read the board the caller has
pinned (see ``kanban_db.scoped_current_board``).
"""

from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

#: Consecutive transient failures before a triage card is parked blocked.
DECOMPOSE_ATTEMPT_LIMIT = 3
#: Backoff for the first failure; doubles per attempt (2^n), +10% jitter.
DECOMPOSE_BACKOFF_BASE_SECONDS = 300
DECOMPOSE_BACKOFF_CAP_SECONDS = 3600
#: Task event recording one failed auto-decompose attempt on the card.
DECOMPOSE_ATTEMPT_FAILED_EVENT = "decompose_attempt_failed"
#: Task event an operator/tooling records to give a settled card a fresh epoch.
DECOMPOSE_ATTEMPT_RESET_EVENT = "decompose_attempt_reset"

#: Events that move a card's lifecycle state. The newest one says how the card
#: reached its current column; comments, edits and notifications do not.
STATE_EVENT_KINDS = frozenset({
    "created", "imported", "status", "blocked", "block_loop_detected", "unblocked",
    "dependency_wait", "gave_up", "completed", "crashed", "timed_out", "spawn_failed",
    "reclaimed", "stale", "rate_limited", "promoted_manual", "review_requested",
    "changes_requested", "review_reopened", "archived", "descendant_invalidated",
    "decomposed", "specified",
})

#: An attempt streak resets on success (``decomposed`` / ``specified``), on an
#: operator requeue (``unblocked``) or on the explicit reset event.
_ATTEMPT_RESET_KINDS = frozenset({
    "decomposed", "specified", "unblocked", DECOMPOSE_ATTEMPT_RESET_EVENT,
})

_TERMINAL_BLOCK_LOOP_REASON = (
    "task was parked in triage by the block-loop breaker (block_loop_detected); "
    "auto-decompose refuses it until an operator requeues it"
)
_TERMINAL_DECOMPOSED_REASON = (
    "task already has a committed decomposition (decomposed event); "
    "refusing to call the decomposer again"
)


def event_kind(ev: Any) -> str:
    if isinstance(ev, dict):
        return str(ev.get("kind") or "")
    return str(getattr(ev, "kind", "") or "")


def event_ts(ev: Any) -> int:
    raw = ev.get("created_at") if isinstance(ev, dict) else getattr(ev, "created_at", 0)
    try:
        return int(raw or 0)
    except (TypeError, ValueError):
        return 0


def event_payload(ev: Any) -> dict:
    """Payload as a dict; tolerates a JSON string (sqlite3.Row) or None."""
    raw = ev.get("payload") if isinstance(ev, dict) else getattr(ev, "payload", None)
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def last_state_event(events: Iterable[Any]) -> Any:
    """Newest lifecycle event, or None when the card has no lifecycle event."""
    for ev in reversed(list(events)):
        if event_kind(ev) in STATE_EVENT_KINDS:
            return ev
    return None


def last_state_event_kind(events: Iterable[Any]) -> str:
    ev = last_state_event(events)
    return event_kind(ev) if ev is not None else ""


def terminal_decompose_refusal(events: Iterable[Any]) -> tuple[str, str]:
    """``(code, reason)`` when the card can never be decomposed as it stands.

    ``("", "")`` when the card is eligible. Permanent bars only, no LLM call:
    an existing ``decomposed`` event (``decompose_triage_task`` commits one
    graph per root) or a triage park by the block-loop breaker.
    """
    events = list(events)
    # The loop park is checked first: how the card reached triage decides what
    # an operator unblock restores (its pre-loop ready phase, not triage again).
    if last_state_event_kind(events) == "block_loop_detected":
        return "block_loop", _TERMINAL_BLOCK_LOOP_REASON
    if any(event_kind(ev) == "decomposed" for ev in events):
        return "already_decomposed", _TERMINAL_DECOMPOSED_REASON
    return "", ""


@dataclass
class DecomposeAttempts:
    """Failed auto-decompose attempts since the last reset on one card."""

    attempts: int = 0
    last_reason: str = ""
    last_failed_at: int = 0
    next_at: int = 0
    limit: int = DECOMPOSE_ATTEMPT_LIMIT

    @property
    def exhausted(self) -> bool:
        return self.attempts >= self.limit


def decompose_backoff_seconds(attempt: int) -> int:
    """Delay before the next try after the *attempt*-th failure (1-based): 2^n + jitter."""
    exponent = max(0, int(attempt) - 1)
    base = min(DECOMPOSE_BACKOFF_CAP_SECONDS, DECOMPOSE_BACKOFF_BASE_SECONDS * (2 ** exponent))
    return base + int(base * 0.1 * random.random())


def decompose_attempts_from_events(
    events: Iterable[Any], *, limit: int = DECOMPOSE_ATTEMPT_LIMIT,
) -> DecomposeAttempts:
    state = DecomposeAttempts(limit=limit)
    for ev in events:
        kind = event_kind(ev)
        if kind in _ATTEMPT_RESET_KINDS:
            state = DecomposeAttempts(limit=limit)
        elif kind == DECOMPOSE_ATTEMPT_FAILED_EVENT:
            payload = event_payload(ev)
            state.attempts += 1
            state.last_reason = str(payload.get("reason") or "")
            state.last_failed_at = event_ts(ev)
            state.next_at = int(payload.get("next_at") or 0)
    return state


def _connect_closing():
    from hermes_cli import kanban_db_connect as kbc
    return kbc.connect_closing()


def decompose_attempt_state(
    task_id: str, *, limit: int = DECOMPOSE_ATTEMPT_LIMIT,
) -> DecomposeAttempts:
    """Durable attempt state for ``task_id`` on the current board."""
    from hermes_cli import kanban_db as kb
    with _connect_closing() as conn:
        events = kb.list_events(conn, task_id)
    return decompose_attempts_from_events(events, limit=limit)


def decompose_retry_after(task_id: str, *, now: Optional[int] = None) -> int:
    """Seconds until the next allowed automatic attempt (0 = eligible now)."""
    now_ts = int(now if now is not None else time.time())
    state = decompose_attempt_state(task_id)
    if not state.attempts or state.exhausted:
        return 0
    return max(0, state.next_at - now_ts)


def record_decompose_failure(
    task_id: str, reason: str, *, now: Optional[int] = None,
    limit: int = DECOMPOSE_ATTEMPT_LIMIT,
) -> DecomposeAttempts:
    """Append a ``decompose_attempt_failed`` event and return the new streak."""
    now_ts = int(now if now is not None else time.time())
    from hermes_cli import kanban_db as kb
    with _connect_closing() as conn:
        prev = decompose_attempts_from_events(kb.list_events(conn, task_id), limit=limit)
        attempt = prev.attempts + 1
        # No further auto-retry once the budget is spent: the card is parked.
        next_at = now_ts + decompose_backoff_seconds(attempt) if attempt < limit else now_ts
        with kb.write_txn(conn):
            kb._append_event(conn, task_id, DECOMPOSE_ATTEMPT_FAILED_EVENT, {
                "attempt": attempt,
                "reason": (reason or "")[:500],
                "next_at": next_at,
                "limit": limit,
            })
        return decompose_attempts_from_events(kb.list_events(conn, task_id), limit=limit)
