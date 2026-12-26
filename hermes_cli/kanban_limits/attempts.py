"""Optional per-card total-admission cap (``tasks.max_attempts``).

``attempts_used`` counts successful claims of THIS card (ready or review lane) and is
incremented in the claim's own compare-and-swap UPDATE (``kanban_db._claim_and_open_run``),
so the check and the increment are one atomic step. It is never reset by failure clears,
reassignment, unblock or quota requeues. A spawn that fails after admission still
spent its slot. It counts admissions, not tokens, dollars or elapsed time, and it is
scoped to one card id (no cross-card work identity).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Any, Optional

EXHAUSTED_REASON = "total_attempts_exhausted"
EXHAUSTED_BLOCK_REASON = (
    "total_attempts_exhausted: every max_attempts admission is spent; an operator decides what happens next"
)
# Appended to the claim UPDATE's WHERE clause; NULL cap = uncapped.
ADMISSION_OPEN_SQL = "(max_attempts IS NULL OR attempts_used < max_attempts)"


def validate_max_attempts(value: Optional[Any]) -> Optional[int]:
    """``None`` stays uncapped; anything else must be a positive integer."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"max_attempts must be a positive integer or None, got {value!r}")
    return value


def describe_cap(max_attempts: Optional[int], attempts_used: int) -> str:
    """``kanban show`` text for the cap, capped or not."""
    if max_attempts is None:
        return f"none ({attempts_used} admissions so far)"
    return f"{attempts_used}/{max_attempts} admissions used"


def settle_exhausted(conn: sqlite3.Connection, task_id: str, reason: str, lane: str, block_task) -> bool:
    """True when a guarded card needs no further ``respawn_guarded`` event.

    Exhaustion is permanent, unlike the cooldown guards, so it must not write one event per
    dispatcher tick or sit in ``ready`` looking stranded. A ready card is parked for a human
    with ``block_task`` (``needs_input``; the block-loop breaker routes a repeated
    unblock to triage). The status fence protects a concurrently admitted final worker.
    A review card, which ``block_task`` cannot take, is reported once.
    """
    if reason != EXHAUSTED_REASON:
        return False
    if lane == "ready" and block_task(
        conn, task_id, kind="needs_input", reason=EXHAUSTED_BLOCK_REASON, expected_status="ready",
    ):
        return True
    last = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? ORDER BY id DESC LIMIT 1", (task_id,),
    ).fetchone()
    return last is not None and last[0] == "respawn_guarded" and json.loads(last[1] or "{}").get("reason") == reason
