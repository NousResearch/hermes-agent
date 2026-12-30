"""How long a triage card waits after a failed automatic decomposition.

Each dispatcher tick bills the auxiliary model for every card it tries, so a card that keeps failing
must not be tried on every tick. The wait lives in the card's own ``task_events``, so a gateway restart
does not reset it. The card stays in triage and recovers by itself once the cause is fixed. Manual
``specify`` / ``decompose`` never read this.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli.kanban_triage.promote import ProposalInput

logger = logging.getLogger(__name__)

FAILED_EVENT = "auto_decompose_failed"
BACKOFF_BASE_SECONDS = 300
BACKOFF_CAP_SECONDS = 3600

# A newer event of one of the other kinds means the card changed, or re-entered triage: try it afresh.
_LAST_FAILURE_SQL = """
    SELECT payload FROM task_events e WHERE e.kind = 'auto_decompose_failed' AND e.id = (
        SELECT MAX(id) FROM task_events WHERE task_id = ?
        AND kind IN ('auto_decompose_failed', 'edited', 'status', 'unblocked', 'block_loop_detected'))
"""


def _last_failure(conn, task_id: str) -> dict:
    row = conn.execute(_LAST_FAILURE_SQL, (task_id,)).fetchone()
    return kb._json_dict(row["payload"]) if row else {}


def without_deferred(task_ids: list[str]) -> list[str]:
    """``task_ids`` minus the cards still waiting out a failure, in the same order."""
    now = time.time()
    due = []
    with kbc.connect_closing() as conn:
        for tid in task_ids:
            last = _last_failure(conn, tid)
            retry_at = last.get("retry_at")
            if not last or (retry_at is not None and retry_at <= now):
                due.append(tid)
    return due


def record_failure(task_id: str, reason: str, *, retry: bool = True,
                   expected: Optional[ProposalInput] = None) -> Optional[dict]:
    """Store one failed attempt; ``retry=False`` waits for the card to change instead of for a time.
    Record nothing if the card changed, left triage, is held, or was refused a graph it does not
    own because it had left triage for a moment."""
    with kbc.connect_closing() as conn, kb.write_txn(conn):
        row = conn.execute(
            "SELECT title, body, assignee FROM tasks WHERE id = ? AND status = 'triage'", (task_id,),
        ).fetchone()
        if row is None or kb.is_loop_parked(conn, task_id):
            return None
        if expected is not None and not expected.matches(row):
            logger.info("kanban auto-decompose: discarded result for %s after a card edit", task_id)
            return None
        if not retry and not conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'decomposed' LIMIT 1", (task_id,),
        ).fetchone():
            return None
        attempt = int(_last_failure(conn, task_id).get("attempt") or 0) + 1
        # The exponent is bounded so a card failing for weeks cannot build a huge integer.
        delay = min(BACKOFF_CAP_SECONDS, BACKOFF_BASE_SECONDS * 2 ** min(attempt - 1, 10))
        payload = {"attempt": attempt, "reason": reason, "retry_at": int(time.time()) + delay if retry else None}
        kb._append_event(conn, task_id, FAILED_EVENT, payload)
    return payload
