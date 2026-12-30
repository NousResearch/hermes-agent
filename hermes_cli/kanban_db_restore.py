"""``hermes kanban restore``: the one operator path back from ``archived``.

``archived`` is terminal for the dispatcher — no scheduler state, no claim, no
worker — and this module keeps it that way: it only ever moves a card
``archived`` -> ``todo``. ``todo`` is the parent-gated phase, exactly the landing
``unblock``/``reopen_review`` re-apply, and the normal ``recompute_ready`` pass
lifts it to ``ready`` once every parent is done, so a restore never spawns work
straight out of an archive. Without it the only way back was to re-create the
card, which loses its branch, run history, comments and events (#165353).

Split out of ``hermes_cli.kanban_db`` (at its FILE_LINES ratchet); the
origin-resident helpers are reached late-bound through ``_kb``.
"""

from __future__ import annotations

import sqlite3
import time

# ``restore_task`` outcomes. NOT_ARCHIVED covers "already live" (a no-op) so the
# CLI can stay idempotent instead of failing a repeat restore.
RESTORED = "restored"
NOT_ARCHIVED = "not_archived"
MISSING = "missing"


def restore_task(conn: sqlite3.Connection, task_id: str) -> str:
    """Move an ``archived`` card back to ``todo``; one of :data:`RESTORED`,
    :data:`NOT_ARCHIVED` (already live — a no-op, not an error), :data:`MISSING`.

    The landing phase is ``todo``, never the status the card held before the
    archive: ``archive_task`` writes no payload, so there is no prior status to
    trust, and ``todo`` is the one phase that cannot spawn a worker on its own.

    The reset mirrors the two existing "back to ``todo``" transitions —
    ``unblock_task`` and the descendant invalidation in ``reopen`` — because a
    deliberate restore is a fresh start for the card: the terminal stamp
    (``completed_at``), the claim/worker coordinates and the retry budget all
    belong to the phase being left behind. A ``restored`` event records the
    prior and new status.
    """
    from hermes_cli import kanban_db as _kb

    now = int(time.time())
    with _kb.write_txn(conn):
        row = conn.execute(
            "SELECT status FROM tasks WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return MISSING
        if row["status"] != "archived":
            return NOT_ARCHIVED
        # Keep ``current_run_id IS NULL <=> run row terminal``: archive closes the
        # run, but a row archived by an older/foreign writer may have leaked one.
        _kb._reclaim_dangling_run(
            conn, task_id, statuses=("archived",), now=now,
            note="invariant recovery on restore",
        )
        cur = conn.execute(
            "UPDATE tasks SET status = 'todo', completed_at = NULL, "
            "claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, "
            "worker_started_at = NULL, current_run_id = NULL, scheduled_until = NULL, "
            "consecutive_failures = 0, last_failure_error = NULL "
            "WHERE id = ? AND status = 'archived'",
            (task_id,),
        )
        if cur.rowcount != 1:  # lost a race with a concurrent restore
            return NOT_ARCHIVED
        _kb._append_event(
            conn, task_id, "restored",
            {"prior_status": "archived", "new_status": "todo"},
        )
        return RESTORED
