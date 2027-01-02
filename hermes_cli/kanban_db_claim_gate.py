"""The checks every ``ready -> running`` claim makes inside its write transaction, whoever takes the card.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via ``_kb``.
"""

from __future__ import annotations

import sqlite3


def ready_to_claim(conn: sqlite3.Connection, task_id: str, now: int) -> bool:
    """False when ``task_id`` may not start now. Caller holds the txn.

    Single enforcement point: never ready -> running with an undone parent, whichever writer set
    'ready'. Demotes to 'todo'; recompute_ready re-promotes when the parents finish. Also closes a
    leaked prior run so the claim CAS does not strand it.
    """
    if _kb.restore_loop_triage(conn, task_id, "ready"):
        return False
    if not _kb._parents_satisfied(conn, task_id):
        conn.execute("UPDATE tasks SET status = 'todo' WHERE id = ? AND status = 'ready'", (task_id,))
        _kb._append_event(conn, task_id, "claim_rejected", {"reason": "parents_not_done"})
        return False
    _kb._reclaim_dangling_run(
        conn, task_id, statuses=("ready",), now=now, note="invariant recovery on re-claim",
    )
    return True


# Late-bound origin namespace (import-cycle breaking, as the sibling kanban_db_* modules).
from hermes_cli import kanban_db as _kb
