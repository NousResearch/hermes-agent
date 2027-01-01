"""Manual promotion of one triage card (``kanban_promote``).

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound
via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import sqlite3
from typing import Optional


def promote_triage_task(
    conn: sqlite3.Connection, task_id: str, *, actor: str, reason: Optional[str] = None,
) -> tuple[bool, Optional[str], str]:
    """Promote a ``triage`` task into the normal flow — and *only* a triage task.

    Lands ``ready`` when every direct parent is already terminal, otherwise
    ``todo`` with the unmet parents named in the error. The flip is a single
    guarded ``UPDATE ... WHERE status = 'triage'`` inside one IMMEDIATE txn, so
    a concurrent transition cannot be overwritten and no other status (in
    particular never ``running``) is reachable from here.

    Returns ``(ok, error, landed_status)``; ``landed_status`` is the status the
    task was in when refused (so the caller can report it) or the status the
    task actually landed in on success.
    """
    with _kb.write_txn(conn):
        row = conn.execute("SELECT status FROM tasks WHERE id = ?", (task_id,)).fetchone()
        if row is None:
            return False, f"task {task_id} not found", ""
        current = row["status"]
        if current != "triage":
            return False, (
                f"task {task_id} is {current!r}; kanban_promote only applies to "
                f"'triage' — it is not an arbitrary status setter"
            ), current
        if _kb.is_loop_parked(conn, task_id):  # a model's promote is not the person's release
            return False, f"task {task_id} is {_kb.HELD_REASON}", current
        unmet = [pid for pid, _status in _kb.unsatisfied_parents(conn, task_id)]
        landing = _kb._landing_status_after_parents(conn, task_id)
        upd = conn.execute(
            "UPDATE tasks SET status = ? WHERE id = ? AND status = 'triage'",
            (landing, task_id),
        )
        if upd.rowcount != 1:
            return False, f"task {task_id} status changed during promotion", ""
        _kb._append_event(
            conn, task_id, "promoted_manual",
            {
                "actor": actor, "reason": reason, "status": landing,
                "source": "triage", "unsatisfied_parents": unmet,
            },
        )
    return True, None, landing


from hermes_cli import kanban_db as _kb  # bottom import: cycle breaking
