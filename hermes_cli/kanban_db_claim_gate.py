"""The checks before a card starts, whoever takes it: may it start now (dispatcher and ``claim-next``), and the
re-checks every ``ready -> running`` claim makes inside its write transaction.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via ``_kb``.
"""

from __future__ import annotations

import sqlite3
from typing import Optional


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


PER_PROFILE_CAP = "per_profile_cap"


def start_refusal(
    conn: sqlite3.Connection, task_id: str, *, lane: str, board: Optional[str],
    per_profile_cap: Optional[int], running: int,
) -> Optional[str]:
    """Why ``task_id`` may not start for an agent that already runs ``running`` cards: ``PER_PROFILE_CAP`` or a
    respawn-guard reason. None = go. The dispatcher and ``claim-next`` both ask here, so they cannot differ."""
    if per_profile_cap is not None and running >= per_profile_cap:
        return PER_PROFILE_CAP
    return _kbd.check_respawn_guard(conn, task_id, lane=lane, board=board)


# Late-bound origin namespace (import-cycle breaking, as the sibling kanban_db_* modules).
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_dispatch as _kbd
