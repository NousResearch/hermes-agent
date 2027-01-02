"""The checks before a card starts, whoever takes it: may it start now (dispatcher and ``claim-next``), and the
re-checks every ``ready -> running`` claim makes inside its write transaction.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound via ``_kb``.
"""

from __future__ import annotations

import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, Optional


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


@dataclass
class Reserved:
    """What assigned and review cards that could start now need: their agents and folders."""

    agents: Counter[str] = field(default_factory=Counter)
    dirs: set[str] = field(default_factory=set)

    def takes_folder_of(self, conn: sqlite3.Connection, task_id: str) -> bool:
        """A folder a worker is in already is the claim's own refusal, with its event on the card."""
        return _kbw.workspace_holder(conn, task_id) is None and _kbw.preview_busy(conn, task_id, set(self.dirs))


def reserve(
    conn: sqlite3.Connection, reviews: Iterable[sqlite3.Row], ready: Iterable[sqlite3.Row], *,
    board: Optional[str], per_profile_cap: Optional[int], running: dict[str, int],
) -> Reserved:
    """What a pool card must leave free for cards that already have an agent. Each counts once per agent and
    folder, under the gates that would start it: a second card of a capped agent or in the same folder holds
    nothing. Nor does one whose last start failed: it is retried, but must not keep its agent idle meanwhile."""
    exists, held = _kbd._profile_exists_fn(), Reserved()
    for lane, rows in (("review", reviews), ("ready", ready)):
        for row in rows:
            name = row["assignee"]
            if not name or (exists is not None and not exists(name)) or _last_start_failed(conn, row["id"]):
                continue
            if start_refusal(conn, row["id"], lane=lane, board=board, per_profile_cap=per_profile_cap,
                             running=running.get(name, 0) + held.agents[name]) is None \
                    and not _kbw.preview_busy(conn, row["id"], held.dirs):
                held.agents[name] += 1
    return held


def _last_start_failed(conn: sqlite3.Connection, task_id: str) -> bool:
    run = conn.execute("SELECT outcome FROM task_runs WHERE task_id = ? ORDER BY id DESC LIMIT 1", (task_id,)).fetchone()
    return run is not None and run["outcome"] == "spawn_failed"


def running_by_agent(conn: sqlite3.Connection) -> dict[str, int]:
    return {row["assignee"]: int(row["n"]) for row in conn.execute(
        "SELECT assignee, COUNT(*) AS n FROM tasks WHERE status = 'running' AND assignee IS NOT NULL GROUP BY assignee")}


# Late-bound origin namespace (import-cycle breaking, as the sibling kanban_db_* modules).
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_dispatch as _kbd
from hermes_cli import kanban_db_workspace as _kbw
