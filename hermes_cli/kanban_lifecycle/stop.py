"""Stopping a card's worker and proving it is gone.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached late-bound
via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import os
import sqlite3
from typing import Any


def _stop_task_worker(
    conn: sqlite3.Connection, task_id: str, pid, lock, started_at, *, signal_fn=None,
) -> dict:
    """Stop/reap the worker recorded on ``task_id`` and verify it is gone.

    ``stopped`` holds only when the canonical identity (``worker_pid`` plus the
    start-time fingerprint) can no longer be observed alive — the evidence a
    later archive requires — and the outcome is recorded as a
    ``block_worker_termination`` event either way. Identity columns are cleared
    ONLY when proven gone, so a survivor keeps its identity on the row instead
    of becoming an untracked process (#76196). This process never signals
    itself (a worker blocking its own card), and an identity we cannot manage
    is reported as the blocker rather than quietly read as stopped.
    """
    info: dict[str, Any] = {
        "worker_pid": int(pid) if pid else None, "stopped": False,
        "termination_attempted": False, "terminated": False,
    }
    if not pid:
        info["stopped"] = True
        info["note"] = "no worker recorded on the card"
    elif int(pid) == os.getpid():
        info["self"] = True
        info["stopped"] = not _kb._worker_alive(pid, started_at)
        if not info["stopped"]:
            info["blocker"] = (
                f"worker pid {pid} is this process; it must exit before this card "
                f"can be archived"
            )
    else:
        info.update(_kb._terminate_reclaimed_worker(
            pid, lock, signal_fn=signal_fn, started_at=started_at))
        info["stopped"] = not _kb._worker_alive(pid, started_at)
        if not info["stopped"]:
            info["blocker"] = (
                f"worker pid {pid} (start fingerprint {started_at!r}) is still alive; "
                f"its execution cannot be proven stopped"
            )
    with _kb.write_txn(conn):
        if pid and info["stopped"]:
            conn.execute(
                "UPDATE tasks SET worker_pid = NULL, worker_started_at = NULL "
                "WHERE id = ? AND worker_pid = ?", (task_id, int(pid)),
            )
        _kb._append_event(conn, task_id, "block_worker_termination", info)
    return info


from hermes_cli import kanban_db as _kb  # bottom import: cycle breaking
