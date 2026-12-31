"""Read-only board snapshot for triage/LLM steps (``hermes kanban snapshot``).

Split out of :mod:`hermes_cli.kanban_db` (which re-exports these names) so that module keeps
its size budget. Reaches ``kanban_db`` late-bound via ``_kb`` (import-cycle breaking).
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any

_SNAPSHOT_STATUS_ORDER = ("triage", "todo", "scheduled", "ready", "running", "blocked", "review")


def board_stats(conn: sqlite3.Connection) -> dict:
    """Per-status + per-assignee counts and the oldest ``ready`` age (staleness signal)."""
    by_status: dict[str, int] = {}
    for row in conn.execute(
        "SELECT status, COUNT(*) AS n FROM tasks "
        "WHERE status != 'archived' GROUP BY status"
    ):
        by_status[row["status"]] = int(row["n"])

    by_assignee = _kb._counts_by_assignee(conn)

    oldest_row = conn.execute(
        "SELECT MIN(created_at) AS ts FROM tasks WHERE status = 'ready'"
    ).fetchone()
    now = int(time.time())
    oldest_ready_age = (
        (now - int(oldest_row["ts"]))
        if oldest_row and oldest_row["ts"] is not None else None
    )

    return {
        "by_status": by_status,
        "by_assignee": by_assignee,
        "oldest_ready_age_seconds": oldest_ready_age,
        "now": now,
    }


def _snapshot_task(t: Any, parents: dict[str, list[str]]) -> dict:
    """One compact card entry for board_snapshot: what a triage LLM needs, nothing else."""
    body = (t.body or "").strip()
    return {
        "id": t.id, "title": t.title, "status": t.status, "assignee": t.assignee,
        "priority": t.priority, "created_at": t.created_at,
        "parents": parents.get(t.id, []),
        "body_preview": body.splitlines()[0][:200] if body else None,
    }


def board_snapshot(conn: sqlite3.Connection, *, recent_hours: int = 24, recent_limit: int = 20) -> dict:
    """One flat view of the board for an LLM/triage step (read-only): counts, per-status
    task sections, and the tasks completed in the last ``recent_hours``.

    ``done`` tasks are listed only under ``recent_completed`` — the ``done`` section is always
    empty, because completed work is history, not backlog.
    """
    now = int(time.time())
    tasks = _kb.list_tasks(conn, include_archived=False)
    parents: dict[str, list[str]] = {}
    for row in conn.execute("SELECT parent_id, child_id FROM task_links"):
        parents.setdefault(row["child_id"], []).append(row["parent_id"])

    sections: dict[str, list[dict]] = {k: [] for k in _SNAPSHOT_STATUS_ORDER}
    sections["done"] = []
    for t in tasks:
        bucket = sections.setdefault(t.status, [])
        if t.status != "done":
            bucket.append(_snapshot_task(t, parents))

    cutoff = now - max(0, int(recent_hours)) * 3600
    recent = [t for t in _kb.list_tasks(conn, status="done", include_archived=True)
              if (t.completed_at or 0) >= cutoff]
    recent.sort(key=lambda t: t.completed_at or 0, reverse=True)

    return {
        "schema": 1,
        "board": _kb.get_current_board(),
        "generated_at": now,
        "counts": board_stats(conn),
        "sections": {**sections, "recent_completed": [_snapshot_task(t, parents) for t in recent[:recent_limit]]},
    }


from hermes_cli import kanban_db as _kb
