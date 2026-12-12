"""Durable hard-delete layer for kanban tasks (card t_d7366009).

Moved out of ``kanban_db/__init__.py`` per the health ratchet's FILE_LINES
remedy (that module is over its line cap and may only shrink; moved code
keeps its caps) — and this is where the audit fix lands: every hard delete
writes exactly one durable row into ``task_deletions``, a table neither
``gc_events`` nor ``_delete_task_relations`` touches, naming the deleted id,
its title/status/assignee snapshot, the acting ``actor``, and the ``via``
surface (cli|dashboard|db). Fleet governance depends on deletions being
attributable; after a purge this row is the last surviving evidence the card
ever existed. ``hermes_cli.kanban_db`` re-exports the public trio and helpers.
Package internals are imported lazily inside the bodies: this module is
loaded by the package ``__init__``, so a module-level import back into the
package would deadlock the cycle.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Optional

# Same logger name as the package: ops greps one name for all kanban DB lines.
_log = logging.getLogger("hermes_cli.kanban_db")


def _delete_task_relations(conn: sqlite3.Connection, task_id: str) -> None:
    """Delete every row referencing ``task_id`` (schema has no ON DELETE CASCADE).

    ``task_deletions`` is deliberately NOT listed: the deletion audit must
    outlive the purge (t_d7366009)."""
    conn.execute("DELETE FROM task_links WHERE parent_id = ? OR child_id = ?", (task_id, task_id))
    for table in ("task_comments", "task_events", "task_runs", "kanban_notify_subs"):
        conn.execute(f"DELETE FROM {table} WHERE task_id = ?", (task_id,))


def _record_task_deletion(
    conn: sqlite3.Connection, task_id: str, *, actor: Optional[str], via: str,
) -> None:
    """Insert the durable audit line for a hard delete, inside the caller's txn.

    Snapshots identity fields (title/status/assignee) *before* the wipe — after
    the DELETE there is nothing left to attribute the act to. Lives in
    ``task_deletions``, which neither ``gc_events`` nor
    :func:`_delete_task_relations` touches, so it is the last surviving
    evidence a purged card ever existed."""
    row = conn.execute(
        "SELECT title, status, assignee FROM tasks WHERE id = ?", (task_id,),
    ).fetchone()
    conn.execute(
        "INSERT INTO task_deletions (task_id, title, status, assignee, actor, via, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (
            task_id,
            row["title"] if row else None,
            row["status"] if row else None,
            row["assignee"] if row else None,
            (actor or "").strip() or None,
            (via or "").strip() or "unknown",
            int(time.time()),
        ),
    )
    _log.info(
        "kanban: hard-deleting task %s (status=%s, actor=%s, via=%s): %r",
        task_id, row["status"] if row else None, actor, via,
        (row["title"] if row else None),
    )


def delete_archived_task(
    conn: sqlite3.Connection, task_id: str, *,
    actor: Optional[str] = None, via: str = "cli",
) -> bool:
    """Hard-delete an ARCHIVED task (+ related rows); anything else must be
    archived first so data loss takes two deliberate actions.

    Leaves exactly one ``task_deletions`` audit row (id, title, actor, via)
    written inside the same txn, before any row is wiped. ``actor`` should name
    the human/profile that issued the delete; ``via`` the surface
    (cli|dashboard|db)."""
    from hermes_cli.kanban_db import _task_status, write_txn
    with write_txn(conn):
        if _task_status(conn, task_id) != "archived":
            return False
        _record_task_deletion(conn, task_id, actor=actor, via=via)
        _delete_task_relations(conn, task_id)
        cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        return cur.rowcount == 1


def delete_task(
    conn: sqlite3.Connection, task_id: str, *,
    actor: Optional[str] = None, via: str = "db",
) -> bool:
    """Hard-delete a task and its related rows in one txn; False when not found.

    Unconditional (no archived precondition) — the surface that reaches for
    this instead of :func:`delete_archived_task` owns the guard and must pass
    ``actor``/``via`` so the purge stays attributable. Always leaves one
    ``task_deletions`` audit row when a row was actually removed."""
    from hermes_cli.kanban_db import recompute_ready, write_txn
    with write_txn(conn):
        if conn.execute("SELECT 1 FROM tasks WHERE id = ?", (task_id,)).fetchone() is None:
            return False
        _record_task_deletion(conn, task_id, actor=actor, via=via)
        conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
        _delete_task_relations(conn, task_id)
    recompute_ready(conn)
    return True


def list_task_deletions(conn: sqlite3.Connection, *, limit: int = 50) -> list[dict]:
    """Hard-delete audit lines, newest first (cap ``limit``). Read-only."""
    rows = conn.execute(
        "SELECT task_id, title, status, assignee, actor, via, created_at "
        "FROM task_deletions ORDER BY created_at DESC, id DESC LIMIT ?",
        (max(1, int(limit)),),
    ).fetchall()
    return [dict(r) for r in rows]
