"""Event-history generation for the Kanban DB: the ``kanban_metadata`` identity of a
board's ``task_events`` history, its rotation, and the event GC that rewrites history.

Signal clients resume from an event cursor; any operation that deletes or renumbers
events rotates the generation inside the same write transaction, so a client holding a
cursor from the previous history resets instead of resuming across the gap.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working. ``kanban_db`` re-imports the public names at
the bottom of the module — callers keep reading ``kanban_db.<name>``.
"""

from __future__ import annotations

import re
import secrets
import sqlite3
import time

EVENT_GENERATION_KEY = "task_events_generation"


def event_generation(conn: sqlite3.Connection) -> str:
    """Return the generation that identifies the current event history."""
    row = conn.execute(
        "SELECT value FROM kanban_metadata WHERE key = ?", (EVENT_GENERATION_KEY,),
    ).fetchone()
    if row is None or not re.fullmatch(r"[0-9a-f]{32}", str(row["value"])):
        raise RuntimeError("kanban event generation is not materialized")
    return str(row["value"])


def _rotate_event_generation(conn: sqlite3.Connection) -> str:
    """Rotate event history identity inside the caller's write transaction."""
    generation = secrets.token_hex(16)
    conn.execute(
        "INSERT INTO kanban_metadata (key, value) VALUES (?, ?) "
        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
        (EVENT_GENERATION_KEY, generation),
    )
    return generation


def gc_events(conn: sqlite3.Connection, *, older_than_seconds: int = 30 * 24 * 3600) -> int:
    """Prune old done/archived events, retaining decomposition identity until task deletion.

    ``older_than_seconds=0`` means everything older than now; the CLI maps
    ``--event-retention-days 0`` to "disabled" before calling this.
    """
    cutoff = int(time.time()) - _kb._retention_seconds(older_than_seconds)
    with _kb.write_txn(conn):
        cur = conn.execute(
            "DELETE FROM task_events WHERE created_at < ? AND kind != 'decomposed' AND task_id IN "
            "(SELECT id FROM tasks WHERE status IN ('done', 'archived'))", (cutoff,),
        )
        if cur.rowcount:
            _rotate_event_generation(conn)
    return int(cur.rowcount or 0)


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
