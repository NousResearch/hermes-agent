"""Lagging-store fixtures: drop a declared column so the store looks like a release predating it.

The projection-epoch triggers (t_59d623e8, declared in ``DEFERRED_INDEX_SQL``) name the
projected sessions columns in their ``AFTER UPDATE OF`` lists and ``WHEN old.col IS NOT
new.col`` clauses, and SQLite refuses ``ALTER TABLE ... DROP COLUMN`` while any trigger on
the table references the column (verified on sqlite 3.40.1 and 3.53.1): the lagging-store
helpers that predate the feature reddened the moment it merged. A real store written before
the epoch feature has neither those triggers nor the columns, so a faithful lagging fixture
drops the referencing schema objects first. Applying ``DEFERRED_INDEX_SQL`` is unconditional
on every init/catch-up, so production reconcile re-creates the triggers exactly as a
catching-up legacy store gets them — the fixture then exercises the real catch-up path.
"""
from __future__ import annotations

import re


def drop_sessions_column(conn, column: str) -> None:
    """Drop *column* from ``sessions`` plus every trigger/index that references it.

    The caller owns the transaction (commit/close after this).
    """
    pattern = re.compile(rf"\b{re.escape(column)}\b")
    for kind, name, sql in conn.execute(
        "SELECT type, name, sql FROM sqlite_master "
        "WHERE tbl_name = 'sessions' AND type IN ('trigger', 'index')"
    ).fetchall():
        if sql and pattern.search(sql):
            conn.execute(f"DROP {kind.upper()} IF EXISTS {name}")
    conn.execute(f"ALTER TABLE sessions DROP COLUMN {column}")
