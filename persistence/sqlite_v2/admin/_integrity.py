"""``PRAGMA quick_check`` and ``PRAGMA integrity_check`` on a read-only connection, with the same b-tree verdict on
every SQLite the provider supports.

On some SQLite releases (3.44.6, the oldest supported, among them) FTS5's integrity method checks the inverted index
by running ``INSERT INTO t(t) VALUES('integrity-check')`` on the checking connection. On a read-only connection that
write is refused, so the pragma answers every FTS5 table with ``unable to validate the inverted index for FTS5 table
<schema>.<table>: attempt to write a readonly database`` however sound the file is. Later releases check the index
without writing and need no help.

The pragma walks every b-tree of a schema, the FTS5 shadow tables included, before it calls any virtual table's
integrity method, so those rows say nothing about the b-trees: the b-tree verdict stands on every release. What a
library that checks by writing cannot do on a read-only connection is verify an FTS5 inverted index against itself;
on such a library :func:`check` drops exactly those rows and logs the tables it could not verify. Whether the running
library is one of them is shown, not assumed from its version: :func:`fts5_check_writes` asks it on a throwaway file,
and only when such a row appears. On a library that checks FTS5 read-only, every row is returned as SQLite gave it.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

__all__ = ["check", "fts5_check_writes"]

logger = logging.getLogger("hermes_state")

_UNVERIFIABLE = re.compile(
    r"unable to validate the inverted index for FTS5 table (.+): attempt to write a readonly database", re.DOTALL)


def _unverifiable(row: Any) -> Optional[str]:
    """The table a refused-write FTS5 row names, None for any other row."""
    match = _UNVERIFIABLE.fullmatch(row) if isinstance(row, str) else None
    return None if match is None else match.group(1)


def fts5_check_writes() -> bool:
    """Whether this process's SQLite checks an FTS5 index by writing: a read-only connection on a sound one-row FTS5
    table, in a throwaway file, gets the refused-write complaint from ``quick_check``."""
    with tempfile.TemporaryDirectory(prefix="hermes-fts5-check-") as work:
        path = Path(work) / "probe.db"
        with closing(sqlite3.connect(str(path))) as conn:
            conn.execute("CREATE VIRTUAL TABLE probe USING fts5(body)")
            conn.execute("INSERT INTO probe(body) VALUES ('probe')")
            conn.commit()
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
            rows = [row[0] for row in conn.execute("PRAGMA quick_check")]
    return any(_unverifiable(row) for row in rows)


def check(conn: sqlite3.Connection, pragma: str = "quick_check", limit: int = 100) -> list[Any]:
    """The rows of ``PRAGMA <pragma>(<limit>)`` on ``conn`` (``["ok"]`` when sound). On a library shown to check FTS5
    by writing, the rows that only say an FTS5 index could not be checked read-only are left out (``["ok"]`` when
    nothing else is left), after a second run sized so that no other complaint within ``limit`` is cut off behind
    them; both runs read one snapshot. When the probe cannot run, every row stands."""
    began = not conn.in_transaction
    if began:
        conn.execute("BEGIN")
    try:
        rows = [row[0] for row in conn.execute(f"PRAGMA {pragma}({int(limit)})")]
        if not any(_unverifiable(row) for row in rows):
            return rows
        try:
            writes = fts5_check_writes()
        except (OSError, sqlite3.Error):
            return rows
        if not writes:
            return rows
        if len(rows) >= limit:
            virtual = sum(1 for row in conn.execute("PRAGMA table_list") if row[2] == "virtual")
            rows = [row[0] for row in conn.execute(f"PRAGMA {pragma}({int(limit) + virtual})")]
    finally:
        if began and conn.in_transaction:
            conn.execute("COMMIT")
    skipped = [table for table in map(_unverifiable, rows) if table]
    if skipped:
        logger.warning("%s could not verify the FTS5 index of %s: this SQLite (%s) checks FTS5 only on a writable "
                       "connection; every b-tree was checked", pragma, ", ".join(skipped), sqlite3.sqlite_version)
    return [row for row in rows if not _unverifiable(row)][:limit] or ["ok"]
