"""The two sides the post-migration checks, the reverse migration and the reverse checks read.

The legacy side is a legacy store file read with plain SQL; the sqlite-v2 side is a directory holding the three sqlite-v2
files, read with plain SQL for set facts (ids, ledgers, receipts) and through the provider's own repositories for what
a caller sees. Neither side reads the migrator's work tables. ``Api`` opens each provider's read-only store on first
use: legacy ``persistence.sqlite`` and ``persistence.sqlite_v2``, each on its own file, whatever provider the home
configures.
"""

from __future__ import annotations

import sqlite3
from contextlib import ExitStack, closing, contextmanager
from functools import cached_property
from pathlib import Path
from typing import Any, Iterator

from ..conversation._messages_rows import reaction_epoch

__all__ = ["Api", "LegacySide", "V2Side", "connect_ro", "with_seen"]


def connect_ro(path: Path) -> sqlite3.Connection:
    """A read-only ``query_only`` connection on one file (never creates it)."""
    conn = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
    conn.execute("PRAGMA query_only = 1")
    conn.row_factory = sqlite3.Row
    return conn


class _Side:
    """One side's files, read with plain SQL."""

    def __init__(self, state_db: Path) -> None:
        self.state_db = Path(state_db)

    def path(self, file: str) -> Path:
        return self.state_db.parent / file

    @contextmanager
    def conn(self, file: str = "state.db") -> Iterator[sqlite3.Connection]:
        with closing(connect_ro(self.path(file))) as conn:
            yield conn

    def table(self, sql: str, args: tuple = (), file: str = "state.db") -> list[sqlite3.Row]:
        with self.conn(file) as conn:
            return conn.execute(sql, args).fetchall()

    def has_table(self, name: str) -> bool:
        return bool(self.table("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)))


class LegacySide(_Side):
    """A legacy store file."""

    @cached_property
    def session_ids(self) -> list[str]:
        """Every session id in rowid order."""
        return [row[0] for row in self.table("SELECT id FROM sessions ORDER BY rowid")]

    @cached_property
    def session_set(self) -> frozenset[str]:
        return frozenset(self.session_ids)


class V2Side(_Side):
    """A directory holding the three sqlite-v2 files."""

    def __init__(self, directory: Path) -> None:
        super().__init__(Path(directory) / "state.db")
        self.directory = Path(directory)

    def session_ids(self) -> list[str]:
        """Every sqlite-v2 session id by start, then id."""
        return [row[0] for row in self.table("SELECT id FROM sessions ORDER BY created_at, id")]

    def announced(self, session_id: str) -> set[tuple[int, str, float]]:
        """``(message id, author, at)`` of every reaction of the session the agent was told about."""
        return {(int(r[0]), r[1], float(r[2])) for r in self.table(
            "SELECT x.message_id, x.author, x.at FROM reactions x JOIN reaction_takes t ON t.reaction_id = x.id"
            " WHERE x.session_id = ?", (session_id,))}

    def segment_ids(self) -> list[tuple[str, list[str]]]:
        """Every session with the legacy session ids it holds: its own id alone (nothing is folded)."""
        return [(sid, [sid]) for sid in self.session_ids()]


def with_seen(metadata: Any, message_id: int, announced: set[tuple[int, str, float]]) -> Any:
    """A sqlite-v2 row's display metadata with ``seen`` on each reaction in ``announced`` (:meth:`V2Side.announced`), as
    the legacy store keeps it: the provider's reads leave it out."""
    listed = metadata.get("reactions") if announced and isinstance(metadata, dict) else None
    if not isinstance(listed, list):
        return metadata
    return {**metadata, "reactions": [
        {**item, "seen": True} if isinstance(item, dict)
        and (message_id, item.get("author"), reaction_epoch(item.get("at"))) in announced else item for item in listed]}


class Api:
    """Both providers' read-only stores, opened on first use and closed with ``stack``."""

    def __init__(self, legacy: Path, v2_state_db: Path, stack: ExitStack) -> None:
        self._legacy, self._v2, self._stack = Path(legacy), Path(v2_state_db), stack
        self._handles: dict[str, Any] = {}

    def _open(self, name: str, backend_type: Any, path: Path) -> Any:
        if name not in self._handles:
            import persistence_assembly

            scope = persistence_assembly.profile_scope(home=path.parent)
            backend = backend_type({scope.hermes_home_key: path}, read_only=True)
            self._stack.callback(backend.close)
            self._handles[name] = backend.open(scope)
        return self._handles[name]

    @property
    def legacy(self) -> Any:
        from persistence.sqlite import SQLiteBackend

        return self._open("legacy", SQLiteBackend, self._legacy)

    @property
    def v2(self) -> Any:
        from persistence.sqlite_v2 import SQLiteV2Backend

        return self._open("v2", SQLiteV2Backend, self._v2)
