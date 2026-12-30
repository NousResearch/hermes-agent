"""The files one admin handle is bound to, and the pieces its operations share.

A handle opened on a profile, or on a file named ``state.db``, addresses the store's three files: ``state.db`` and the
``payloads.db`` and ``projections.db`` beside it. A handle opened on any other file name addresses that one file.
Physical probes open each file on its own short-lived ``mode=ro`` connection, which never creates or migrates it;
reads of the record go through a read-only store holder (stamp and generation checked, every statement audited), and
writes through the process's shared writable holder.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any, Iterator

from persistence import PermanentStoreError
from persistence.core import io_guard

from .. import _registry, sql_registry
from .._backend import translated
from .._holder import JOURNAL_SIZE_LIMIT, StoreHolder, _uri, create_owner_only

__all__ = [
    "COPY_ORDER", "COUNT_MESSAGES", "COUNT_SESSIONS", "PAYLOADS_DB", "PROJECTIONS_DB", "STATE_DB", "AdminTarget",
    "read_only", "store_files", "unsupported", "writer",
]

STATE_DB = "state.db"
PAYLOADS_DB = "payloads.db"
PROJECTIONS_DB = "projections.db"
# The order a live store is copied in: the derived projections first (a copy behind the record only lags its jobs),
# then the record, then payloads (written before the rows that name them, so a later copy holds every body the
# record's copy names).
COPY_ORDER = (PROJECTIONS_DB, STATE_DB, PAYLOADS_DB)
# The order a store is checked in: the record first, its complaint wins.
CHECK_ORDER = (STATE_DB, PAYLOADS_DB, PROJECTIONS_DB)


COUNT_SESSIONS = sql_registry.declare(
    "admin.count.sessions", "admin", "SELECT COUNT(*) FROM sessions",
    reason="admin: one count over every session row, off the turn path", expect="SCAN sessions")
COUNT_MESSAGES = sql_registry.declare(
    "admin.count.messages", "admin", "SELECT COUNT(*) FROM messages WHERE kind = 'message'",
    reason="admin: one count over the log, off the turn path", expect="SCAN messages")


def unsupported(verb: str, reason: str) -> PermanentStoreError:
    """The refusal of a physical admin verb that has no meaning on a sqlite-v2 store."""
    return PermanentStoreError(f"physical_admin.{verb} is unsupported by sqlite-v2: {reason}")


def store_files(db_path: Path) -> dict[str, Path]:
    """Each file of the store ``db_path`` names, record first; only ``db_path`` itself (as ``state.db``) for a file
    with another name."""
    if db_path.name != STATE_DB:
        return {STATE_DB: db_path}
    return {name: db_path.with_name(name) for name in CHECK_ORDER}


@contextmanager
def read_only(path: Path, *, timeout: float = 1.0) -> Iterator[sqlite3.Connection]:
    """One ``mode=ro`` connection on ``path``, closed on exit; it never creates or migrates the file."""
    io_guard.check_storage_io("read")
    with closing(sqlite3.connect(_uri(Path(path)), uri=True, timeout=timeout, isolation_level=None)) as conn:
        yield conn


@contextmanager
def writer(path: Path, *, timeout: float = 1.0) -> Iterator[sqlite3.Connection]:
    """One autocommit connection that may write ``path`` (created owner-only when absent), with the writers' WAL size
    limit, closed on exit."""
    io_guard.check_storage_io("write")
    create_owner_only(path)
    with closing(sqlite3.connect(str(path), timeout=timeout, isolation_level=None)) as conn:
        conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}").fetchone()
        yield conn


class AdminTarget:
    """One store (or one database file), read only unless ``read_only`` is False."""

    def __init__(self, db_path: Path, *, read_only: bool = True) -> None:
        self.db_path = Path(db_path)
        self.read_only = read_only

    @property
    def files(self) -> dict[str, Path]:
        return store_files(self.db_path)

    def existing(self) -> dict[str, Path]:
        """The files of the store that exist on disk."""
        return {name: path for name, path in self.files.items() if path.exists()}

    def _require_writable(self, operation: str) -> None:
        if self.read_only:
            raise PermanentStoreError(f"{operation} needs a writable store admin for {self.db_path}")

    def _absent(self) -> bool:
        """No record to read: every read of a missing (or empty) ``state.db`` answers empty without opening it."""
        try:
            return self.db_path.stat().st_size == 0
        except FileNotFoundError:
            return True

    def _create_projections(self) -> None:
        """Create the store's missing ``projections.db``, empty, for the jobs to refill: a command that only reads needs
        all three files. When the store refuses, no blank file is left in its place."""
        try:
            StoreHolder(self.db_path).close()
        except (sqlite3.Error, OSError):                  # OSError: a planted link, or a mode that cannot be set
            path = self.files[PROJECTIONS_DB]
            for suffix in ("", "-journal", "-wal", "-shm"):
                path.with_name(path.name + suffix).unlink(missing_ok=True)
            raise

    @contextmanager
    def _reader(self) -> Iterator[Any]:
        """One snapshot read of the store on a read-only holder (stamps and the store generation checked), closed on
        exit; failures surface as the contract's typed store errors."""
        with translated():
            holder = StoreHolder(self.db_path, read_only=True)
            try:
                with holder.read(snapshot=True) as conn:
                    yield conn
            finally:
                holder.close()

    @contextmanager
    def _writer(self, operation: str) -> Iterator[StoreHolder]:
        """The registry's writable holder for the store, shared with every other writer in this process for the
        block; its write transactions raise the contract's typed store errors."""
        self._require_writable(operation)
        with translated():
            holder = _registry.acquire(self.db_path)
        try:
            with translated():
                yield holder
        finally:
            _registry.release(holder)
