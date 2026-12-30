"""The holder adapter of the hosted-room repositories: the two files that hold the hosted-room tables of one store
handle, and the transactions every hosted-room verb runs on them.

``placement='profile'`` is the bound profile's ``state.db``: writes run through the holder's ``write`` (``BEGIN
IMMEDIATE`` behind the busy handler, with the hosted-room patience) and reads through its pooled ``read``, each after
``ensure_profile``. ``placement='shared'`` is the root ``shared-state.db`` of the install the store's folder belongs to:
each write opens the file's connection (WAL, foreign keys, 10 s busy wait) under one lock per file per process and
begins as main's transaction for the same verb begins (``BEGIN IMMEDIATE`` when ``immediate``, else Python's implicit
begin before the first data-changing statement); each read opens a connection that changes neither journal mode nor
schema on a ready file. A read-only store handle refuses every write with ``PermanentStoreError`` before any file is
opened, and reads the shared file ``mode=ro``: a missing file is ``StoreUnavailable``, an unready one is refused. A
read's statements share one snapshot on either file, and every raw connection checks the memory-lock guard
(``io_guard``) as the holder's entry points do; a read-only raw connection never checkpoints on close.

Every verb runs on a :class:`HostedConnection`: rows come back as :class:`HostedRow`, readable by index and by column
name as ``sqlite3.Row`` is, on either file.
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Optional, TypeVar

from hermes_constants import profile_layout_root
from persistence import PermanentStoreError, StoreContention
from persistence.core import io_guard
from persistence.gateway.hosted_rooms import HostedPlacement, RoomProbeUnavailableError
from session_rules.hosted_rooms import _JOURNAL_MODE_LOCK_RETRIES, _system_actor_json, clock
from sqlite_support import open_db, read_only_db_uri

from .. import sql_registry
from ._hosted_schema import (
    HOSTED_PATIENCE_S, LEGACY_IMPORT_TABLE, TABLE_PRESENT, ensure_profile, ensure_shared, shared_ready,
)

__all__ = [
    "ATTACHMENT_DIR_NAME", "HOSTED_PATIENCE_S", "HostedConnection", "HostedFiles", "HostedRow", "open_read_only",
    "probe", "shared_state_path",
]

T = TypeVar("T")

logger = logging.getLogger("gateway.hosted_rooms_legacy_import")

SHARED_STATE_NAME = "shared-state.db"
ATTACHMENT_DIR_NAME = "hosted-room-attachments"
_PROBE_TIMEOUT_S = 0.05


# ------------------------------------------------------------------ rows

class HostedRow:
    """One result row: ``row[i]``, ``row["column"]``, ``row.keys()``, iteration and equality with its values."""

    __slots__ = ("_index", "_values")

    def __init__(self, index: dict[str, int], values: tuple[Any, ...]) -> None:
        self._index = index
        self._values = values

    def __getitem__(self, key: int | str) -> Any:
        if isinstance(key, str):
            return self._values[self._index[key]]
        return self._values[key]

    def keys(self) -> list[str]:
        return list(self._index)

    def __iter__(self) -> Iterator[Any]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, HostedRow):
            return self._values == other._values
        return self._values == other

    def __hash__(self) -> int:
        return hash(self._values)

    def __repr__(self) -> str:
        return f"HostedRow({dict(zip(self._index, self._values))!r})"


class HostedCursor:
    """The cursor ``HostedConnection`` returns: the wrapped cursor's rows as :class:`HostedRow`. The column index is
    built on the first row read, so a statement that returns no row (every write) builds none; ``mappings`` answers
    plain dicts straight from the raw rows for a verb that returns mappings."""

    __slots__ = ("_cur", "_index")

    def __init__(self, cur: Any) -> None:
        self._cur = cur
        self._index: Optional[dict[str, int]] = None

    @property
    def rowcount(self) -> int:
        return self._cur.rowcount

    def _columns(self) -> dict[str, int]:
        if self._index is None:
            description = self._cur.description
            self._index = {column[0]: i for i, column in enumerate(description)} if description else {}
        return self._index

    def fetchone(self) -> Optional[HostedRow]:
        values = self._cur.fetchone()
        return None if values is None else HostedRow(self._columns(), tuple(values))

    def one(self) -> HostedRow:
        """The row of a statement that always returns one (an aggregate, or a row this transaction just wrote)."""
        return HostedRow(self._columns(), tuple(self._cur.fetchone()))

    def fetchall(self) -> list[HostedRow]:
        rows = self._cur.fetchall()
        if not rows:
            return []
        index = self._columns()
        return [HostedRow(index, tuple(values)) for values in rows]

    def mappings(self) -> list[dict[str, Any]]:
        """Every remaining row as a ``{column: value}`` dict, without a :class:`HostedRow` per row."""
        rows = self._cur.fetchall()
        if not rows:
            return []
        names = tuple(self._columns())
        return [dict(zip(names, values)) for values in rows]

    def __iter__(self) -> Iterator[HostedRow]:
        for values in self._cur:
            yield HostedRow(self._columns(), tuple(values))


class HostedConnection:
    """The connection a hosted-room verb runs on: the holder's tracked connection (``state.db``) or a raw connection
    on ``shared-state.db``, both answering :class:`HostedRow` rows."""

    __slots__ = ("_conn", "placement")

    def __init__(self, conn: Any, placement: HostedPlacement) -> None:
        self._conn = conn
        self.placement = placement

    def execute(self, sql: str, params: Any = ()) -> HostedCursor:
        return HostedCursor(self._conn.execute(sql, params))

    def executemany(self, sql: str, seq_of_params: Iterable[Any]) -> HostedCursor:
        return HostedCursor(self._conn.executemany(sql, seq_of_params))


# ------------------------------------------------------------------ files

def shared_state_path(profile_dir: Path) -> Path:
    """The install's root ``shared-state.db`` for ``profile_dir``: beside ``profiles/`` for a named profile, a ``..``
    home included (main d2fb1dd37ff)."""
    return profile_layout_root(Path(profile_dir)) / SHARED_STATE_NAME


_file_locks: dict[str, threading.Lock] = {}
_file_locks_guard = threading.Lock()


def _file_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _file_locks_guard:
        return _file_locks.setdefault(key, threading.Lock())


def _no_checkpoint_on_close(conn: sqlite3.Connection) -> sqlite3.Connection:
    flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)          # Python 3.12+
    if flag is not None:
        conn.setconfig(flag, True)
    return conn


def open_read_only(path: Path, timeout: float) -> sqlite3.Connection:
    """A ``mode=ro`` connection on ``path`` that never checkpoints on close."""
    conn = sqlite3.connect(read_only_db_uri(path), uri=True, timeout=timeout)
    try:
        return _no_checkpoint_on_close(conn)
    except BaseException:
        conn.close()
        raise


def _initialize_shared(conn: sqlite3.Connection, path: Path) -> None:
    """Create the shared file's missing tables, then run main's one-shot pre-isolation import, in one
    ``BEGIN IMMEDIATE`` and only when either is not current."""
    if shared_ready(conn) and _import_settled(conn, path):
        return
    try:
        conn.execute("BEGIN IMMEDIATE")
        ensure_shared(conn)
        _import_legacy_rooms(conn, path)
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def _connect_shared(path: Path) -> sqlite3.Connection:
    """The write connection: WAL, foreign keys, 10 s busy wait, then the shared file's setup when it is not current."""
    io_guard.check_storage_io("write")
    return open_db(path, db_label="shared-state.db (hosted_rooms)", busy_timeout_ms=int(HOSTED_PATIENCE_S * 1000),
                   foreign_keys=True, row_factory=None, wal_lock_retries=_JOURNAL_MODE_LOCK_RETRIES,
                   initialize=lambda conn: _initialize_shared(conn, path))


def _open_reader(path: Path) -> sqlite3.Connection:
    return open_db(path, db_label="shared-state.db", busy_timeout_ms=int(HOSTED_PATIENCE_S * 1000), wal=False,
                   foreign_keys=True, row_factory=None)


def _open_shared_reader(path: Path) -> sqlite3.Connection:
    """The read connection: no journal or schema writes on a ready file; a missing or unready file is set up through
    the write connection first."""
    if not path.is_file():
        _connect_shared(path).close()
    conn = _open_reader(path)
    if not (shared_ready(conn) and _import_settled(conn, path)):
        conn.close()
        _connect_shared(path).close()
        conn = _open_reader(path)
    return conn


def _open_read_only_reader(path: Path, timeout_s: float) -> sqlite3.Connection:
    """The read connection of a read-only handle: ``mode=ro``, so a missing file stays missing; an unready file is
    refused, never set up. ``timeout_s`` is the lock wait."""
    conn = open_read_only(path, timeout_s)
    try:
        if not shared_ready(conn):
            raise PermanentStoreError(
                f"{path} is not set up for this version; a read-only store handle never migrates it")
    except BaseException:
        conn.close()
        raise
    return conn


class HostedFiles:
    """The hosted-room files of one store handle and the write and read transactions on them."""

    def __init__(self, store: Any) -> None:
        self._store = store
        # A read-only handle waits its own read patience (the TUI watcher's 50 ms), else the hosted-room wait
        # (main 696ffe107d5).
        patience = store.read_patience_s if store.read_only else None
        self._read_timeout_s = HOSTED_PATIENCE_S if patience is None else patience

    def path(self, placement: HostedPlacement) -> Path:
        """The database file ``placement`` names; raises ``RuntimeError`` once the store's backend has closed."""
        self._store.require_open()
        if placement == "profile":
            return Path(self._store.store_path)
        if placement == "shared":
            return shared_state_path(Path(self._store.store_path).parent)
        raise ValueError(f"unknown hosted-room placement {placement!r}")

    def attachment_root(self, placement: HostedPlacement) -> Path:
        """The attachment directory beside the file."""
        return self.path(placement).parent / ATTACHMENT_DIR_NAME

    def refuse_read_only(self) -> None:
        """Raise ``PermanentStoreError`` on a read-only handle: hosted-room writes need a writable store."""
        if self._store.read_only:
            raise PermanentStoreError(
                f"hosted-room write refused: the store handle for {self._store.store_path} is read-only")

    def write(self, placement: HostedPlacement, fn: Callable[[HostedConnection], T], *, immediate: bool = True) -> T:
        """Run ``fn(conn)`` in one transaction on the placement's file; commits on success, rolls back on any
        exception. On ``state.db`` it always begins ``BEGIN IMMEDIATE``; on ``shared-state.db`` it first waits up to
        the hosted-room patience for this process's other write to the file, then raises ``StoreContention``."""
        self.refuse_read_only()
        if placement == "profile":
            holder = self._store.holder()
            ensure_profile(holder)
            return holder.write(lambda conn: fn(HostedConnection(conn, "profile")), patience_s=HOSTED_PATIENCE_S)
        path = self.path(placement)
        io_guard.check_storage_io("write")            # before the wait for this process's other write
        lock = _file_lock(path)
        if not lock.acquire(timeout=HOSTED_PATIENCE_S):
            raise StoreContention(f"another write in this process held {path} for {HOSTED_PATIENCE_S:g} s")
        try:
            with closing(_connect_shared(path)) as conn:
                if immediate:
                    conn.execute("BEGIN IMMEDIATE")
                with conn:
                    return fn(HostedConnection(conn, "shared"))
        finally:
            lock.release()

    def read(self, placement: HostedPlacement, fn: Callable[[HostedConnection], T], *, snapshot: bool = True) -> T:
        """Run ``fn(conn)`` on one read snapshot of the placement's file, waiting up to the hosted-room lock wait.
        ``snapshot=False`` is for a verb that runs one statement: on ``state.db`` its pooled reader skips the BEGIN
        and ROLLBACK (one statement reads one commit either way); a shared-file read always runs in one snapshot."""
        if placement == "profile":
            holder = self._store.holder()
            ensure_profile(holder)
            with holder.read(snapshot=snapshot, patience_s=self._read_timeout_s) as conn:
                return fn(HostedConnection(conn, "profile"))
        io_guard.check_storage_io("read")
        path = self.path(placement)
        reader = (_open_read_only_reader(path, self._read_timeout_s) if self._store.read_only
                  else _open_shared_reader(path))
        with closing(reader) as conn:
            conn.execute("BEGIN")
            try:
                return fn(HostedConnection(conn, "shared"))
            finally:
                conn.rollback()


def probe(path: Path, table: str, query: str, params: tuple[Any, ...], unavailable: str) -> bool:
    """Non-blocking existence probe on ``path``: a read-only connection with a 50 ms lock wait that creates, migrates
    and checkpoints nothing; False while the file or ``table`` is absent."""
    if not path.is_file():
        return False
    io_guard.check_storage_io("read")
    try:
        with closing(open_read_only(path, _PROBE_TIMEOUT_S)) as conn:
            return (conn.execute(TABLE_PRESENT, (table,)).fetchone() is not None
                    and conn.execute(query, params).fetchone() is not None)
    except sqlite3.Error as exc:
        raise RoomProbeUnavailableError(unavailable) from exc


# ------------------------------------------------------------------ main's pre-isolation import (shared file only)

_SOURCE_NAME = "state.db"
# Liveness state, never copied: a copied lease names a process that is gone.
_SKIP_TABLES = frozenset({"hosted_room_driver_leases", "hosted_room_router_claims", LEGACY_IMPORT_TABLE})
# Sources this process could not import; retried on the next process start.
_failed_sources: set[Path] = set()
_MARKED = sql_registry.declare(
    "hosted.legacy_import.marked", "admin", f"SELECT 1 FROM {LEGACY_IMPORT_TABLE} WHERE source=?")
_MARK = sql_registry.declare(
    "hosted.legacy_import.mark", "admin",
    f"INSERT OR IGNORE INTO {LEGACY_IMPORT_TABLE} (source, imported_at, rooms) VALUES (?, ?, ?)")
# The value a source from before a column existed takes for it, as main's in-place column migration supplies.
_LEGACY_DEFAULTS = {
    ("hosted_rooms", "authority_gateway_id"): "'legacy'", ("hosted_rooms", "authority_epoch"): "1",
    ("hosted_rooms", "event_bytes"): "0",
    ("hosted_room_events", "actor_json"): "'" + _system_actor_json("legacy").replace("'", "''") + "'"}
_EVENT_BYTES_BACKFILL = """UPDATE hosted_rooms SET event_bytes=COALESCE((SELECT SUM(
    length(CAST(event_id AS BLOB)) + length(CAST(kind AS BLOB)) + length(CAST(actor_json AS BLOB))
    + length(CAST(payload_json AS BLOB))) FROM hosted_room_events
    WHERE hosted_room_events.room_id=hosted_rooms.room_id), 0) WHERE room_id IN ({rooms})"""


def _source_path(db_path: Path) -> Optional[Path]:
    """The pre-isolation store of a ``shared-state.db``: the ``state.db`` beside it."""
    return db_path.with_name(_SOURCE_NAME) if db_path.name == SHARED_STATE_NAME else None


def _import_settled(conn: sqlite3.Connection, db_path: Path) -> bool:
    source = _source_path(db_path)
    if source is None or source in _failed_sources:
        return True
    return (conn.execute(TABLE_PRESENT, (LEGACY_IMPORT_TABLE,)).fetchone() is not None
            and conn.execute(_MARKED, (_SOURCE_NAME,)).fetchone() is not None)


def _columns(conn: sqlite3.Connection, table: str) -> list[str]:
    return [str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")]


def _select_expressions(legacy: sqlite3.Connection, target: sqlite3.Connection, name: str) -> list[tuple[str, str]]:
    """``(target column, source expression)`` for copying ``name``: the columns both have, plus each column the source
    predates that main's column migration fills."""
    source_columns = _columns(legacy, name)
    target_columns = set(_columns(target, name))
    pairs = [(column, column) for column in source_columns if column in target_columns]
    pairs.extend((column, default) for (table, column), default in _LEGACY_DEFAULTS.items()
                 if table == name and column in target_columns and column not in source_columns)
    return pairs


def _copy_legacy_rows(target: sqlite3.Connection, source: Path) -> int:
    """Copy every room the shared file does not have yet, with its child rows, from the pre-isolation ``state.db``;
    returns rooms copied. A room present in both is skipped as a unit; a refused child row aborts the import. The
    statements follow the source's own layout (any version main wrote), so they are built per table."""
    existing = {str(row[0]) for row in target.execute("SELECT room_id FROM hosted_rooms")}
    copied: list[str] = []
    backfill = False
    with closing(open_read_only(source, HOSTED_PATIENCE_S)) as legacy:
        names = [str(row[0]) for row in legacy.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'hosted_room*'")]
        for name in sorted(names, key=lambda name: (name != "hosted_rooms", name)):
            if name in _SKIP_TABLES or name.endswith(("_next", "_migrating")):
                continue
            if not _columns(target, name):
                target.execute(str(legacy.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()[0]))
            pairs = _select_expressions(legacy, target, name)
            if not pairs:
                continue
            columns = [column for column, _ in pairs]
            rows: Iterable[Any] = legacy.execute(f"SELECT {', '.join(expr for _, expr in pairs)} FROM {name}")
            if "room_id" in columns:
                at = columns.index("room_id")
                rows = [row for row in rows if str(row[at]) not in existing]
                verb = "INSERT"
                if name == "hosted_rooms":
                    copied = [str(row[at]) for row in rows]
                    backfill = "event_bytes" not in _columns(legacy, name)
            else:
                verb = "INSERT OR IGNORE"
            target.executemany(
                f"{verb} INTO {name} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", rows)
    if copied and backfill:
        target.execute(_EVENT_BYTES_BACKFILL.format(rooms=", ".join("?" * len(copied))), copied)
    return len(copied)


def _import_legacy_rooms(conn: sqlite3.Connection, db_path: Path) -> None:
    """Copy the pre-isolation rows in once, then record the marker; never fails the open. The copy runs inside the
    caller's setup transaction under its own savepoint, so the copied rows and the marker commit together or not."""
    source = _source_path(db_path)
    if source is None or _import_settled(conn, db_path):
        return
    conn.execute("SAVEPOINT legacy_import")
    try:
        copied = _copy_legacy_rows(conn, source) if source.is_file() else 0
    except (OSError, sqlite3.Error) as exc:
        conn.execute("ROLLBACK TO legacy_import")
        conn.execute("RELEASE legacy_import")
        _failed_sources.add(source)
        logger.warning("hosted rooms: could not import the pre-isolation %s (%s); will retry on the next start",
                       source, exc)
        return
    conn.execute(_MARK, (_SOURCE_NAME, clock(None), copied))
    conn.execute("RELEASE legacy_import")
    if copied:
        logger.info("hosted rooms: imported %d pre-isolation Group Chat(s) from %s", copied, source)
