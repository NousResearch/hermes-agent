"""The sqlite-v2 store holder: one profile's three files and the connections a process keeps on them.

Files: ``state.db`` (the record, ``synchronous=FULL``),
``projections.db`` (derived, ``NORMAL``) and ``payloads.db`` (bodies by hash, ``FULL``), side by side in the profile
home. A writable holder gives missing files their schema (``_ddl.initialize``) on their own writer connections and keeps one writer connection per
file behind one in-process lock per file; every holder keeps a small pool of read connections, each opening
``state.db`` read-only and ATTACHing ``projections.db`` as ``pj`` and ``payloads.db`` as ``pl``, so a cross-file read is
one statement.

Writes: ``write_txn`` takes the file's in-process lock, then ``BEGIN IMMEDIATE`` behind the 50 ms-capped
sleep-and-retry busy handler: each attempt's ``busy_timeout`` is
the smaller of 50 ms and the remaining patience scaled by the measured sleep inflation, and lock errors are retried with
jitter until the call's patience (60 s transcript writes, 20 s other record writes, 0.5 s activity stamps). There is no
OS-level fairness lock and no explicit checkpoint under the writer lock; SQLite's post-commit autocheckpoint stays as a
safety net at 16,384 pages. ``Checkpointer`` is the job runner's off-path checkpoint and WAL-size guard.

Reads never hold a transaction across an ``await``: ``read`` lends a pooled connection for one block and takes it back.

Every read entry point calls ``io_guard.check_storage_io("read")`` and every write entry point
``check_storage_io("write")``. A read lends its raw pooled connection (``_ReadConnection``); a write transaction lends
the file's writer connection itself (``_WriteConnection``, a ``_LentConnection`` for the block), so no wrapper object
stands between a repository statement and SQLite. Nothing here observes or counts statements: the tests' counting
factory installs itself through the one seam ``_lend_factory``, which production never sets.

A writable holder fences itself (sticky) when a file is replaced under it or a file's WAL generation it wrote is gone
(the deleted-WAL generation rule, for all three files): every later write raises. A write stats the written file and its
WAL once BEGIN holds the lock, all three files before COMMIT and the written one after it (10 ``os.stat`` calls).
"""

from __future__ import annotations

import errno
import logging
import os
import random
import secrets
import sqlite3
import stat
import struct
import sys
import threading
import time
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Sequence, TypeVar
from urllib.parse import quote

from persistence.core import io_guard
from storage_errors import classify_persistence_error, is_sqlite_lock_error

from . import _ddl
from ._usage_buffer import BatchToken, UsageBuffer

__all__ = [
    "ACTIVITY_WRITE_PATIENCE_S", "FILE_KEYS", "TRANSCRIPT_WRITE_PATIENCE_S", "WRITE_PATIENCE_S", "Checkpointer",
    "DriftError", "StoreFileReplacedError", "StoreHolder", "WalGenerationLostError", "add_connection_hook",
    "new_ulid", "register_close_hook", "register_open_hook", "remove_connection_hook", "siblings_hold_data",
    "storage_corrupt",
]

logger = logging.getLogger("hermes_state")

TRANSCRIPT_WRITE_PATIENCE_S = 60.0
WRITE_PATIENCE_S = 20.0
ACTIVITY_WRITE_PATIENCE_S = 0.5
READ_PATIENCE_S = 5.0

BUSY_CAP_MS = 50            # busy_fix: no single SQLite busy wait longer than this
FAST_JITTER = (0.020, 0.150)
SLOW_AFTER_S = 2.0
SLOW_JITTER = (0.250, 1.000)
SAFETY = 1.5                # margin on the inflation estimate when sizing a wait against the remaining patience
CONNECT_TIMEOUT_S = 1.0
READ_POOL_MAX = 8
CLOSE_WAIT_S = TRANSCRIPT_WRITE_PATIENCE_S   # how long close waits for a write in flight before leaving it be

WRITER_CACHE_KIB = 65536
JOURNAL_SIZE_LIMIT = 67108864
WAL_AUTOCHECKPOINT_PAGES = 16384
#: Page cache per schema of each pooled reader (KiB). Together 64 MiB a reader, so the pool never caches more than
#: ``READ_POOL_MAX * 64 MiB``; no schema stays on SQLite's 2 MiB default.
READER_CACHE_KIB: dict[str, int] = {"main": 28672, "pj": 32768, "pl": 4096}
READER_CACHE_CEILING_KIB = 65536

PASSIVE_AT_BYTES = 4 * 1024 * 1024
RESTART_AT_BYTES = 16 * 1024 * 1024
RESTART_WAIT_MS = 20
WAL_GUARD_BYTES = 256 * 1024 * 1024
WAL_GUARD_SECONDS = 60.0

#: The holder's file keys and the file each names.
FILE_KEYS: dict[str, str] = {"state": "state.db", "projections": "projections.db", "payloads": "payloads.db"}
_SYNC = {"state": "FULL", "projections": "NORMAL", "payloads": "FULL"}
_DARWIN = sys.platform == "darwin"


class StoreFileReplacedError(sqlite3.DatabaseError):
    """A store file was replaced under this holder (restore, copy, move); the holder writes no more."""


class WalGenerationLostError(sqlite3.DatabaseError):
    """The WAL generation this holder wrote is gone from a store file; writing on would split the log."""


class DriftError(sqlite3.DatabaseError):
    """A read-only open with the drift probe found a declared table missing."""


# ------------------------------------------------------------------ process-wide hooks

_hooks_lock = threading.Lock()
_connection_hooks: list[Callable[[sqlite3.Connection], None]] = []
_open_hooks: list[Callable[[StoreHolder], None]] = []
_close_hooks: list[Callable[[StoreHolder], None]] = []

#: The one test seam, never set in production: when set, ``write_txn`` lends ``_lend_factory(conn, holder, file,
#: after)`` instead of the writer connection, and ``read`` lends ``_lend_factory(conn, holder, "read", None)`` instead
#: of the pooled reader (a factory returning ``conn`` lends it as is). The tests' statement counting lives there.
_lend_factory: Optional[
    Callable[[sqlite3.Connection, StoreHolder, str, Optional[list[Callable[[], None]]]], Any]] = None


def add_connection_hook(fn: Callable[[sqlite3.Connection], None]) -> None:
    """Call ``fn(conn)`` on every raw connection a holder opens from now on (diagnostics: a trace callback)."""
    with _hooks_lock:
        _connection_hooks.append(fn)


def remove_connection_hook(fn: Callable[[sqlite3.Connection], None]) -> None:
    with _hooks_lock:
        if fn in _connection_hooks:
            _connection_hooks.remove(fn)


def register_open_hook(fn: Callable[[StoreHolder], None]) -> None:
    """Call ``fn(holder)`` once each writable holder has opened (the background runner's start, extension tables).
    A failing hook is logged and never fails the open."""
    with _hooks_lock:
        if fn not in _open_hooks:
            _open_hooks.append(fn)


def register_close_hook(fn: Callable[[StoreHolder], None]) -> None:
    """Call ``fn(holder)`` when a writable holder starts closing, before its connections close."""
    with _hooks_lock:
        if fn not in _close_hooks:
            _close_hooks.append(fn)


# ------------------------------------------------------------------ corruption latch (process-wide, per store)

_corrupt_lock = threading.Lock()
_corrupt: set[str] = set()


def _key(path: Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(path)


def storage_corrupt(path: Path) -> bool:
    """Whether a holder in this process saw structural damage in the store whose ``state.db`` is ``path``."""
    with _corrupt_lock:
        return _key(path) in _corrupt


def _is_corruption(exc: BaseException) -> bool:
    """Whether ``exc`` reports structural damage of a store file."""
    return isinstance(exc, sqlite3.DatabaseError) and classify_persistence_error(exc) == "corrupt"


_FILE_TAG = "sqlite_v2_file"
_ORIGIN = "sqlite_v2_origin"


@contextmanager
def _blame(key: str) -> Iterator[None]:
    """Tag a SQLite error raised in the block with the store file (``FILE_KEYS`` key) it came from; an inner tag wins."""
    try:
        yield
    except sqlite3.DatabaseError as exc:
        if getattr(exc, _FILE_TAG, None) is None:
            setattr(exc, _FILE_TAG, key)
        raise


def _mark_origin(exc: sqlite3.DatabaseError, path: Path, file: str) -> None:
    """Record on ``exc`` the store (``state.db`` path) whose connection raised it and, for a single-file writer
    connection, its file. The first mark wins."""
    if getattr(exc, _ORIGIN, None) is None:
        setattr(exc, _ORIGIN, _key(path))
        if file in FILE_KEYS and getattr(exc, _FILE_TAG, None) is None:
            setattr(exc, _FILE_TAG, file)


@contextmanager
def _raised_on(path: Path, file: str) -> Iterator[None]:
    """``_mark_origin`` for a statement the holder runs on its own connection."""
    try:
        yield
    except sqlite3.DatabaseError as exc:
        _mark_origin(exc, path, file)
        raise


def _check(file: Path, sql: str) -> Optional[bool]:
    """Run ``sql`` (one row answering ``'ok'`` when sound) on ``file`` read-only: True on ``'ok'``, False on structural
    damage, None when the file cannot answer (absent, locked, unreadable). Never raises."""
    if not file.exists():
        return None
    try:
        conn = sqlite3.connect(_uri(file), uri=True, timeout=CONNECT_TIMEOUT_S, isolation_level=None)
        try:
            return conn.execute(sql).fetchone()[0] == "ok"
        finally:
            conn.close()
    except sqlite3.DatabaseError as exc:
        if _is_corruption(exc):
            return False
    except Exception:  # health: allow BLE001 -- placing damage is best effort; an unreadable file is not damage
        logger.debug("sqlite-v2 damage placement could not read %s", file, exc_info=True)
    return None


_SCHEMA_CHECK = "SELECT 'ok' FROM (SELECT COUNT(*) FROM sqlite_master)"
_PLACED = "sqlite_v2_placed"          # (store key, file) the first handler to place an error records on it


def _damaged_file(path: Path) -> Optional[str]:
    """The first file of the store whose ``state.db`` is ``path`` whose schema cannot be read, state.db first; None
    when every schema reads (page damage below the schema is never placed). Never raises."""
    for key in ("state", "payloads", "projections"):
        if _check(path if key == "state" else path.parent / FILE_KEYS[key], _SCHEMA_CHECK) is False:
            return key
    return None


def _latch_if_corrupt(path: Path, exc: BaseException) -> None:
    """Latch the store whose ``state.db`` is ``path`` when ``exc`` is structural damage of state.db or payloads.db.
    Damage of projections.db never latches: it is rebuildable, so restoring or rebuilding it recovers at once. An
    error another store's connection raised is left to that store's handler. The file is the error's tag (``_blame``
    or a writer connection's file), else the one whose schema read fails; an error neither places stays a corruption
    error without latching. A placement is recorded on the error, so an outer handler (a ``write_txn`` around a
    failed ``read``, of this store or another) reuses it instead of charging its own store or file."""
    if not _is_corruption(exc):
        return
    key = _key(path)
    placed = getattr(exc, _PLACED, None)
    if placed is None:
        if getattr(exc, _ORIGIN, key) != key:
            return
        file = getattr(exc, _FILE_TAG, None) or _damaged_file(path)
        if file is None:
            return
        placed = (key, file)
        setattr(exc, _PLACED, placed)
    if placed[0] != key or placed[1] not in ("state", "payloads") or storage_corrupt(path):
        return
    with _corrupt_lock:
        _corrupt.add(key)


# ------------------------------------------------------------------ helpers

_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def new_ulid(now: Optional[float] = None) -> str:
    """A 26-character Crockford base32 ULID (48-bit millisecond time, 80 random bits)."""
    ms = int((time.time() if now is None else now) * 1000) & ((1 << 48) - 1)
    value = (ms << 80) | secrets.randbits(80)
    return "".join(_CROCKFORD[(value >> (5 * i)) & 31] for i in range(25, -1, -1))


def _identity(path: Path | str) -> Optional[tuple[int, int]]:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_dev, st.st_ino)


_INFLATION = {"r": 1.0, "calibrated": False}
_inflation_lock = threading.Lock()


def _inflation() -> float:
    """Wall time over requested time for short sleeps (timer coalescing inflates them), measured once per process and
    raised by any busy wait that overshot; the busy handler sizes each wait against the remaining patience with it."""
    if not _INFLATION["calibrated"]:
        with _inflation_lock:
            if not _INFLATION["calibrated"]:
                start = time.perf_counter()
                for _ in range(5):
                    time.sleep(0.001)
                _INFLATION["r"] = max(1.0, min(20.0, (time.perf_counter() - start) / 0.005))
                _INFLATION["calibrated"] = True
    return _INFLATION["r"]


def _no_checkpoint_on_close(conn: sqlite3.Connection) -> None:
    flag = getattr(sqlite3, "SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE", None)
    if flag is not None:
        conn.setconfig(flag, True)


def _uri(path: Path) -> str:
    return f"file:{quote(str(path))}?mode=ro"


def create_owner_only(path: Path) -> None:
    """Create a missing database file blank and owner-only, before SQLite would create it with the umask's mode (its
    ``-wal`` and ``-shm`` take the file's mode). An existing file is never opened: closing a second descriptor would
    drop this process's locks on it. A file that cannot be created is left to SQLite, which raises its own error."""
    with suppress(OSError):
        # The resolved path: O_EXCL refuses a link, and SQLite creates the file a dangling link names.
        os.close(os.open(os.path.realpath(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))


def _planted(path: Path) -> OSError:
    return OSError(errno.ELOOP, os.strerror(errno.ELOOP), str(path))


def refuse_planted_link(path: Path) -> None:
    """Raise ``ELOOP`` when the database file ``path`` is a link other than the operator's own, as the current store
    does: this user owns the link and the existing file it names. SQLite would create a store wherever a dangling link
    points (an unmounted volume), and a link or target of another user is planted."""
    if os.name == "nt":
        return
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISLNK(st.st_mode):
        return
    try:
        target = os.stat(path)
    except OSError:
        raise _planted(path) from None
    if not st.st_uid == target.st_uid == os.geteuid():
        raise _planted(path)


def _refuse_planted_links(path: Path) -> None:
    """``refuse_planted_link`` for a database file, and ``ELOOP`` for any link at its ``-wal`` or ``-shm``."""
    if os.name == "nt":
        return
    refuse_planted_link(path)
    for suffix in ("-wal", "-shm"):
        sidecar = Path(f"{path}{suffix}")
        if sidecar.is_symlink():
            raise _planted(sidecar)


def _chmod_no_follow(path: Path, mode: int) -> None:
    """Set the mode of the regular file ``path``, never of the target of a link swapped in after the check, and without
    a descriptor whose close would drop this process's locks: Linux pins the inode with ``O_PATH`` (which holds no
    locks), other systems use the no-follow chmod."""
    if not hasattr(os, "O_PATH"):
        os.chmod(path, mode, follow_symlinks=False)
        return
    fd = os.open(path, os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        st_mode = os.fstat(fd).st_mode
        if stat.S_ISLNK(st_mode):
            raise _planted(path)
        if stat.S_ISREG(st_mode):
            try:
                os.chmod(f"/proc/self/fd/{fd}", mode)
            except FileNotFoundError:                          # no /proc: a chmod by name could follow a swapped link
                logger.debug("sqlite-v2: /proc unavailable; not tightening %s", path)
    finally:
        os.close(fd)


def _tighten(path: Path) -> None:
    """Make an existing database file and its ``-wal`` and ``-shm`` owner-only, as the current store's writable open
    does, refusing planted links. The target of the operator's own link keeps the mode its owner gave it."""
    if os.name == "nt":
        return
    _refuse_planted_links(path)
    for file in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
        with suppress(FileNotFoundError):                      # absent, or a sidecar a peer's last close removed
            if stat.S_ISREG(os.lstat(file).st_mode):
                _chmod_no_follow(file, 0o600)


def _run_hooks(hooks: Sequence[Callable[..., None]], *args: Any) -> None:
    for fn in hooks:
        try:
            fn(*args)
        except Exception:  # health: allow BLE001 -- a hook must never fail the holder's lifecycle
            logger.exception("sqlite-v2 holder hook %r failed", fn)


def siblings_hold_data(paths: dict[str, Path]) -> bool:
    """Whether payloads.db or projections.db at ``paths`` holds anything a bootstrap interrupted before state.db
    cannot have written (``_ddl.holds_data``). A drifted sibling (a declared table or column missing), or a damaged
    projections.db (rebuildable, so its damage never latches), counts as holding data. Any other error raises, tagged
    with its file: a lock, a file that cannot be opened or read, a corrupt payloads.db."""
    io_guard.check_storage_io("read")
    for key in ("payloads", "projections"):
        path = paths[key]
        if not path.exists() or path.stat().st_size == 0:
            continue
        try:
            with _blame(key):
                conn = sqlite3.connect(_uri(path), uri=True, timeout=CONNECT_TIMEOUT_S, isolation_level=None)
                try:
                    if not _ddl.is_blank(conn) and _ddl.holds_data(conn, FILE_KEYS[key]):
                        return True
                finally:
                    conn.close()
        except sqlite3.DatabaseError as exc:
            drifted = getattr(exc, "sqlite_errorcode", None) == sqlite3.SQLITE_ERROR
            if drifted or (key == "projections" and _is_corruption(exc)):
                return True                     # never an interrupted bootstrap's file
            raise
    return False


# ------------------------------------------------------------------ the repository-facing connections

class _Refused:
    """A connection or cursor attribute a lender's caller may not reach: reading it raises ``AttributeError``, as if
    the attribute were absent (the holder alone ends a transaction or closes a connection)."""

    __slots__ = ("_name",)

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = name

    def __get__(self, obj: object, owner: Optional[type] = None) -> Any:
        raise AttributeError(f"{(owner or type(obj)).__name__!r} object has no attribute {self._name!r}")

    def __set__(self, obj: object, value: Any) -> None:  # a data descriptor: an instance attribute cannot shadow it
        raise AttributeError(f"{type(obj).__name__!r} object attribute {self._name!r} is read-only")

    def __delete__(self, obj: object) -> None:
        raise AttributeError(f"{type(obj).__name__!r} object attribute {self._name!r} is read-only")


_Conn = TypeVar("_Conn", bound=sqlite3.Connection)

_close = sqlite3.Connection.close                      # the holder closes its writers with SQLite's own method
_cursor = sqlite3.Connection.cursor
_execute = sqlite3.Cursor.execute
_executemany = sqlite3.Cursor.executemany
_owner = sqlite3.Cursor.connection                     # SQLite's own getter, read on the error path only


class _LentCursor(sqlite3.Cursor):
    """The cursor a lent write connection returns: SQLite's own, except that a row fetch that raises marks the error
    with the connection's store and file (``_mark_origin``), as ``execute`` does, so an error a step raises after
    ``execute`` returned is charged to the right store. A cursor consumed by another store's ``executemany`` marks its
    own store first. It runs no statement itself (``execute``, ``executemany``, ``executescript`` and ``connection``
    are refused): every statement goes through the connection."""

    execute = _Refused()
    executemany = _Refused()
    executescript = _Refused()
    connection = _Refused()

    def _mark(self, exc: sqlite3.DatabaseError) -> None:
        conn: Any = _owner.__get__(self)               # the ``_WriteConnection`` that made this cursor
        _mark_origin(exc, conn._holder.db_path, conn.file)

    def fetchone(self) -> Any:
        try:
            return sqlite3.Cursor.fetchone(self)
        except sqlite3.DatabaseError as exc:
            self._mark(exc)
            raise

    def fetchmany(self, *args: Any, **kwargs: Any) -> list[Any]:
        try:
            return sqlite3.Cursor.fetchmany(self, *args, **kwargs)
        except sqlite3.DatabaseError as exc:
            self._mark(exc)
            raise

    def fetchall(self) -> list[Any]:
        try:
            return sqlite3.Cursor.fetchall(self)
        except sqlite3.DatabaseError as exc:
            self._mark(exc)
            raise

    def __next__(self) -> Any:
        try:
            return sqlite3.Cursor.__next__(self)
        except sqlite3.DatabaseError as exc:
            self._mark(exc)
            raise


class _WriteConnection(sqlite3.Connection):
    """A writer connection: one store file's (``file``, its ``FILE_KEYS`` key) of one holder (``_holder``). The holder
    runs its own statements on it as it is; ``write_txn`` lends it to a block as a ``_LentConnection`` and takes it
    back when the block ends. Like ``_ReadConnection`` it answers ``_conn`` with itself. ``after_commit`` queues onto
    the transaction it was last lent to. ``commit``, ``rollback``, ``close`` and ``executescript`` are refused, lent or
    not, so a connection kept past its block cannot end a later transaction: the holder ends transactions with
    statements and closes the connection with ``sqlite3.Connection.close``."""

    commit = _Refused()
    rollback = _Refused()
    close = _Refused()
    executescript = _Refused()

    file: str
    _holder: StoreHolder
    _after: Optional[list[Callable[[], None]]] = None

    @property
    def _conn(self) -> sqlite3.Connection:
        """The SQLite handle, the name a read's connection gives it too (a progress handler, ``set_trace_callback``)."""
        return self

    def after_commit(self, fn: Callable[[], None]) -> None:
        """Run ``fn`` after this write transaction commits (never after a rollback), outside the writer lock."""
        if self._after is None:
            raise RuntimeError("after_commit is only available inside a write transaction")
        self._after.append(fn)


class _LentConnection(_WriteConnection):
    """A writer connection while ``write_txn`` lends it (its class for the block only). ``execute``/``executemany`` are
    SQLite's own on a ``_LentCursor``, marking a SQLite error they raise with the store and file
    (``_mark_origin``)."""

    def execute(self, sql: str, params: Any = ()) -> _LentCursor:
        try:
            return _execute(_cursor(self, _LentCursor), sql, params)
        except sqlite3.DatabaseError as exc:
            _mark_origin(exc, self._holder.db_path, self.file)
            raise

    def executemany(self, sql: str, seq_of_params: Any) -> _LentCursor:
        if type(seq_of_params) not in (list, tuple):
            seq_of_params = _feed(seq_of_params)
        try:
            return _executemany(_cursor(self, _LentCursor), sql, seq_of_params)
        except sqlite3.DatabaseError as exc:
            if not getattr(exc, _FED, False):
                _mark_origin(exc, self._holder.db_path, self.file)
            raise


_FED = "sqlite_v2_fed"


def _feed(rows: Any) -> Iterator[Any]:
    """``rows`` for ``executemany``, flagging a SQLite error raised while iterating them: it came from whatever
    produced the rows (another connection's cursor, maybe another store's), never from the connection running the
    statement, so that connection must not claim it with ``_mark_origin``."""
    try:
        yield from rows
    except sqlite3.DatabaseError as exc:
        setattr(exc, _FED, True)
        raise


class _ReadConnection(sqlite3.Connection):
    """A pooled read connection. ``read`` lends it as is (no wrapper on the hot path): ``execute``/``executemany``
    and their cursors are SQLite's own, ``file`` and ``after_commit`` answer as a writer connection's do, and the
    lease marks a SQLite error's origin when the block exits."""

    file = "read"

    @property
    def _conn(self) -> sqlite3.Connection:
        """The SQLite handle, under the name a writer connection gives it too, so code reaching for the handle (a
        progress handler, ``set_trace_callback``) finds it whichever connection it was lent."""
        return self

    def after_commit(self, fn: Callable[[], None]) -> None:
        raise RuntimeError("after_commit is only available inside a write transaction")


class _ReadLease:
    """The context manager ``StoreHolder.read`` returns: checks a reader out on enter, rolls back and checks it in on
    exit. It lends the raw ``_ReadConnection`` (or what the tests' ``_lend_factory`` makes of it, when installed). On
    the raw path no wrapper marks a failing statement,
    so the lease marks a SQLite error leaving the block with this store as its origin (the first mark wins); a reader
    has no single file, so placing the damage is left to ``_latch_if_corrupt``'s schema reads."""

    __slots__ = ("_conn", "_holder", "_patience_s", "_raw", "_snapshot")

    def __init__(self, holder: StoreHolder, snapshot: bool, patience_s: float) -> None:
        self._holder = holder
        self._snapshot = snapshot
        self._patience_s = patience_s
        self._conn: Any = None
        self._raw = False

    def __enter__(self) -> Any:
        holder = self._holder
        if holder._closed:
            raise RuntimeError("sqlite-v2 store used after close")
        io_guard.check_storage_io("read")
        try:
            conn = holder._checkout(self._patience_s)
        except BaseException as exc:
            _latch_if_corrupt(holder.db_path, exc)             # a new reader opens every file
            raise
        self._conn = conn
        if self._snapshot:
            try:
                with _raised_on(holder.db_path, "read"):
                    conn.execute("BEGIN")
            except BaseException as exc:
                self.__exit__(type(exc), exc, exc.__traceback__)
                raise
        factory = _lend_factory
        if factory is not None:
            lent = factory(conn, holder, "read", None)
            if lent is not conn:
                return lent
        self._raw = True
        return conn

    def __exit__(self, exc_type: object, exc: Optional[BaseException], tb: object) -> bool:
        holder, conn = self._holder, self._conn
        self._conn = None
        healthy = True
        try:
            if exc is not None:
                healthy = not isinstance(exc, sqlite3.DatabaseError) or isinstance(exc, sqlite3.IntegrityError)
                if self._raw and isinstance(exc, sqlite3.DatabaseError):
                    _mark_origin(exc, holder.db_path, "read")
                _latch_if_corrupt(holder.db_path, exc)
        finally:
            if conn.in_transaction:
                try:
                    conn.execute("ROLLBACK")
                except sqlite3.Error:
                    healthy = False
            holder._checkin(conn, healthy)
        return False


# ------------------------------------------------------------------ the holder

class StoreHolder:
    """One profile's sqlite-v2 store in this process (see the module docstring). ``db_path`` is the ``state.db`` path;
    its siblings sit beside it."""

    def __init__(self, db_path: str | Path, *, read_only: bool = False, read_patience_s: Optional[float] = None,
                 check_drift: bool = False) -> None:
        self.db_path = Path(db_path)
        self.directory = self.db_path.parent
        self.paths: dict[str, Path] = {key: self.directory / name for key, name in FILE_KEYS.items()}
        self.paths["state"] = self.db_path
        # The generation fence's stat targets, as strings so each check is a bare os.stat: (key, file, its WAL).
        self._fence_all = tuple((key, str(path), str(path) + "-wal") for key, path in self.paths.items())
        self._fence_one = {entry[0]: (entry,) for entry in self._fence_all}
        self.read_only = read_only
        self.read_patience_s = READ_PATIENCE_S if read_patience_s is None else max(0.0, float(read_patience_s))
        self.usage_buffer = UsageBuffer()
        self._shared_registry_owned = False
        self._closed_by_close_all = False
        self._closed = False
        self._state_lock = threading.Lock()
        self._locks = {key: threading.Lock() for key in FILE_KEYS}
        self._writers: dict[str, _WriteConnection] = {}
        self._busy_ms: dict[str, int] = {}
        self._identity: dict[str, Optional[tuple[int, int]]] = {}
        self.store_id: Optional[str] = None
        self._wal_identity: dict[str, Optional[tuple[int, int]]] = {}
        self._replaced = False
        self._wal_lost = False
        self._pool_lock = threading.Lock()
        self._pool_free = threading.Condition(self._pool_lock)
        self._lent = 0                       # readers checked out now (at most READ_POOL_MAX)
        self._pool_waiters = 0
        self._idle: list[sqlite3.Connection] = []
        self._readers: set[sqlite3.Connection] = set()
        self._checkpointer: Optional[Checkpointer] = None
        io_guard.check_storage_io("read" if read_only else "write")
        try:
            if read_only:
                self._open_read_only(check_drift)
            else:
                self._open_writable()
        except BaseException as exc:
            _latch_if_corrupt(self.db_path, exc)
            self._close_connections()
            raise
        if not read_only:
            _run_hooks(tuple(_open_hooks), self)

    # ---------------- open

    def _hooked(self, conn: _Conn) -> _Conn:
        for fn in tuple(_connection_hooks):
            fn(conn)
        return conn

    def _inspect(self, key: str) -> tuple[bool, Optional[str]]:
        """Whether ``key``'s file is initialized, and the store id it records (state.db and projections.db). A file
        of another kind raises ``StoreKindMismatch``; an absent or blank file is not initialized."""
        path = self.paths[key]
        if not path.exists() or path.stat().st_size == 0:
            return False, None
        # A create killed part way leaves a rollback journal, which SQLite can only roll back on a read-write open.
        uri = _uri(path).replace("?mode=ro", "?mode=rw") if os.path.exists(f"{path}-journal") else _uri(path)
        with _blame(key):
            conn = sqlite3.connect(uri, uri=True, timeout=CONNECT_TIMEOUT_S, isolation_level=None)
            try:
                if _ddl.is_blank(conn):
                    return False, None
                _ddl.check_stamp(conn, FILE_KEYS[key])
                table = {"state": "store", "projections": "projection_state"}.get(key)
                if table is None:
                    return True, None
                row = conn.execute(f"SELECT store_id FROM {table} WHERE singleton = 1").fetchone()
                return True, row[0] if row else None
            finally:
                conn.close()

    def _open_writable(self) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        for path in self.paths.values():
            _refuse_planted_links(path)                        # before SQLite follows one
        state_ready, state_id = self._inspect("state")
        payloads_ready, _ = self._inspect("payloads")
        try:
            projections_ready, projections_id = self._inspect("projections")
        except sqlite3.DatabaseError as exc:
            # With state.db intact the damage raises unlatched; without it, it is the lost-state refusal below.
            if state_ready or is_sqlite_lock_error(exc) or isinstance(exc, _ddl.StoreKindMismatch):
                raise
            projections_ready, projections_id = True, None
        if state_ready and not payloads_ready:
            raise _ddl.StoreFileMissing(
                f"{self.paths['payloads']} is missing from an existing store; the bodies it held cannot be rebuilt, "
                "so the store refuses to open with an empty one (restore the file from a backup)")
        if not state_ready and siblings_hold_data(self.paths):
            state_ready, state_id = self._inspect("state")     # a peer's bootstrap may have finished meanwhile
            if not state_ready:
                raise _ddl.StoreFileMissing(
                    f"{self.paths['state']} is missing from a store whose other files hold data; the store refuses to "
                    "open with an empty record (restore state.db from a backup, or move the other files aside to start "
                    "anew)")
        if not state_ready:
            _ddl.refuse_unsafe_wal(self.db_path)               # before any file is created
        if state_ready and projections_ready and projections_id != state_id:
            raise _ddl.StoreKindMismatch(
                f"{self.paths['projections']} belongs to store {projections_id}, not {state_id}; move it aside so it "
                "is rebuilt")
        # A bootstrap interrupted before state.db keeps the identity its projections.db already carries.
        store_id = state_id or projections_id or new_ulid()
        now = time.time()
        generation = secrets.token_hex(16)
        start = time.monotonic()
        deadline = start + WRITE_PATIENCE_S
        def _retry_locked(fn: Callable[[], Any]) -> Any:
            while True:
                try:
                    return fn()
                except sqlite3.OperationalError as exc:
                    if not is_sqlite_lock_error(exc) or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.01)

        for key in ("payloads", "projections", "state"):      # _ddl.FILES order: state.db last
            with _blame(key):
                conn = self._open_writer(key)
                self._writers[key] = conn
                _ddl.initialize(conn, FILE_KEYS[key], store_id=store_id, now=now, file_generation=generation,
                                begin=lambda key=key, conn=conn: self._begin_immediate(key, conn, start, deadline),
                                retry=_retry_locked)
                _retry_locked(lambda key=key, conn=conn: _ddl.check_stamp(conn, FILE_KEYS[key]))
                _retry_locked(lambda conn=conn: _ddl.enable_wal(conn))
                _tighten(self.paths[key])                      # sidecars that became visible while it opened
                if key == "projections":
                    # A peer process creating the store at the same time may have stamped projections.db first:
                    # state.db takes the identity projections.db carries, whoever wrote it.
                    store_id = _retry_locked(
                        lambda conn=conn: conn.execute(
                            "SELECT store_id FROM projection_state WHERE singleton = 1").fetchone()[0]
                    )
        recorded = _retry_locked(
            lambda: self._writers["state"].execute("SELECT store_id FROM store WHERE singleton = 1").fetchone()[0]
        )
        if recorded != store_id:
            raise _ddl.StoreKindMismatch(
                f"{self.paths['projections']} belongs to store {store_id}, not {recorded}; move it aside so it is rebuilt")
        self.store_id = store_id
        for key in FILE_KEYS:
            self._identity[key] = _identity(self.paths[key])
            self._wal_identity[key] = _identity(Path(str(self.paths[key]) + "-wal"))

    def _open_writer(self, key: str) -> _WriteConnection:
        """The configured writer connection of ``key``'s file (created owner-only when absent, tightened to it
        when present; schema not checked yet)."""
        _tighten(self.paths[key])
        create_owner_only(self.paths[key])
        conn = sqlite3.connect(str(self.paths[key]), timeout=CONNECT_TIMEOUT_S, isolation_level=None,
                               check_same_thread=False, factory=_WriteConnection)
        conn.file = key
        conn._holder = self
        try:
            _no_checkpoint_on_close(conn)
            conn.execute(f"PRAGMA synchronous = {_SYNC[key]}")
            if _DARWIN:
                conn.execute("PRAGMA checkpoint_fullfsync = ON")
                conn.execute("PRAGMA fullfsync = OFF")
            conn.execute(f"PRAGMA cache_size = -{WRITER_CACHE_KIB}")
            conn.execute("PRAGMA temp_store = MEMORY")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}")
            conn.execute(f"PRAGMA wal_autocheckpoint = {WAL_AUTOCHECKPOINT_PAGES}")
            conn.execute(f"PRAGMA busy_timeout = {BUSY_CAP_MS}")
            self._busy_ms[key] = BUSY_CAP_MS
            return self._hooked(conn)
        except BaseException:
            _close(conn)
            raise

    def _open_read_only(self, check_drift: bool) -> None:
        for key in FILE_KEYS:
            if not self.paths[key].exists():
                raise sqlite3.OperationalError(f"unable to open database file: {self.paths[key]} does not exist")
            self._identity[key] = _identity(self.paths[key])
        conn = self._new_reader(check_drift=check_drift)
        with self._pool_lock:
            self._readers.add(conn)
            self._idle.append(conn)

    def _new_reader(self, *, check_drift: bool = False) -> sqlite3.Connection:
        """A pooled read connection; with ``check_drift`` the schema is compared with the declared one (a missing
        table or column raises ``DriftError``) before any statement reads a table."""
        timeout = max(CONNECT_TIMEOUT_S, self.read_patience_s)
        conn = sqlite3.connect(_uri(self.paths["state"]), uri=True, timeout=timeout, isolation_level=None,
                               check_same_thread=False, factory=_ReadConnection)
        try:
            _no_checkpoint_on_close(conn)
            conn.execute(f"PRAGMA busy_timeout = {int(self.read_patience_s * 1000)}")
            with _blame("state"):                              # each file's damage is told apart from the others'
                _ddl.check_stamp(conn, "state.db", "main")
            for key, schema in (("projections", "pj"), ("payloads", "pl")):
                with _blame(key):
                    conn.execute(f"ATTACH DATABASE ? AS {schema}", (_uri(self.paths[key]),))
                    _ddl.check_stamp(conn, FILE_KEYS[key], schema)
            if check_drift:
                for key, schema in (("state", "main"), ("projections", "pj"), ("payloads", "pl")):
                    file = FILE_KEYS[key]
                    with _blame(key):
                        missing = _ddl.schema_drift(conn, file, schema)
                    if missing is not None:
                        raise DriftError(f"{file} lacks the declared {missing}")
            self._check_reader_generation(conn)
            for schema, kib in READER_CACHE_KIB.items():
                conn.execute(f"PRAGMA {schema}.cache_size = -{kib}")
            conn.execute("PRAGMA foreign_keys = ON")
            return self._hooked(conn)
        except BaseException:
            conn.close()
            raise

    def _check_reader_generation(self, conn: sqlite3.Connection) -> None:
        """A new reader must see the store this holder opened: projections.db must carry state.db's store id, that id
        must be the one the holder recorded, and every file must still be the one the holder opened (checked after the
        connection holds its files, so a replacement before the open is caught). A replaced store raises
        ``StoreFileReplacedError``; a foreign projections.db raises ``StoreKindMismatch``."""
        with _blame("state"):
            state_id = conn.execute("SELECT (SELECT store_id FROM main.store WHERE singleton = 1)").fetchone()[0]
        with _blame("projections"):
            projections_id = conn.execute(
                "SELECT (SELECT store_id FROM pj.projection_state WHERE singleton = 1)").fetchone()[0]
        if projections_id != state_id:
            raise _ddl.StoreKindMismatch(
                f"{self.paths['projections']} belongs to store {projections_id}, not {state_id}; move it aside so it "
                "is rebuilt")
        if self.store_id is None:
            self.store_id = state_id
        elif state_id != self.store_id:
            raise StoreFileReplacedError(f"{self.db_path.name} now holds store {state_id}, not {self.store_id}")
        for key, path in self.paths.items():
            recorded = self._identity.get(key)
            if recorded is not None and _identity(path) != recorded:
                raise StoreFileReplacedError(f"{path.name} was replaced under this store handle")

    # ---------------- state

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def generation(self) -> tuple[Optional[str], tuple[Optional[tuple[int, int]], ...]]:
        """The store generation this holder serves: its store id and the identity of each file it opened. Two holders
        with equal generations read and write the same files."""
        return self.store_id, tuple(self._identity.get(key) for key in FILE_KEYS)

    @property
    def wal_active(self) -> bool:
        """Whether this holder writes its files in WAL mode (a writable holder always does)."""
        return not self.read_only and not self._closed

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("sqlite-v2 store used after close")

    def _raw_connections(self) -> list[sqlite3.Connection]:
        """Every raw connection this holder has open (diagnostics only)."""
        with self._pool_lock:
            return list(self._writers.values()) + list(self._readers)

    # ---------------- reads

    def read(self, *, snapshot: bool = False, patience_s: Optional[float] = None) -> _ReadLease:
        """Lend a read connection for one block (``with holder.read() as conn``). With ``snapshot`` the block's
        statements share one read transaction, so each file stays at the commit the block's first read of it saw;
        without, each statement reads the latest commit. The transaction ends and the connection returns to the pool
        when the block exits."""
        return _ReadLease(self, snapshot, self.read_patience_s if patience_s is None else patience_s)

    def _checkout(self, patience_s: float) -> sqlite3.Connection:
        """Take a slot of the pool (at most ``READ_POOL_MAX`` readers lent at once, waiting up to ``patience_s`` for
        one) and an idle reader, or a new one when none is idle."""
        with self._pool_lock:
            if self._lent >= READ_POOL_MAX:
                deadline = time.monotonic() + max(0.0, patience_s)
                self._pool_waiters += 1
                try:
                    while self._lent >= READ_POOL_MAX:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise sqlite3.OperationalError("database is locked (sqlite-v2 read pool exhausted)")
                        self._pool_free.wait(remaining)
                finally:
                    self._pool_waiters -= 1
            self._require_open()
            self._lent += 1
            if self._idle:
                return self._idle.pop()
        try:
            conn = self._new_reader()
        except BaseException:
            self._free_slot()
            raise
        with self._pool_lock:
            closed = self._closed
            if not closed:
                self._readers.add(conn)
        if closed:
            conn.close()
            self._free_slot()
            self._require_open()
        return conn

    def _free_slot(self) -> None:
        with self._pool_lock:
            self._lent -= 1
            if self._pool_waiters:
                self._pool_free.notify()

    def _checkin(self, conn: sqlite3.Connection, healthy: bool) -> None:
        with self._pool_lock:
            keep = healthy and not self._closed
            if keep:
                self._idle.append(conn)
                self._lent -= 1
                if self._pool_waiters:
                    self._pool_free.notify()
                return
            self._readers.discard(conn)
        conn.close()                       # before the slot frees, so the pool never holds more than its ceiling
        self._free_slot()

    # ---------------- writes

    @contextmanager
    def write_txn(self, *, file: str = "state", patience_s: float = WRITE_PATIENCE_S,
                  flush_usage: bool | str = False) -> Iterator[_WriteConnection]:
        """One write transaction on ``file`` (``state``, ``projections`` or ``payloads``): its in-process lock, then
        ``BEGIN IMMEDIATE`` with the busy-fix retry until ``patience_s``; the block's statements; COMMIT. Any
        exception rolls the transaction back and propagates; a lock that stays busy past the patience raises the lock
        error. ``flush_usage`` (state.db only) writes the usage buffer in the same transaction before COMMIT: True for
        every queued row, a session id for that session's rows; the batch is acked after COMMIT and returned to the
        queue on rollback. Callables queued with ``after_commit`` run after the lock is released."""
        self._require_open()
        if self.read_only:
            raise sqlite3.OperationalError("attempt to write a readonly database (read-only sqlite-v2 holder)")
        if file not in FILE_KEYS:
            raise ValueError(f"unknown store file {file!r}")
        if flush_usage and file != "state":
            raise ValueError("the usage buffer flushes into state.db only")
        io_guard.check_storage_io("write")
        start = time.monotonic()
        deadline = start + max(0.0, patience_s)
        lock = self._locks[file]
        if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            raise sqlite3.OperationalError("database is locked (sqlite-v2 writer busy in this process)")
        after: list[Callable[[], None]] = []
        try:
            self._require_open()
            conn = self._writers[file]
            self._check_fenced()                               # sticky refusal, no file touched
            own = self._fence_one[file]
            token: Optional[BatchToken] = None
            try:
                with _raised_on(self.db_path, file):           # inside the handler: damage met at BEGIN latches too
                    self._begin_immediate(file, conn, start, deadline)
                # The written file and its WAL are the ones the block's statements touch: checked once BEGIN holds
                # the lock (they may have moved before or while it waited), so the block never runs on a replaced
                # file. All three files are checked before COMMIT; after COMMIT, the written one again.
                self._check_generation(own)
                lent = self._lend(conn, file, after)
                try:
                    yield lent
                    if flush_usage:
                        token = self.usage_buffer.flush_in_txn(
                            lent, session_id=flush_usage if isinstance(flush_usage, str) else None)
                finally:
                    if lent is conn:
                        conn.__class__ = _WriteConnection
                self._check_generation()                       # before COMMIT: any file may have moved in the block
                with _raised_on(self.db_path, file):
                    conn.execute("COMMIT")
                self._check_generation(own)                    # a replacement racing COMMIT took the write with it
            except BaseException as exc:
                if conn.in_transaction:
                    try:
                        conn.execute("ROLLBACK")
                    except sqlite3.Error:
                        logger.debug("rollback failed on %s", self.paths[file], exc_info=True)
                if token is not None:
                    self.usage_buffer.abort(token)
                _latch_if_corrupt(self.db_path, exc)
                fence = self._fence_error(exc)
                if fence is not None:
                    raise fence from exc
                raise
            if token is not None:
                self.usage_buffer.ack_committed(token)
            self._note_wal(file)
        finally:
            if self._closed:
                # close() gave up waiting for this write and left its connection to it.
                orphan = self._writers.pop(file, None)
                if orphan is not None:
                    _close(orphan)
            lock.release()
        _run_hooks(after)

    def _lend(self, conn: _WriteConnection, file: str, after: list[Callable[[], None]]) -> Any:
        """What a write block runs on: the tests' ``_lend_factory`` connection when one is installed, else the writer
        itself as a ``_LentConnection`` queueing ``after_commit`` onto ``after`` (``write_txn`` takes it back)."""
        factory = _lend_factory
        if factory is not None:
            return factory(conn, self, file, after)
        conn._after = after
        conn.__class__ = _LentConnection
        return conn

    def write(self, fn: Callable[[_WriteConnection], Any], *, file: str = "state",
              patience_s: float = WRITE_PATIENCE_S, flush_usage: bool | str = False) -> Any:
        """``fn(conn)`` inside ``write_txn``; returns its result."""
        with self.write_txn(file=file, patience_s=patience_s, flush_usage=flush_usage) as conn:
            return fn(conn)

    def drain_usage(self, session_id: Optional[str] = None, *, patience_s: float = WRITE_PATIENCE_S) -> int:
        """Make every usage row enqueued before this call (of ``session_id`` when given) durable: queued rows are
        written in their own transaction, and a batch another write is committing is waited for (its transaction
        holds the state.db writer lock until the batch is acked or returned to the queue). Returns how many rows this
        call wrote. A reader that needs exact totals drains first."""
        io_guard.check_storage_io("write")
        deadline = time.monotonic() + max(0.0, patience_s)
        through = self.usage_buffer.last_id()
        written = 0
        while True:
            # One snapshot: a batch that rolls back between two separate reads would return to the queue unseen.
            pending, in_flight = self.usage_buffer.outstanding(session_id, through=through)
            if pending:
                with self.write_txn(patience_s=max(0.0, deadline - time.monotonic()), flush_usage=session_id or True):
                    pass
                written += pending
                continue
            if not in_flight:
                return written
            lock = self._locks["state"]
            if not lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
                raise sqlite3.OperationalError("database is locked (a usage batch is still committing)")
            try:
                if self.usage_buffer.in_flight(session_id, through=through):
                    raise RuntimeError("a usage batch is claimed outside a state.db write transaction")
            finally:
                lock.release()

    def _set_busy(self, key: str, conn: sqlite3.Connection, ms: int) -> None:
        if self._busy_ms.get(key) != ms:
            conn.execute(f"PRAGMA busy_timeout = {int(ms)}")
            self._busy_ms[key] = ms

    def _begin_immediate(self, key: str, conn: sqlite3.Connection, start: float, deadline: float) -> None:
        while True:
            remaining = deadline - time.monotonic()
            busy = int(min(BUSY_CAP_MS, max(0.0, remaining) * 1000 / (SAFETY * _inflation())))
            self._set_busy(key, conn, busy)
            began = time.perf_counter()
            try:
                conn.execute("BEGIN IMMEDIATE")
                return
            except sqlite3.OperationalError as exc:
                if not is_sqlite_lock_error(exc):
                    raise
                if busy:
                    ratio = max(1.0, (time.perf_counter() - began) * 1000 / busy)
                    _INFLATION["r"] = min(20.0, max(ratio, 0.9 * _INFLATION["r"]))  # rise at once, decay slowly
                if not self._retry_sleep(start, deadline):
                    raise

    @staticmethod
    def _retry_sleep(start: float, deadline: float) -> bool:
        now = time.monotonic()
        if now >= deadline:
            return False
        band = SLOW_JITTER if now - start >= SLOW_AFTER_S else FAST_JITTER
        time.sleep(min(random.uniform(*band), max(deadline - now, 0.0) / (SAFETY * _inflation())))
        return True

    # ---------------- generation fence

    def _check_fenced(self) -> None:
        """Raise the sticky refusal once the fence has tripped (no file touched)."""
        if self._replaced:
            raise StoreFileReplacedError("a file of this store was replaced under this store handle")
        if self._wal_lost:
            raise WalGenerationLostError("a WAL generation this store handle wrote is gone")

    def _check_generation(self, entries: Optional[tuple[tuple[str, str, str], ...]] = None) -> None:
        """Refuse (sticky) once any of the three files (or the ``entries`` of ``_fence_all`` given) was replaced or
        lost a WAL generation this holder wrote: the files are one store, so a write to one of them must not proceed
        past damage to another. Two ``os.stat`` calls per file."""
        self._check_fenced()
        for key, path, wal in self._fence_all if entries is None else entries:
            if _identity(path) != self._identity[key]:
                self._replaced = True
                logger.error("sqlite-v2 store file %s was replaced under a live handle; writes stop", path)
                raise StoreFileReplacedError(f"{os.path.basename(path)} was replaced under this store handle")
            recorded = self._wal_identity.get(key)
            if recorded is not None and _identity(wal) != recorded:
                self._wal_lost = True
                logger.error("the WAL generation of %s was deleted under a live writer; writes stop", path)
                raise WalGenerationLostError(f"the WAL of {os.path.basename(path)} this store handle wrote is gone")

    def _fence_error(self, exc: BaseException) -> Optional[sqlite3.DatabaseError]:
        """For a write that failed before its pre-COMMIT check (at BEGIN, in the block, at COMMIT): the fence refusal
        when any file was already replaced or lost its WAL, so the write reports the store's state rather than an
        error the damage caused or that the block raised on a store it must not write. None otherwise."""
        if not isinstance(exc, Exception) or isinstance(exc, (StoreFileReplacedError, WalGenerationLostError)):
            return None
        try:
            self._check_generation()
        except (StoreFileReplacedError, WalGenerationLostError) as fence:
            return fence
        return None

    def _note_wal(self, key: str) -> None:
        if self._wal_identity.get(key) is None:
            self._wal_identity[key] = _identity(Path(str(self.paths[key]) + "-wal"))

    # ---------------- maintenance

    @property
    def checkpointer(self) -> Checkpointer:
        """The job runner's checkpointer over this store's files (writable holders only)."""
        if self.read_only:
            raise RuntimeError("a read-only sqlite-v2 holder does not checkpoint")
        with self._state_lock:
            if self._checkpointer is None:
                self._checkpointer = Checkpointer(self.paths)
            return self._checkpointer

    # ---------------- close

    def close(self) -> None:
        """Close every connection; later use raises ``RuntimeError``. Idempotent."""
        with self._state_lock:
            if self._closed:
                return
        if not self.read_only:
            _run_hooks(tuple(_close_hooks), self)
            try:
                self.drain_usage()
            except Exception:  # health: allow BLE001 -- a store that cannot take the rows still closes
                logger.warning("sqlite-v2 close: %d queued usage rows were not written", len(self.usage_buffer),
                               exc_info=True)
        with self._state_lock:
            self._closed = True
            checkpointer, self._checkpointer = self._checkpointer, None
        if checkpointer is not None:
            checkpointer.close()
        busy: set[str] = set()
        for key, lock in self._locks.items():
            # A write in flight finishes first; one that outlives the wait keeps its connection, and its own
            # write_txn closes it on the way out (it sees the holder closed).
            if lock.acquire(timeout=CLOSE_WAIT_S):
                try:
                    conn = self._writers.pop(key, None)
                    if conn is not None:
                        _close(conn)
                finally:
                    lock.release()
            else:
                busy.add(key)
                logger.warning("sqlite-v2 close: a %s write is still in flight; it closes its connection itself", key)
        self._close_connections(keep=busy)

    def _close_connections(self, keep: frozenset[str] | set[str] = frozenset()) -> None:
        for key in [k for k in self._writers if k not in keep]:
            _close(self._writers.pop(key))
        with self._pool_lock:
            idle, self._idle = self._idle, []
            for conn in idle:
                self._readers.discard(conn)
        for conn in idle:
            conn.close()


def _wal_header_damage(db_path: Path) -> Optional[str]:
    """Why the ``-wal`` header is not one SQLite wrote, or None (an absent or empty WAL is fine): a checkpoint would copy
    whatever sits at the indexed offsets over the main file (main 1cf219d3496). O(1): magic, version, page size and
    header checksum; SQLite holds no POSIX locks on ``-wal``, so this plain open cancels none of the process's locks."""
    try:
        with open(os.fspath(db_path) + "-wal", "rb") as fh:
            head = fh.read(32)
    except FileNotFoundError:
        return None
    except OSError as exc:
        return f"an unreadable WAL header ({exc})"
    if not head:
        return None
    if len(head) < 32:
        return f"a truncated WAL header ({len(head)} bytes)"
    magic, version, page_size = struct.unpack(">III", head[:12])
    if (magic not in (0x377F0682, 0x377F0683) or version != 3007000
            or page_size & (page_size - 1) or not 512 <= page_size <= 65536):
        return "a WAL header SQLite did not write"
    words = struct.unpack(("<", ">")[magic & 1] + "6I", head[:24])
    s0 = s1 = 0
    for i in range(0, 6, 2):
        s0 = (s0 + words[i] + s1) & 0xFFFFFFFF
        s1 = (s1 + words[i + 1] + s0) & 0xFFFFFFFF
    if (s0, s1) != struct.unpack(">II", head[24:32]):
        return "a WAL header with a bad checksum"
    return None


class Checkpointer:
    """The job runner's checkpoint and WAL-size guard: ``tick`` copies a file's WAL with a PASSIVE checkpoint once
    it passes 4 MiB (own connection, ``busy_timeout=0``, never takes the writer lock); when the
    WAL passes 16 MiB and the copy is complete it tries one RESTART with a 20 ms busy wait so the next writer starts the
    log from the top; a WAL that stays over 256 MiB for 60 s logs one alert until it shrinks."""

    def __init__(self, paths: dict[str, Path]) -> None:
        self._paths = dict(paths)
        self._conns: dict[str, sqlite3.Connection] = {}
        self._over_since: dict[str, Optional[float]] = {}
        self._alerted: dict[str, bool] = {}
        self._lock = threading.Lock()

    def _conn(self, key: str) -> sqlite3.Connection:
        conn = self._conns.get(key)
        if conn is None:
            conn = sqlite3.connect(str(self._paths[key]), timeout=0, isolation_level=None, check_same_thread=False)
            _no_checkpoint_on_close(conn)
            conn.execute("PRAGMA busy_timeout = 0")
            conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}")
            if _DARWIN:
                conn.execute("PRAGMA checkpoint_fullfsync = ON")
            self._conns[key] = conn
        return conn

    def tick(self, now: Optional[float] = None) -> dict[str, dict[str, Any]]:
        """One pass over the three files; returns what it did per file (WAL bytes, checkpoint result, restart)."""
        io_guard.check_storage_io("write")
        now = time.monotonic() if now is None else now
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for key, path in self._paths.items():
                wal = Path(str(path) + "-wal")
                try:
                    size = wal.stat().st_size
                except OSError:
                    size = 0
                self._guard(key, path, size, now)
                if size < PASSIVE_AT_BYTES:
                    continue
                damage = _wal_header_damage(path)
                if damage is not None:
                    logger.warning("WAL checkpoint (PASSIVE) skipped for %s: %s", path, damage)
                    continue
                conn = self._conn(key)
                busy, log, done = conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()
                entry: dict[str, Any] = {"wal_bytes": size, "busy": busy, "log": log, "checkpointed": done,
                                         "restart": None}
                if size > RESTART_AT_BYTES and log == done:
                    conn.execute(f"PRAGMA busy_timeout = {RESTART_WAIT_MS}")
                    try:
                        entry["restart"] = tuple(conn.execute("PRAGMA wal_checkpoint(RESTART)").fetchone())
                    finally:
                        conn.execute("PRAGMA busy_timeout = 0")
                out[key] = entry
        return out

    def _guard(self, key: str, path: Path, size: int, now: float) -> None:
        if size <= WAL_GUARD_BYTES:
            self._over_since[key] = None
            self._alerted[key] = False
            return
        since = self._over_since.get(key)
        if since is None:
            self._over_since[key] = now
            return
        if now - since >= WAL_GUARD_SECONDS and not self._alerted.get(key):
            self._alerted[key] = True
            logger.error("WAL guard: %s-wal has stayed over %d MiB for %.0f s (%d bytes); a reader is holding the log",
                         path, WAL_GUARD_BYTES // (1024 * 1024), now - since, size)

    def alerting(self) -> tuple[str, ...]:
        """The file keys whose WAL guard alert is raised now."""
        with self._lock:
            return tuple(k for k, v in self._alerted.items() if v)

    def close(self) -> None:
        with self._lock:
            conns, self._conns = list(self._conns.values()), {}
        for conn in conns:
            conn.close()
