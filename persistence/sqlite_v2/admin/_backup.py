"""BackupAdmin operations of the sqlite-v2 store admin: WAL-safe copies and restore, offline file verification, the
restore preflight's epoch floor, the session row counts and the runtime-ledger probes the downgrade guard reads.

A copy of a store written to a path named ``state.db`` is a bundle: ``projections.db`` and ``payloads.db`` are copied
beside it under their own names, the derived file before the record and the bodies after it (so the copy holds every
body the record's copy names); the emergency snapshot keeps its bodies at ``<snapshot>.payloads.db``. A restore finds
either form. The record is published with every other writer of it held off: ``before_publish`` and the bodies'
publication run inside its first backup step, so the bodies land before the record that names them. Without a
``payloads.db`` beside the snapshot the store's own is kept (bodies are content-addressed, so it is a superset), and
without a ``projections.db`` of the snapshot's store the derived file is recreated empty for the jobs to refill.
"""

from __future__ import annotations

import logging
import os
import sqlite3
import tempfile
import time
from contextlib import closing, contextmanager, suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

from persistence import PermanentStoreError
from persistence.core import io_guard

from .. import _ddl, _registry, sql_registry
from .._backend import _store_error, translated
from .._holder import JOURNAL_SIZE_LIMIT, _uri, create_owner_only
from ..authority._runtime_compat import compat_facts
from . import _holders, _integrity, _recovery
from ._base import (
    COPY_ORDER, COUNT_MESSAGES, COUNT_SESSIONS, PAYLOADS_DB, PROJECTIONS_DB, STATE_DB, AdminTarget, read_only, writer,
)

logger = logging.getLogger("hermes_state")

_SQLITE_HEADER = b"SQLite format 3\x00"
# Above this, ``PRAGMA integrity_check`` (a walk of every page) gives way to an O(1) header and schema probe.
DEFAULT_INTEGRITY_CHECK_MAX_BYTES = 2 << 30
_EMERGENCY_PREFIX = "state.db.pre-update-emergency-"
_SALVAGE = ("; refusing in-place restore. Use `hermes sessions recover --source <snapshot> --output <separate-path>` "
            "to salvage transcripts into a separate output.")

_EPOCH = sql_registry.declare("admin.restore.epoch", "admin", "SELECT MAX(epoch) FROM epochs")
_RAISE_EPOCH = sql_registry.declare(
    "admin.restore.raise_epoch", "admin",
    "INSERT INTO epochs (epoch, instance_id, started_at) VALUES (?, 'offline-restore', ?)")
_STORE_ID = sql_registry.get("health.probe").sql          # the store id of a state.db
_PROJECTIONS_STORE_ID = sql_registry.declare(
    "admin.restore.projections_store_id", "admin", "SELECT store_id FROM projection_state WHERE singleton = 1")
_LEDGER_ROWS = sql_registry.declare(
    "admin.backup.ledger_rows", "admin",
    "SELECT EXISTS (SELECT 1 FROM turns) OR EXISTS (SELECT 1 FROM runs)",
    reason="admin: an existence probe stops at the first ledger row", expect="SCAN turns")


def _close_quietly(conn: Optional[sqlite3.Connection]) -> None:
    if conn is not None:
        with suppress(sqlite3.Error):
            conn.close()


def _remove(path: Path) -> None:
    for suffix in ("", "-journal", "-wal", "-shm"):
        with suppress(OSError):
            path.with_name(path.name + suffix).unlink()


def _copy_db(src: Path, dst: Path, *, timeout_seconds: float = 10.0) -> bool:
    """A consistent copy of the database ``src`` at ``dst`` through SQLite's backup API in one read transaction (a
    WAL source keeps serving its writers meanwhile), staged owner-only beside ``dst`` and renamed into place; False,
    with nothing left at ``dst``, when it cannot be made."""
    io_guard.check_storage_io("read")
    staged = dst.with_name(f".{dst.name}.{os.getpid()}.partial")
    _remove(staged)
    src_conn = dst_conn = None
    try:
        os.close(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        src_conn = sqlite3.connect(_uri(src), uri=True, timeout=max(0.0, timeout_seconds))
        dst_conn = sqlite3.connect(str(staged))
        dst_conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}").fetchone()
        src_conn.backup(dst_conn)
        dst_conn.close()
        dst_conn = None
        os.replace(staged, dst)
        return True
    except (sqlite3.Error, OSError, ValueError) as exc:
        logger.warning("SQLite safe copy of %s -> %s failed: %s", src, dst, exc)
        _remove(dst)
        return False
    finally:
        _close_quietly(dst_conn)
        _close_quietly(src_conn)
        _remove(staged)


def _is_v2_state(path: Path) -> bool:
    """Whether ``path`` is a readable database carrying the sqlite-v2 ``state.db`` stamp."""
    try:
        with read_only(path) as conn:
            _ddl.check_stamp(conn, STATE_DB)
        return True
    except (sqlite3.Error, OSError):
        return False


def _epoch(path: Path) -> int:
    """The newest runtime epoch the file records; 0 when it does not exist or has no epoch table."""
    if not path.exists() or path.stat().st_size == 0:
        return 0
    with read_only(path) as conn:
        if not conn.execute("PRAGMA main.table_info(epochs)").fetchall():
            return 0
        row = conn.execute(_EPOCH).fetchone()
        return int(row[0]) if row and row[0] is not None else 0


def _one(path: Path, sql: str) -> Optional[Any]:
    try:
        with read_only(path) as conn:
            row = conn.execute(sql).fetchone()
            return row[0] if row else None
    except sqlite3.Error:
        return None


@contextmanager
def _file_read_errors() -> Iterator[None]:
    """The contract's errors for a read of any file (main 000b7ebfa93); unlike ``translated()``, a disk-full error
    here says nothing about the store's own disk, so its emergency reserve stays."""
    try:
        yield
    except sqlite3.Error as exc:
        raise _store_error(exc) from exc
    except (OSError, RuntimeError) as exc:              # a path that cannot be resolved (a symlink loop)
        raise _store_error(sqlite3.OperationalError(f"unable to open database file: {exc}")) from exc


def _wal_may_hold_pages(path: Path) -> bool:
    """Whether ``path`` has a ``-wal`` sidecar SQLite may still read committed pages from (a crashed writer can leave
    page 1 itself there); a sidecar that cannot be stat'ed is not proof it is empty."""
    target = Path(os.path.realpath(path))
    try:
        return target.with_name(target.name + "-wal").stat().st_size > 0
    except FileNotFoundError:
        return False
    except OSError:
        return True


def _probe_verdict(exc: BaseException) -> Optional[bool]:
    """Only SQLite reporting bad bytes (NOTADB/CORRUPT) accuses the file; failing to open or read it proves nothing."""
    code = getattr(exc, "sqlite_errorcode", None)
    return False if code is not None and code & 0xFF in (sqlite3.SQLITE_NOTADB, sqlite3.SQLITE_CORRUPT) else None


def _query(path: Path, fn: Callable[[sqlite3.Connection], Any]) -> tuple[Any, Optional[BaseException]]:
    try:
        with read_only(path) as conn:
            return fn(conn), None
    except Exception as exc:  # health: allow BLE001 -- the error is the caller's verdict
        return None, exc


def _read_header(path: Path) -> Optional[bytes]:
    """The first bytes of ``path``, or None when they must not or cannot be read: a store this process holds is never
    opened outside SQLite (closing a second descriptor drops the process's POSIX locks on the file)."""
    if _registry.wal_active(path) or _registry.wal_active(path.with_name(STATE_DB)):
        return None
    try:
        with open(path, "rb") as handle:
            return handle.read(len(_SQLITE_HEADER))
    except OSError:
        return None


def verify_sqlite_integrity(path: Path, *, max_bytes: int = DEFAULT_INTEGRITY_CHECK_MAX_BYTES) -> dict:
    """``{valid, message, size}`` for the database at ``path``: existence and minimum size, the header magic, then a
    read-only ``PRAGMA integrity_check`` (or a header and schema probe above ``max_bytes``). ``valid`` is None when the
    file could not be read right now (locked or held): callers must not restore over that answer."""
    def done(message: str, valid: Optional[bool] = False, size: Optional[int] = None) -> dict:
        return {"valid": valid, "message": message, "size": size}

    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return done(f"not found: {path}")
    except OSError as exc:
        return done(f"cannot stat: {exc}")
    wal_may_serve = _wal_may_hold_pages(path)
    note = raw_verdict = ""
    if size < 100:
        raw_verdict = f"too small ({size} bytes) to be a valid SQLite database"
        note = f"main file only {size} bytes, read through its WAL; "
    else:
        head = _read_header(path)
        if head is None or len(head) < len(_SQLITE_HEADER):
            note = "cannot read header; "
        elif head != _SQLITE_HEADER:
            raw_verdict = f"missing SQLite header magic (got {head[:16].hex()!r})"
            note = f"main header damaged (got {head[:16].hex()!r}), read through its WAL; "
    scanned = size
    if raw_verdict:
        if not wal_may_serve:
            return done(raw_verdict, size=size)
        geometry, exc = _query(path, lambda c: tuple(c.execute(f"PRAGMA {p}").fetchone()[0]
                                                     for p in ("page_count", "page_size")))
        if exc is not None:
            return done(f"{note}page probe failed: {exc}", _probe_verdict(exc), size=size)
        if not geometry[0]:
            return done(f"{raw_verdict}; its -wal holds no page SQLite can read", size=size)
        scanned = max(size, geometry[0] * geometry[1])
    if max_bytes > 0 and scanned > max_bytes:
        _, exc = _query(path, lambda c: (c.execute("PRAGMA schema_version").fetchone(),
                                          c.execute("PRAGMA main.table_list").fetchall()))
        if exc is not None:
            kind = "failed" if isinstance(exc, sqlite3.DatabaseError) else "error"
            return done(f"{note}schema probe {kind}: {exc}", _probe_verdict(exc), size=size)
        return done(f"{note}size {scanned:,} bytes exceeds max_bytes {max_bytes:,}; "
                    "skipped PRAGMA integrity_check (header + schema probe passed)", valid=True, size=size)
    rows, exc = _query(path, lambda c: [str(r) for r in _integrity.check(c, "integrity_check")])
    if exc is not None:
        kind = "cannot open database" if isinstance(exc, sqlite3.DatabaseError) else "integrity check error"
        return done(f"{note}{kind}: {exc}", _probe_verdict(exc), size=size)
    if rows == ["ok"]:
        return done(f"{note}integrity check passed", valid=True, size=size)
    return done(f"integrity check failed: {'; '.join(rows[:5])}", size=size)


class _PrePublishFailed(Exception):
    """``before_publish`` raised, or the snapshot cannot be published with writers held off: nothing was published."""


def _widest_mode(path: Path) -> int:
    """The permission bits a restore over ``path`` may leave: the live file's own without world access, owner-only for a
    missing one. Snapshots written by older releases are 0644 and would open up a live 0600 database."""
    return path.stat().st_mode & 0o770 if path.exists() else 0o700


def _publish(src: Path, dst: Path, inside: Optional[Callable[[], None]] = None) -> None:
    """Write ``src``'s pages into ``dst`` through the backup API, keeping ``dst``'s inode. ``inside`` runs once within
    the first backup step: ``dst``'s write lock is held (no other writer of it can commit) and none of its pages has
    changed on disk; if it raises, nothing of ``dst`` is published."""
    io_guard.check_storage_io("write")
    with closing(sqlite3.connect(_uri(src), uri=True)) as src_conn, writer(dst) as dst_conn:
        if inside is None:
            src_conn.backup(dst_conn)
            return
        if src_conn.execute("PRAGMA page_count").fetchone()[0] < 2:
            raise _PrePublishFailed("the snapshot holds no table; refusing to publish it")
        ran = False

        def progress(status: int, _remaining: int, _total: int) -> None:
            nonlocal ran
            if ran or status != sqlite3.SQLITE_OK:
                return
            ran = True
            try:
                inside()
            except Exception as exc:  # health: allow BLE001 -- any failure stops the publication
                raise _PrePublishFailed(str(exc)) from exc

        src_conn.backup(dst_conn, pages=1, progress=progress)


_BODY = "sha256, size, media_type, encoding, data, created_at"
_ALL_BODIES = sql_registry.declare("admin.restore.bodies", "admin", f"SELECT {_BODY} FROM payloads",
                                   reason="admin restore: one pass over the snapshot's bodies", expect="SCAN payloads")
_ADD_BODY = sql_registry.declare("admin.restore.add_body", "admin",
                                 f"INSERT OR IGNORE INTO payloads ({_BODY}) VALUES (?, ?, ?, ?, ?, ?)")


def _add_bodies(src: Path, dst: Path) -> None:
    """Give ``dst`` the bodies of ``src`` it lacks. Bodies are keyed by hash and never change, so the store keeps its own
    and a stopped restore loses nothing. A damaged ``src`` raises before anything is written; a ``dst`` that is missing
    or known to be damaged takes the snapshot's pages whole."""
    if not verify_sqlite_integrity(src)["valid"]:
        raise sqlite3.DatabaseError(f"the snapshot's {src.name} did not pass its integrity check")
    if not dst.exists() or verify_sqlite_integrity(dst)["valid"] is False:
        return _publish(src, dst)
    io_guard.check_storage_io("write")
    with read_only(src) as bodies, writer(dst) as conn:
        conn.execute("BEGIN IMMEDIATE")
        conn.executemany(_ADD_BODY, bodies.execute(_ALL_BODIES))
        conn.execute("COMMIT")


class BackupAdmin(AdminTarget):
    def _bundle(self, base: Path) -> dict[str, Path]:
        """Where a copy written to ``base`` keeps each file, in copy order: the siblings under their own names beside a
        copy named ``state.db``; only the copy itself under any other name."""
        if base.name != STATE_DB or self.db_path.name != STATE_DB:
            return {STATE_DB: base}
        return {name: base.with_name(name) for name in COPY_ORDER}

    @staticmethod
    def _snapshot_files(snapshot: Path) -> dict[str, Path]:
        """The files of the snapshot bundle at ``snapshot`` that exist: the record, and each sibling at
        ``<snapshot>.<name>`` or, beside a snapshot named ``state.db``, under its own name."""
        found = {STATE_DB: snapshot}
        for name in (PAYLOADS_DB, PROJECTIONS_DB):
            candidates = [snapshot.with_name(f"{snapshot.name}.{name}")]
            if snapshot.name == STATE_DB:
                candidates.append(snapshot.with_name(name))
            for candidate in candidates:
                if candidate.exists():
                    found[name] = candidate
                    break
        return found

    def backup_to(self, dst: Path, *, timeout_seconds: float = 10.0) -> bool:
        """A consistent copy of ``state.db`` at ``dst``; when ``dst`` is named ``state.db`` the store's
        ``projections.db`` (before the record) and ``payloads.db`` (after it) are copied beside it. False, with nothing
        left behind, when a copy fails."""
        dst = Path(dst)
        written: list[Path] = []
        for name, target in self._bundle(dst).items():
            source = self.files.get(name)
            if source is None or not source.exists():
                continue
            if not _copy_db(source, target, timeout_seconds=timeout_seconds):
                for path in written:
                    _remove(path)
                return False
            written.append(target)
        return dst in written

    def preflight_backup(self) -> dict:
        """Publish an emergency snapshot of ``state.db`` (and its ``payloads.db`` as ``<snapshot>.payloads.db``) beside
        the store and keep the newest two; ``{path, bytes}``, or ``{path: None, message}`` without a ``state.db``.
        Raises ``RuntimeError`` when the copy or its integrity check fails, keeping the earlier snapshots."""
        if not self.db_path.exists():
            return {"path": None, "message": "state.db not found (fresh install?)"}
        home = self.db_path.parent
        stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H-%M-%S-%fZ")
        destination = home / f"{_EMERGENCY_PREFIX}{stamp}-{os.getpid()}.bak"
        copies = {STATE_DB: destination}
        payloads = self.files.get(PAYLOADS_DB)
        if payloads is not None and payloads.exists():
            copies[PAYLOADS_DB] = destination.with_name(f"{destination.name}.{PAYLOADS_DB}")
        for name in (STATE_DB, PAYLOADS_DB):
            if name not in copies:
                continue
            if not _copy_db(self.files[name], copies[name]):
                for path in copies.values():
                    _remove(path)
                raise RuntimeError("SQLite safe copy failed; previous emergency snapshots were retained")
            with closing(sqlite3.connect(_uri(copies[name]), uri=True)) as conn:
                result = _integrity.check(conn)
            if result != ["ok"]:
                for path in copies.values():
                    _remove(path)
                raise RuntimeError(f"SQLite snapshot integrity check failed: {[(row,) for row in result]}")
        for old in sorted(home.glob(f"{_EMERGENCY_PREFIX}*.bak"), reverse=True)[2:]:
            for path in (old, old.with_name(f"{old.name}.{PAYLOADS_DB}")):
                try:
                    path.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not prune emergency snapshot %s: %s", path, exc)
        return {"path": str(destination), "bytes": destination.stat().st_size}

    @staticmethod
    def verify_file(path: Path, *, max_bytes: int = DEFAULT_INTEGRITY_CHECK_MAX_BYTES) -> Any:
        """``{valid, message, size}`` for a database file with no live store behind it (see
        :func:`verify_sqlite_integrity`)."""
        return verify_sqlite_integrity(Path(path), max_bytes=max_bytes)

    def restore_from(self, snapshot: Path, *, before_publish: Optional[Callable[[], None]] = None) -> bool:
        """Replace the store's pages with the snapshot bundle's (see the module docstring), or a single-file handle's
        pages with the snapshot's; the snapshot is never modified. Runs only while no process (this one included)
        holds the files, keeps a store's runtime epoch floor, and calls ``before_publish`` once, inside the record's
        first write while no other writer of it can commit and before any page changes; if it raises, nothing is
        published. False, logged, on any refusal or failure."""
        self._require_writable("restore_from")
        snapshot = Path(snapshot)
        check = verify_sqlite_integrity(snapshot)
        if not check["valid"]:
            logger.error("Refusing SQLite restore from %s: %s", snapshot, check["message"])
            return False
        store = self.db_path.name == STATE_DB
        if store and not _is_v2_state(snapshot):
            logger.error("Refusing SQLite restore from %s: not a sqlite-v2 state.db", snapshot)
            return False
        holders = [holder for path in self.files.values() for holder in _holders.foreign_holders(path)]
        if holders or _registry.wal_active(self.db_path):
            logger.error("Refusing restore of %s: the store is open (%s); stop its holders and retry", self.db_path,
                         holders or "in this process")
            return False
        if not store:
            return self._restore_file(snapshot, before_publish)
        try:
            floor = self.restore_epoch_floor()
        except OSError as exc:
            logger.error("%s", exc)
            return False
        sources = self._snapshot_files(snapshot)
        targets = self.files
        if PAYLOADS_DB not in sources and not targets[PAYLOADS_DB].exists():
            logger.error("Refusing restore of %s: neither the snapshot nor the store has a payloads.db", self.db_path)
            return False
        try:
            modes = {name: snapshot.stat().st_mode & _widest_mode(path) for name, path in targets.items()}
            with tempfile.TemporaryDirectory(prefix=".restore-", dir=self.db_path.parent) as work:
                record = self._with_floor(snapshot, floor, Path(work))
                projections = sources.get(PROJECTIONS_DB)
                if projections is not None and _one(projections, _PROJECTIONS_STORE_ID) != _one(snapshot, _STORE_ID):
                    projections = None

                def inside() -> None:
                    if before_publish is not None:
                        before_publish()
                    if PAYLOADS_DB in sources:
                        _add_bodies(sources[PAYLOADS_DB], targets[PAYLOADS_DB])

                _publish(record, targets[STATE_DB], inside)
                for name in sources:
                    with suppress(OSError):
                        targets[name].chmod(modes[name])
                if projections is not None:
                    _publish(projections, targets[PROJECTIONS_DB])
                else:
                    _remove(targets[PROJECTIONS_DB])              # derived: recreated empty, the jobs refill it
                    create_owner_only(targets[PROJECTIONS_DB])
                    with suppress(OSError):                       # before the open: the sidecars take the file's mode
                        targets[PROJECTIONS_DB].chmod(modes[PROJECTIONS_DB])
                    try:
                        self._create_projections()
                    except (sqlite3.Error, OSError) as exc:       # the record and the bodies are restored all the same
                        logger.warning("Restored %s, but it does not open yet: %s", self.db_path, exc)
        except _PrePublishFailed as exc:
            logger.error("Restore of %s stopped before publication: %s", self.db_path, exc)
            return False
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.error("SQLite restore of %s -> %s failed: %s", snapshot, self.db_path, exc)
            return False
        return True

    def _restore_file(self, snapshot: Path, before_publish: Optional[Callable[[], None]]) -> bool:
        """A single-file handle's restore (another Hermes SQLite file): the snapshot's pages into the file."""
        try:
            mode = snapshot.stat().st_mode & _widest_mode(self.db_path)
            _publish(snapshot, self.db_path, before_publish)
        except _PrePublishFailed as exc:
            logger.error("Restore of %s stopped before publication: %s", self.db_path, exc)
            return False
        except (sqlite3.Error, OSError, ValueError) as exc:
            logger.error("SQLite restore of %s -> %s failed: %s", snapshot, self.db_path, exc)
            return False
        with suppress(OSError):
            self.db_path.chmod(mode)
        return True

    @staticmethod
    def _with_floor(snapshot: Path, floor: int, work: Path) -> Path:
        """``snapshot`` itself when its epoch already reaches ``floor``; else a staged copy carrying an
        ``offline-restore`` epoch at ``floor``, so a restore never reuses an epoch the destination already began."""
        if floor <= _epoch(snapshot):
            return snapshot
        staged = work / STATE_DB
        if not _copy_db(snapshot, staged):
            raise OSError("Unable to stage a restore with a safe runtime epoch")
        with writer(staged) as conn:
            conn.execute(_RAISE_EPOCH, (floor, time.time()))
        return staged

    def restore_epoch_floor(self) -> int:
        """The newest runtime epoch of ``state.db`` on a read-only connection: 0 when the file or its epoch table is
        absent; ``OSError`` naming the transcript salvage when it cannot be read."""
        try:
            return _epoch(self.db_path)
        except (OSError, sqlite3.Error, ValueError) as exc:
            raise OSError(f"Cannot read the canonical runtime epoch at {self.db_path}{_SALVAGE}") from exc

    def session_row_counts(self) -> Optional[tuple[int, int]]:
        """``(sessions, messages)`` of ``state.db``; None (never zero) when unknown: no file, not a sqlite-v2 record,
        or unreadable."""
        if not self.db_path.is_file() or not _is_v2_state(self.db_path):
            return None
        try:
            with read_only(self.db_path) as conn:
                sessions = int(conn.execute(COUNT_SESSIONS).fetchone()[0])
                return sessions, int(conn.execute(COUNT_MESSAGES).fetchone()[0])
        except (sqlite3.Error, TypeError, ValueError):
            return None

    def session_row_count(self) -> int:
        """Every session row of ``state.db``, archived and hidden ones included, on a read-only connection; a failed
        read raises the typed store error carrying SQLite's message."""
        with translated(), read_only(self.db_path) as conn:
            return int(conn.execute(COUNT_SESSIONS).fetchone()[0])

    @staticmethod
    def has_runtime_ledger_rows(path: Path) -> bool:
        """Whether the sqlite-v2 ``state.db`` at ``path`` holds a turn or run ledger row; False when it is missing,
        unreadable or another kind of file (nothing an older release would trip on)."""
        path = Path(path)
        if not path.is_file() or not _is_v2_state(path):
            return False
        return bool(_one(path, _LEDGER_ROWS))

    @staticmethod
    def has_runtime_ledger_table(path: Path) -> bool:
        """Whether the file at ``path`` holds the runtime admission ledger table (``turns``), read on one ``mode=ro``
        connection; a database of another provider's layout raises ``PermanentStoreError`` (its ledger cannot be
        judged here), and an unreadable file raises the typed store error."""
        path = Path(path)
        with translated(), read_only(path) as conn:
            tables = {row[1] for row in conn.execute("PRAGMA main.table_list")}
            if not tables - {"sqlite_schema", "sqlite_master"}:
                return False
            application_id = conn.execute("PRAGMA application_id").fetchone()[0]
        if application_id != _ddl.STAMPS[STATE_DB].application_id:
            raise PermanentStoreError(f"{path} is not a sqlite-v2 state.db; its runtime ledger cannot be read here")
        return "turns" in tables

    @staticmethod
    def schema_version_of(path: Path, *, timeout_s: float) -> Optional[int]:
        """The first ``schema_version`` row of the file at ``path`` on one ``mode=ro`` connection waiting at most
        ``timeout_s`` for a lock; None for no row or a value that is not an integer, the store error otherwise."""
        with _file_read_errors(), read_only(Path(path), timeout=timeout_s) as conn:
            row = conn.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
        return row[0] if row and isinstance(row[0], int) else None

    @staticmethod
    def table_names_of(path: Path, *, timeout_s: float) -> frozenset[str]:
        """The ``type='table'`` names in the ``sqlite_master`` of the file at ``path`` on one ``mode=ro`` connection
        waiting at most ``timeout_s`` for a lock; an unreadable file raises the store error."""
        with _file_read_errors(), read_only(Path(path), timeout=timeout_s) as conn:
            return frozenset(row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'"))

    @staticmethod
    def state_compat_facts(path: Path, *, timeout_s: float = 5.0) -> dict[str, Any]:
        """``declared``, ``schema_version``, ``writer_raw`` and ``runtime_epoch`` of the file at ``path`` on one
        ``mode=ro`` snapshot transaction waiting at most ``timeout_s`` for a lock; never creates or migrates it
        (main 015b9aa2b08). A sqlite-v2 ``state.db`` answers its stamp's version and its newest epoch; any other file
        answers as legacy reads it, absent tables as empty markers and None."""
        with _file_read_errors(), read_only(Path(path), timeout=timeout_s) as conn:
            conn.execute("BEGIN DEFERRED")
            try:
                tables = {row[0] for row in conn.execute(
                    "SELECT lower(name) FROM sqlite_master WHERE type = 'table' "
                    "AND lower(name) IN ('state_meta', 'schema_version', 'runtime_epoch', 'epochs')")}
                declared, writer_raw = compat_facts(conn) if "state_meta" in tables else (frozenset(), None)
                if conn.execute("PRAGMA application_id").fetchone()[0] == _ddl.STAMPS[STATE_DB].application_id:
                    version = conn.execute("PRAGMA user_version").fetchone()[0]
                    epoch = conn.execute(_EPOCH).fetchone()[0] if "epochs" in tables else None
                else:
                    version = (conn.execute("SELECT MAX(version) FROM schema_version").fetchone()[0]
                               if "schema_version" in tables else None)
                    epoch = (conn.execute("SELECT epoch FROM runtime_epoch WHERE singleton = 1").fetchone()
                             if "runtime_epoch" in tables else None)
                    epoch = epoch[0] if epoch else None
            finally:
                with suppress(sqlite3.Error):
                    conn.execute("ROLLBACK")
        return {"declared": declared, "schema_version": version if type(version) is int else None,
                "writer_raw": writer_raw, "runtime_epoch": epoch if type(epoch) is int else None}

    @staticmethod
    def recover_transcripts(
        source: Path, output: Path, *, inspect_only: bool = False, work_dir: Optional[Path] = None,
        chunk_size: int = 1_000, progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
        allow_partial: bool = False,
    ) -> dict[str, Any]:
        """Salvage the readable rows of a damaged ``state.db`` at ``source`` into a new sqlite-v2 ``state.db`` at
        ``output`` without opening ``source`` itself (see :mod:`._recovery`)."""
        return _recovery.recover(Path(source), Path(output), inspect_only=inspect_only, work_dir=work_dir,
                                 chunk_size=chunk_size, progress_cb=progress_cb, allow_partial=allow_partial)
