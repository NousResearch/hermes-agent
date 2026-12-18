"""DoctorAdmin operations of the SQLite store admin: the file's holders, health probes, integrity and journal mode,
the exclusive repair guard and schema repair, each on the one ``state.db`` the handle was opened for."""

from __future__ import annotations

import logging
import sqlite3
import time
from contextlib import closing, contextmanager, suppress
from pathlib import Path
from typing import Any, Generator, Optional

from persistence.sqlite._schema_ddl import FTS_STALE_KEY
from persistence.sqlite._state.common import fts_rebuild_admission
from persistence.sqlite._state.dbfile import collect_state_db_stats, count_db_holders, iter_deleted_sqlite_sidecar_holders
from persistence.sqlite._state.holders import describe_holder_pid, foreign_state_db_holders, held_store_refusal, read_only_db_uri
from persistence.sqlite._state.repair import (
    _db_opens_cleanly, _exclusive_repair_db_guard, _install_integrity_check_lease, _live_writer_holds_db,
    repair_state_db_schema, state_db_has_structural_damage,
)
from persistence import PermanentStoreError, StoreContention
from persistence.core.admin import WRITE_PROBE_SKIPPED, RepairGuard
from sqlite_support import (
    _on_disk_journal_mode, _set_journal_mode_no_wait, is_sqlite_wal_reset_vulnerable, path_on_cross_vm_fs,
)

from .._backend import translated
from ._base import AdminFile

logger = logging.getLogger("gateway.lifecycle_ledger")

# Above this the snapshot copy a held store needs costs more than the probe is worth; should_fix still probes.
_WRITE_PROBE_SNAPSHOT_MAX_BYTES = 1 << 30

# The integrity check holds this phase's startup-watchdog lease (``_install_integrity_check_lease``).
_INTEGRITY_CHECK_LEASE_PHASE = "state_db_unclean_integrity_check"

# How long a search index rebuild waits for another process's write to finish before it gives up.
_FTS_INDEX_REBUILD_BUSY_S = 1.0
# SQLite instructions between two checks of the rebuild's time budget.
_FTS_INDEX_REBUILD_PROGRESS_OPS = 100

# SQLite file header: bytes 18 (write version) / 19 (read version) are 1 for rollback-journal, 2 for WAL.
_HEADER_VERSION_BYTES = {"delete": (1, 1), "wal": (2, 2)}
_MODE_BY_HEADER_VERSION = {v: k for k, v in _HEADER_VERSION_BYTES.items()}


def _header_mode(db_path: Path) -> str:
    """Journal mode as the on-disk header reports it (no SQLite connection is open in this process here)."""
    with open(db_path, "rb") as fh:
        head = fh.read(20)
    if len(head) < 20 or head[:16] != b"SQLite format 3\x00":
        return "not-a-database"
    return _MODE_BY_HEADER_VERSION.get((head[18], head[19]), f"unknown({head[18]}/{head[19]})")


def _refusal(target: str, current: str, *, on_cross_vm_fs: bool) -> Optional[str]:
    """Admission checks independent of holder discovery, which is enforced for every platform."""
    if current == "not-a-database" or current.startswith("unknown("):
        return (f"its file header reads {current}, so it is not a Hermes SQLite store this command can convert "
                "(pass --db PATH to point at one).")
    if target == "wal" and on_cross_vm_fs:
        return ("WAL shared memory silently corrupts on cross-VM filesystems (virtiofs/9p — Docker Desktop, "
                "OrbStack, Lima bind mounts). Keep this store on journal_mode=delete or move it to a native "
                "filesystem.")
    return None


def _watcher_mtime_ns(path: Path):
    """``st_mtime_ns`` of ``path``, or None when it cannot be stat'ed."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _newest_mtime_ns(paths) -> int | None:
    """Max ``st_mtime_ns`` across ``paths`` (unstat-able ignored); None when none stat'ed."""
    return max((m for m in map(_watcher_mtime_ns, paths) if m is not None), default=None)


def _check_rebuild_target(conn: sqlite3.Connection, name: str) -> None:
    """Refuse a name that is not one of the store's search indexes, and an index the store's own recovery owns."""
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ? AND sql LIKE 'CREATE VIRTUAL TABLE%fts5%'",
                    (name,)).fetchone() is None:
        raise ValueError(f"{name} is not a search index of this store")
    has_meta = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'state_meta'").fetchone()
    if has_meta and conn.execute("SELECT 1 FROM state_meta WHERE key IN (?, 'fts_rebuild_high_water', 'fts_rebuild_progress')",
                                 (FTS_STALE_KEY,)).fetchone():
        raise StoreContention("the store's own search index recovery is pending")
    # The older layout rebuilds from the index's own copy of the text: trust it only with one row per message.
    if conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (f"{name}_content",)).fetchone():
        missing = conn.execute(f"SELECT count(*) FROM messages m WHERE NOT EXISTS "
                               f"(SELECT 1 FROM {name}_content c WHERE c.id = m.id)").fetchone()[0]
        orphaned = conn.execute(f"SELECT count(*) FROM {name}_content c WHERE NOT EXISTS "
                                f"(SELECT 1 FROM messages m WHERE m.id = c.id)").fetchone()[0]
        if missing or orphaned:
            raise ValueError(f"{name}'s own copy of the text misses {missing} messages and has {orphaned} rows "
                             "with no message")


def _rebuild_fts_index_locked(conn: sqlite3.Connection, name: str, budget_s: float) -> float:
    """The body of :meth:`DoctorAdmin.rebuild_fts_index`; the caller holds the writer's lock and the rebuild authority.
    The budget starts here and covers the wait for the write lock, the rebuild and the commit."""
    budget_s = max(0.0, budget_s)
    started = time.monotonic()
    deadline = started + budget_s
    busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.execute(f"PRAGMA busy_timeout={int(min(_FTS_INDEX_REBUILD_BUSY_S, budget_s) * 1000)}")
    conn.set_progress_handler(lambda: time.monotonic() >= deadline, _FTS_INDEX_REBUILD_PROGRESS_OPS)
    too_slow = TimeoutError(f"rebuilding {name} needs more than {budget_s:g}s; rolled back")
    try:
        conn.execute("BEGIN IMMEDIATE")
        try:
            _check_rebuild_target(conn, name)  # inside the write transaction, so no other writer can change it first
            conn.execute(f"INSERT INTO {name}({name}) VALUES('rebuild')")
            if time.monotonic() >= deadline:
                raise too_slow
            conn.commit()
        except BaseException:
            conn.set_progress_handler(None, 0)
            conn.rollback()
            raise
    except sqlite3.OperationalError as exc:
        if time.monotonic() >= deadline and "interrupt" in str(exc).lower():
            raise too_slow from exc
        raise
    finally:
        conn.set_progress_handler(None, 0)
        with suppress(sqlite3.Error):
            conn.execute(f"PRAGMA busy_timeout={int(busy_ms)}")
    return time.monotonic() - started


class SQLiteRepairGuard(RepairGuard):
    """:class:`RepairGuard` on the exclusive repair connection."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def wal_checkpoint_passive(self) -> None:
        """Copy the WAL's committed frames into the database file without waiting on anyone."""
        with translated():
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)")


class DoctorAdmin(AdminFile):
    def stats(self) -> dict[str, Any]:
        """Best-effort, strictly read-only stats snapshot of the file; never raises."""
        return collect_state_db_stats(self.db_path)

    def holder_count(self) -> Optional[int]:
        """Distinct PIDs holding the file open (a lower bound); ``None`` on any error or other host."""
        return count_db_holders(self.db_path)

    def deleted_sidecar_holders(self) -> list[tuple[int, str]]:
        """Processes holding an unlinked ``-wal`` / ``-shm`` sidecar of the file."""
        return iter_deleted_sqlite_sidecar_holders(self.db_path)

    def foreign_holders(self) -> list[tuple[int, str]]:
        """Foreign holders of the file or one of its WAL sidecars; a scan failure is an unknown holder."""
        return foreign_state_db_holders(self.db_path)

    def held_refusal(self, *, command: str, force_hint: Optional[str] = "--force") -> Optional[str]:
        """Operator-facing refusal for structural maintenance while another process holds the file; ``None`` when
        the store is provably quiet."""
        return held_store_refusal(self.db_path, command=command, force_hint=force_hint)

    def live_writer_holds(self) -> bool:
        """True when another process (or a connection outside this call) still holds the file, or that cannot
        be ruled out."""
        return _live_writer_holds_db(self.db_path)

    def opens_cleanly(self) -> Optional[str]:
        """None when the file opens and passes the integrity, read and rolled-back write probes, else a reason."""
        return _db_opens_cleanly(self.db_path)

    def has_structural_damage(self) -> bool:
        """True when ``integrity_check`` names damage outside the FTS shadow tables."""
        return state_db_has_structural_damage(self.db_path)

    @contextmanager
    def exclusive_repair_guard(self) -> Generator[RepairGuard, None, None]:
        """Hold one connection that excludes every other opener of the file for the block, yielding the operations
        that run on it; ``StoreContention`` (chaining the SQLite or OS error) when exclusion cannot be taken."""
        with _exclusive_repair_db_guard(self.db_path) as (guard, guard_error):
            if guard is None:
                raise StoreContention(str(guard_error)) from guard_error
            yield SQLiteRepairGuard(guard)

    def session_row_count(self) -> int:
        """``COUNT(*)`` of every session row, read on one ``mode=ro`` connection; a failed read raises the store
        error carrying SQLite's message."""
        from hermes_cli.sqlite_safe_read import connect_tracked
        with translated(), closing(connect_tracked(read_only_db_uri(self.db_path), uri=True,
                                                   tracking_path=self.db_path)) as conn:
            return conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]

    def write_health_reason(self, *, should_fix: bool) -> Optional[str]:
        """FTS/write-health probe (a rolled-back BEGIN IMMEDIATE). Against a store a live writer holds,
        that probe is the second-writer class, so probe a read-only snapshot instead; a quiet
        store is probed in place. Returns the failure reason, None when healthy, or :data:`WRITE_PROBE_SKIPPED` when
        the held store is over 1 GB and ``should_fix`` is False. A failed snapshot copy raises the store error."""
        state_db_path = self.db_path
        if not _live_writer_holds_db(state_db_path):
            return _db_opens_cleanly(state_db_path)
        if not should_fix and state_db_path.stat().st_size > _WRITE_PROBE_SNAPSHOT_MAX_BYTES:
            return WRITE_PROBE_SKIPPED
        import tempfile
        with tempfile.TemporaryDirectory() as tmp, translated():
            snapshot = Path(tmp) / "state.db"
            from hermes_cli.sqlite_safe_read import connect_tracked
            src = connect_tracked(read_only_db_uri(state_db_path), uri=True, timeout=1.0, tracking_path=state_db_path)
            try:
                dest = sqlite3.connect(str(snapshot))  # health: allow HX015 -- temp snapshot this function owns
                try:
                    src.backup(dest)
                finally:
                    dest.close()
            finally:
                src.close()
            return _db_opens_cleanly(snapshot)

    def integrity_check(self, *, deadline_s: Optional[float] = None) -> str:
        """``"ok"``, ``"absent"``, or the first ``quick_check`` complaint. Never raises.

        ``quick_check(1)`` stops at the first problem (about 2s on a healthy 500MB store). Opened
        normally: a WAL store needs its -shm sidecar for read-only, and the PRAGMA writes nothing.
        Holds a phase-owned startup-watchdog lease for the check duration so a long healthy check
        on a huge store is not mistaken for a parked deadlock.

        ``deadline_s`` (optional): abort the scan once that many seconds elapse and
        return ``"check-incomplete: exceeded <N>s"``; ``None`` never aborts it.
        """
        return self.integrity_findings(deadline_s=deadline_s, limit=1)[0]

    def integrity_findings(self, *, deadline_s: Optional[float] = None, limit: int = 100, quick: bool = True) -> tuple[str, ...]:
        """``integrity_check`` with up to ``limit`` complaints, one entry each. ``quick=False`` runs the full
        ``PRAGMA integrity_check``, which also compares every index with its table. Never raises."""
        path = self.db_path
        if not path.exists():
            return ("absent",)
        deadline_at: Optional[float] = None
        if deadline_s is not None:
            try:
                deadline_at = time.monotonic() + max(0.0, float(deadline_s))
            except (TypeError, ValueError):
                deadline_at = None
        try:
            from hermes_cli.sqlite_safe_read import connect_tracked  # tracked: raw byte probes must see this reader

            with closing(connect_tracked(str(path), tracking_path=path)) as conn:
                _install_integrity_check_lease(conn, phase=_INTEGRITY_CHECK_LEASE_PHASE, deadline_at=deadline_at)
                pragma = "quick_check" if quick else "integrity_check"
                rows = conn.execute(f"PRAGMA {pragma}({max(1, int(limit))})").fetchall()
        except Exception as exc:  # health: allow BLE001 -- every failure is reported as a string; the check never raises
            if (deadline_at is not None and isinstance(exc, sqlite3.OperationalError)
                    and "interrupt" in str(exc).lower()):
                limit_s = max(0.0, float(deadline_s)) if deadline_s is not None else 0.0
                return (f"check-incomplete: exceeded {limit_s:g}s",)
            return (f"check-failed: {exc}",)
        return tuple(str(row[0]) for row in rows if row and row[0] is not None) or ("check-failed: no result",)

    def rebuild_fts_index(self, name: str, *, budget_s: float) -> float:
        """FTS5's own ``'rebuild'`` of one search index on the registry's writer for the file. The statement serves
        both layouts: an index that keeps its own copy of the text rebuilds from that copy, an external-content one
        from its source. Admitted like every full rebuild (``fts_rebuild_admission``), and refused while the store's
        own recovery owns the index: the stale breadcrumb, or the deferred backfill's markers."""
        from hermes_cli.sqlite_safe_read import connect_tracked

        # Checked read only first: opening a writer the registry does not hold yet runs the store's own recovery.
        with translated(), closing(connect_tracked(read_only_db_uri(self.db_path), uri=True, timeout=1.0,
                                                   tracking_path=self.db_path)) as conn:
            _check_rebuild_target(conn, name)
        with self._writer("rebuild_fts_index") as holder:
            holder._raise_if_db_corrupt(storage=True)
            with fts_rebuild_admission(holder.db_path) as admitted:
                if not admitted:
                    raise StoreContention(f"another process holds the search index rebuild authority for {self.db_path}")
                with holder._lock:
                    holder._raise_if_db_corrupt(storage=True)
                    holder._raise_if_db_replaced()
                    conn = holder._conn if holder._conn is not None else holder._reopen_after_close_locked(context="write")
                    return _rebuild_fts_index_locked(conn, name, budget_s)

    def journal_mode(self) -> Optional[str]:
        """On-disk journal mode via one ``PRAGMA journal_mode`` read on a short-lived
        connection (no lock outlives it); ``None`` when undeterminable. Never raises."""
        try:
            from hermes_cli.sqlite_safe_read import connect_tracked

            with closing(connect_tracked(str(self.db_path), timeout=1.0, tracking_path=self.db_path)) as conn:
                return _on_disk_journal_mode(conn) or None
        except Exception:
            logger.debug("Could not read state.db journal mode", exc_info=True)
            return None

    def set_journal_mode(self, mode: str, *, force: bool = False) -> tuple[str, str]:
        """Convert the file to journal mode *mode* (``delete`` or ``wal``) offline; returns the mode its header
        reported before and the mode it reports afterwards (the same mode twice when it already was *mode*).

        Refuses with ``StoreContention`` while any other process holds the file or a sidecar (``force`` waives only
        an incomplete holder scan, never a process the scan found), or when an opener appears between the holder
        scan and the switch (the pragma runs without waiting, so a live writer's uncheckpointed commits are never
        switched away); every other refusal (no file, unreadable or foreign header, WAL on a cross-VM filesystem or
        on a SQLite with the WAL-reset bug, a header that disagrees after the switch) is a ``PermanentStoreError``
        carrying the reason."""
        self._require_writable("set_journal_mode")
        target = mode
        db_path = self.db_path
        if not db_path.exists():
            raise PermanentStoreError(f"No database at {db_path} (nothing to convert).")
        try:
            current = _header_mode(db_path)
        except OSError as exc:
            raise PermanentStoreError(f"Cannot read {db_path}: {exc}") from exc
        if current == target:
            return current, current
        refusal = _refusal(
            target, current, on_cross_vm_fs=target == "wal" and path_on_cross_vm_fs(str(db_path))
        )
        if refusal:
            raise PermanentStoreError(f"Refusing to change the journal mode of {db_path}: {refusal}")
        if target == "wal" and is_sqlite_wal_reset_vulnerable():
            raise PermanentStoreError(
                f"Refusing to enable WAL: the linked SQLite {sqlite3.sqlite_version} has the WAL-reset bug "
                "(https://sqlite.org/wal.html#walresetbug). Upgrade to 3.51.3+ first.")
        holders = foreign_state_db_holders(db_path)
        if force:
            holders = [holder for holder in holders if holder[0] > 0]
        if holders:
            lines = [f"Refusing to change the journal mode of {db_path}: other processes hold it open "
                     "(a live switch would destroy their uncheckpointed commits). Stop them and re-run:"]
            lines += [f"    pid {pid} — {describe_holder_pid(pid) if pid > 0 else 'scan'}: {target_path}"
                      for pid, target_path in holders]
            raise StoreContention("\n".join(lines))
        # timeout=0: any opener that appeared between the scan and the flip makes the pragma fail with
        # 'database is locked' instead of sneaking the switch between a writer's transactions.
        try:
            from hermes_cli.sqlite_safe_read import connect_tracked
            conn = connect_tracked(str(db_path), timeout=0.0, isolation_level=None, tracking_path=db_path)
        except (OSError, sqlite3.Error) as exc:
            raise PermanentStoreError(f"Cannot open {db_path}: {exc}") from exc
        try:
            try:
                reported = _set_journal_mode_no_wait(conn, target.upper())
            except sqlite3.OperationalError as exc:
                raise StoreContention(
                    f"journal_mode={target.upper()} refused: {exc} (another opener appeared; nothing was changed)"
                ) from exc
        finally:
            conn.close()
        try:
            after = _header_mode(db_path)
        except OSError as exc:
            raise PermanentStoreError(f"Cannot re-read {db_path} after the switch: {exc}") from exc
        if after != target:
            raise PermanentStoreError(
                f"SQLite reported journal_mode={reported or '?'} but the file header reads {after}; not converted.")
        return current, after

    def repair_schema(self, *, backup: bool = True) -> dict[str, Any]:
        """Repair a malformed ``sqlite_master`` or FTS write corruption on a snapshot and copy the success back;
        returns ``{repaired, strategy, backup_path, error}`` (plus ``journal_mode_before`` on success)."""
        self._require_writable("repair_schema")
        with translated():
            return repair_state_db_schema(self.db_path, backup=backup)

    def change_stamp(self) -> Optional[int]:
        """Newest ``st_mtime_ns`` of the file and its ``-wal``; None when neither can be stat'ed."""
        db_path = self.db_path
        return _newest_mtime_ns((db_path, db_path.with_name(f"{db_path.name}-wal")))
