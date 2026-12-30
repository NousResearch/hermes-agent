"""DoctorAdmin operations of the sqlite-v2 store admin: holder scans, the health probes, the integrity check, the
journal mode, the exclusive repair connection, schema repair and the change stamp, each run over every file of the
store with the record's complaint first.

``projections.db`` is derived and rebuildable: its damage is reported (marked ``(rebuildable)``) but never counts as
structural damage of the store, and ``repair_schema`` repairs it by moving the damaged file aside and creating it empty
for the jobs to refill. A damaged ``state.db`` or ``payloads.db`` is salvaged offline with
``hermes sessions recover``.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Optional

from persistence import PermanentStoreError, StoreContention
from persistence.core import io_guard
from persistence.core.admin import WRITE_PROBE_SKIPPED, HealthCheckUnavailable, RepairGuard

from .. import _ddl, _registry, sql_registry
from .._backend import translated
from .._holder import JOURNAL_SIZE_LIMIT, StoreHolder, _is_corruption
from . import _holders, _integrity
from ._base import (
    COUNT_MESSAGES, COUNT_SESSIONS, PAYLOADS_DB, PROJECTIONS_DB, STATE_DB, AdminTarget, read_only, writer,
)

logger = logging.getLogger("hermes_state")

# Above this the snapshot copy a held store needs costs more than the probe is worth; ``should_fix`` still probes.
_WRITE_PROBE_SNAPSHOT_MAX_BYTES = 1 << 30
# VM instructions between the integrity check's deadline polls.
_PROGRESS_OPS = 100_000

_READ_STORE_ID = sql_registry.declare(
    "admin.probe.store", "admin", "SELECT store_id, file_generation FROM store WHERE singleton = 1")
# The rolled-back write probe of each file: a row in its smallest table, never committed.
_WRITE_PROBES = {
    STATE_DB: sql_registry.declare(
        "admin.probe.write.state", "admin",
        "INSERT INTO state_meta (key, value) VALUES ('sqlite_v2.admin.write_probe', '')"),
    PAYLOADS_DB: sql_registry.declare(
        "admin.probe.write.payloads", "admin",
        "INSERT INTO payloads (sha256, size, media_type, data, created_at) "
        "VALUES (printf('%064d', 0), 0, 'application/x-write-probe', x'', 0)"),
    PROJECTIONS_DB: sql_registry.declare(
        "admin.probe.write.projections", "admin", "INSERT INTO search_purge (docid) VALUES (-1)"),
}


def _mark(name: str, answer: str) -> str:
    """A sibling's complaint, prefixed with its name; projections.db's marked rebuildable."""
    if name == STATE_DB:
        return answer
    return f"{name}: {answer}" + (" (rebuildable)" if name == PROJECTIONS_DB else "")


def _file_mode(path: Path) -> Optional[str]:
    """``path``'s journal mode from its header (bytes 18/19 are 2 for WAL, 1 for a rollback journal); None when it
    is not a readable database header."""
    try:
        with open(path, "rb") as handle:
            head = handle.read(20)
    except OSError:
        return None
    if len(head) < 20 or head[:16] != b"SQLite format 3\x00":
        return None
    return {(2, 2): "wal", (1, 1): "delete"}.get((head[18], head[19]))


def _probe_write(path: Path, name: Optional[str]) -> Optional[str]:
    """Why a rolled-back write of ``path`` fails, None when it passes: ``BEGIN IMMEDIATE``, one insert into the
    file kind ``name``'s smallest table (a schema read for a file of no known kind), ROLLBACK."""
    io_guard.check_storage_io("write")
    try:
        with writer(path) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                if name is None:
                    conn.execute("PRAGMA main.table_list").fetchall()
                else:
                    conn.execute(_WRITE_PROBES[name])
            finally:
                conn.execute("ROLLBACK")
    except sqlite3.Error as exc:
        if not _is_corruption(exc) and "locked" in str(exc).lower():
            return HealthCheckUnavailable(f"{name or path.name}: write probe could not take the write lock: {exc}")
        return _mark(name or STATE_DB, f"write probe failed: {exc}")
    return None


def _store_opens(directory: Path) -> Optional[str]:
    """Why the store at ``directory`` does not open and read cleanly (stamps, schema, store ids, one read of the
    record, then a rolled-back write of each file), None when it does."""
    try:
        holder = StoreHolder(directory / STATE_DB, read_only=True, read_patience_s=1.0, check_drift=True)
        try:
            with holder.read() as conn:
                conn.execute(_READ_STORE_ID).fetchone()
        finally:
            holder.close()
    except sqlite3.Error as exc:
        if not _is_corruption(exc) and "locked" in str(exc).lower():
            return HealthCheckUnavailable(f"the store is locked; the open probe could not run: {exc}")
        return str(exc)
    for name in (STATE_DB, PAYLOADS_DB):                 # the probes above and below read almost none of the pages
        try:
            with read_only(directory / name) as conn:
                rows = _integrity.check(conn, limit=1)
        except sqlite3.Error as exc:
            return _mark(name, str(exc))
        if rows != ["ok"]:
            return _mark(name, str(rows[0]))
    for name in (STATE_DB, PAYLOADS_DB, PROJECTIONS_DB):
        reason = _probe_write(directory / name, name)
        if reason is not None:
            return reason
    return None


class V2RepairGuard(RepairGuard):
    """:class:`RepairGuard` on the exclusive repair connection of ``state.db``."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def wal_checkpoint_passive(self) -> None:
        with translated():
            self._conn.execute("PRAGMA wal_checkpoint(PASSIVE)").fetchone()


class DoctorAdmin(AdminTarget):
    def stats(self) -> dict[str, Any]:
        """Best-effort, read-only facts of the store: ``state.db``'s page facts, its WAL size, the session and message
        counts and the journal mode, plus ``files`` (each file's size, pages and WAL size) and ``fts_tables`` (whether
        each search table exists in ``projections.db``). Never raises; a fact that cannot be read is absent."""
        stats: dict[str, Any] = {"files": {}}
        for name, path in self.existing().items():
            facts: dict[str, Any] = {}
            try:
                facts["size_bytes"] = path.stat().st_size
                wal = path.with_name(path.name + "-wal")
                facts["wal_size_bytes"] = wal.stat().st_size if wal.exists() else 0
                with read_only(path) as conn:
                    for pragma in ("page_count", "page_size", "freelist_count"):
                        facts[pragma] = int(conn.execute(f"PRAGMA {pragma}").fetchone()[0])
                    facts["logical_size_bytes"] = facts["page_count"] * facts["page_size"]
                    if name == STATE_DB:
                        facts["journal_mode"] = str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower()
                        stats["sessions"] = int(conn.execute(COUNT_SESSIONS).fetchone()[0])
                        stats["messages"] = int(conn.execute(COUNT_MESSAGES).fetchone()[0])
                    if name == PROJECTIONS_DB:
                        present = {row[1] for row in conn.execute("PRAGMA table_list")}
                        stats["fts_tables"] = {table: table in present for table in ("search_msg", "search_trigram")}
            except (OSError, sqlite3.Error, TypeError, ValueError) as exc:
                facts["error"] = str(exc)
            stats["files"][name] = facts
        record = stats["files"].get(STATE_DB, {})
        for key in ("page_count", "page_size", "freelist_count", "logical_size_bytes", "wal_size_bytes",
                    "journal_mode"):
            if key in record:
                stats[key] = record[key]
        return stats

    def holder_count(self) -> Optional[int]:
        """The most processes holding any one file of the store (a lower bound on the store's holders); None when a
        scan cannot tell."""
        counts = [_holders.count_holders(path) for path in self.existing().values()]
        known = [count for count in counts if count is not None]
        return max(known, default=0) if len(known) == len(counts) else None

    def deleted_sidecar_holders(self) -> list[tuple[int, str]]:
        """Processes holding an unlinked or replaced ``-wal``/``-shm`` generation of any file of the store."""
        return [holder for path in self.files.values() for holder in _holders.deleted_sidecar_holders(path)]

    def foreign_holders(self) -> list[tuple[int, str]]:
        """Other processes holding any file of the store or a sidecar; a scan failure is an unknown holder (-1)."""
        return [holder for path in self.files.values() for holder in _holders.foreign_holders(path)]

    def held_refusal(self, *, command: str, force_hint: Optional[str] = "--force") -> Optional[str]:
        """The refusal text while another process holds any file of the store; None when every file is quiet."""
        holders = self.foreign_holders()
        if not holders:
            return None
        return _holders.refusal_text(self.db_path, holders, command=command, force_hint=force_hint)

    def live_writer_holds(self) -> bool:
        """True when another process holds a file of the store (or the scan cannot rule it out), or a live writable
        holder in this process writes it."""
        if not self.existing():
            return False
        return bool(self.foreign_holders()) or _registry.wal_active(self.db_path)

    def opens_cleanly(self) -> Optional[str]:
        """None when every file opens with its stamp and declared schema, the record reads, and a rolled-back write of
        each file passes; else the failure text (a single-file handle: its schema reads in a rolled-back write
        transaction). A probe that could not run (a lock held past the probe's patience) answers
        :class:`HealthCheckUnavailable`. A store with no ``state.db`` yet opens cleanly."""
        if self._absent():
            return None
        if self.db_path.name != STATE_DB:
            return _probe_write(self.db_path, None)
        return _store_opens(self.db_path.parent)

    def has_structural_damage(self) -> bool:
        """Whether ``state.db`` or ``payloads.db`` fails ``quick_check`` or cannot be opened as a database; damage
        confined to the rebuildable ``projections.db`` is not structural damage of the store."""
        for name, path in self.existing().items():
            if name == PROJECTIONS_DB:
                continue
            try:
                with read_only(path) as conn:
                    rows = _integrity.check(conn, limit=1)
            except sqlite3.Error as exc:
                if _is_corruption(exc):
                    return True
                continue
            if rows != ["ok"]:
                return True
        return False

    @contextmanager
    def exclusive_repair_guard(self) -> Generator[RepairGuard, None, None]:
        """Hold ``state.db`` in exclusive locking mode for the block, so no other connection reads or writes it;
        ``StoreContention`` (chaining the SQLite error) when another opener holds it."""
        io_guard.check_storage_io("write")
        try:
            conn = sqlite3.connect(str(self.db_path), timeout=0.0, isolation_level=None)
        except sqlite3.Error as exc:
            raise StoreContention(str(exc)) from exc
        try:
            try:
                conn.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}").fetchone()
                conn.execute("PRAGMA locking_mode = EXCLUSIVE")
                conn.execute("BEGIN EXCLUSIVE")
                conn.execute("COMMIT")
            except sqlite3.Error as exc:
                raise StoreContention(f"could not take {self.db_path} exclusively: {exc}") from exc
            yield V2RepairGuard(conn)
        finally:
            conn.close()

    def write_health_reason(self, *, should_fix: bool) -> Optional[str]:
        """Why a rolled-back write probe of the store fails, None when it passes. A store a live writer holds is probed
        on a consistent snapshot of its files, never in place (that would be a second writer); a held store over
        1 GB answers :data:`WRITE_PROBE_SKIPPED` unless ``should_fix``. A snapshot copy that fails on the source raises
        the typed store error; one that fails on the copy answers :class:`HealthCheckUnavailable`."""
        if self._absent():
            return None
        if not self.live_writer_holds():
            return self.opens_cleanly()
        size = sum(path.stat().st_size for path in self.existing().values())
        if not should_fix and size > _WRITE_PROBE_SNAPSHOT_MAX_BYTES:
            return WRITE_PROBE_SKIPPED
        with tempfile.TemporaryDirectory(prefix=".write-probe-", dir=self.db_path.parent) as work:
            directory = Path(work)
            for name, path in self.existing().items():
                with translated(), read_only(path) as src:
                    try:
                        dst = sqlite3.connect(str(directory / name))
                    except sqlite3.Error as exc:
                        return HealthCheckUnavailable(f"could not make the probe copy ({exc})")
                    try:
                        dst.execute(f"PRAGMA journal_size_limit = {JOURNAL_SIZE_LIMIT}").fetchone()
                        src.backup(dst)
                    finally:
                        dst.close()
            if self.db_path.name != STATE_DB:
                return _probe_write(directory / STATE_DB, None)
            return _store_opens(directory)

    def integrity_check(self, *, deadline_s: Optional[float] = None) -> str:
        """``"ok"`` when every file passes ``quick_check``, ``"absent"`` without a ``state.db``; else the first
        complaint (a sibling's prefixed with its name, ``projections.db``'s marked rebuildable). ``deadline_s`` bounds
        the whole check: past it the answer is ``"check-incomplete: exceeded <N>s"``. Never raises."""
        return self.integrity_findings(deadline_s=deadline_s, limit=1)[0]

    def integrity_findings(self, *, deadline_s: Optional[float] = None, limit: int = 100,
                           quick: bool = True) -> tuple[str, ...]:
        """Every complaint of the files' integrity check, up to ``limit``, marked as :meth:`integrity_check` marks
        them; ``("ok",)`` when every file is sound, ``("absent",)`` without a ``state.db``, or the single answer when
        a check could not run or finish. ``quick=False`` runs ``integrity_check``, which also compares every index with
        its table (main 2f1a58cf228). Never raises."""
        if not self.db_path.exists():
            return ("absent",)
        limit = max(1, int(limit))
        pragma = "quick_check" if quick else "integrity_check"
        deadline_at = None if deadline_s is None else time.monotonic() + max(0.0, float(deadline_s))
        findings: list[str] = []
        for name, path in self.files.items():
            if len(findings) >= limit:
                break
            if not path.exists():
                if name == PAYLOADS_DB:
                    findings.append(_mark(name, "absent"))
                continue
            try:
                with read_only(path) as conn:
                    if deadline_at is not None:
                        conn.set_progress_handler(lambda: int(time.monotonic() >= deadline_at), _PROGRESS_OPS)
                    rows = _integrity.check(conn, pragma, limit=limit - len(findings))
            except Exception as exc:  # health: allow BLE001 -- every failure is the check's text answer
                if deadline_at is not None and "interrupt" in str(exc).lower():
                    return (f"check-incomplete: exceeded {max(0.0, float(deadline_s or 0)):g}s",)
                return (_mark(name, f"check-failed: {exc}"),)
            if not rows or rows[0] is None:
                return (_mark(name, "check-failed: no result"),)
            findings.extend(_mark(name, str(row)) for row in rows if row is not None and str(row) != "ok")
        return tuple(findings[:limit]) or ("ok",)

    def journal_mode(self) -> Optional[str]:
        """``state.db``'s on-disk journal mode; None when it is absent or cannot be read. Never raises."""
        if not self.db_path.exists():
            return None
        try:
            with read_only(self.db_path) as conn:
                return str(conn.execute("PRAGMA journal_mode").fetchone()[0]).lower() or None
        except sqlite3.Error:
            logger.debug("Could not read the journal mode of %s", self.db_path, exc_info=True)
            return None

    def set_journal_mode(self, mode: str, *, force: bool = False) -> tuple[str, str]:
        """Switch to journal mode ``mode`` while no other process holds the files; returns ``state.db``'s mode (the
        one file's, on a single-file handle) before and after. A sqlite-v2 store runs in WAL only (its readers attach
        the siblings and its writers never checkpoint on close), so ``delete`` on a store is refused with
        ``PermanentStoreError``; a single-file handle (another Hermes SQLite file) takes either mode. ``force`` waives
        only an incomplete holder scan; a holder, or an opener racing the switch, raises ``StoreContention``."""
        self._require_writable("set_journal_mode")
        target = str(mode).lower()
        if target not in ("delete", "wal"):
            raise PermanentStoreError(f"Unknown journal mode {mode!r}: choose delete or wal")
        if target != "wal" and self.db_path.name == STATE_DB:
            raise PermanentStoreError(f"Refusing journal_mode={target} for {self.db_path}: a sqlite-v2 store runs in "
                                      "WAL mode only")
        if not self.db_path.exists():
            raise PermanentStoreError(f"No database at {self.db_path} (nothing to convert).")
        modes = {name: _file_mode(path) for name, path in self.existing().items()}
        unreadable = [name for name, found in modes.items() if found is None]
        if unreadable:
            raise PermanentStoreError(f"Refusing to change the journal mode of {self.db_path}: the header of "
                                      f"{unreadable[0]} is not a readable SQLite header")
        before = modes[STATE_DB] or target
        if all(found == target for found in modes.values()):
            return before, before
        holders = [holder for holder in self.foreign_holders() if not force or holder[0] > 0]
        if holders:
            raise StoreContention(_holders.refusal_text(self.db_path, holders, command="set-journal-mode",
                                                        force_hint=None))
        for name, found in modes.items():
            if found == target:
                continue
            try:
                with writer(self.files[name], timeout=0.0) as conn:
                    conn.execute(f"PRAGMA journal_mode = {target.upper()}").fetchone()
            except sqlite3.OperationalError as exc:
                raise StoreContention(f"journal_mode={target.upper()} refused on {name}: {exc} (another opener "
                                      "appeared; nothing else was changed)") from exc
        after = {name: _file_mode(path) for name, path in self.existing().items()}
        if any(found != target for found in after.values()):
            raise PermanentStoreError(f"journal_mode={target.upper()} did not take on every file of {self.db_path}")
        return before, target

    def repair_schema(self, *, backup: bool = True) -> dict[str, Any]:
        """Repair a store whose rebuildable ``projections.db`` is missing, malformed or damaged: move it (and its
        sidecars) aside as the backup and create it empty, for the jobs to refill from ``state.db``. Nothing to
        repair answers ``repaired: False`` with no error; damage in ``state.db`` or ``payloads.db`` answers an error
        naming the offline salvage, and either file at another schema version answers its version refusal. Refuses
        (an error in the report) while another process holds the store. Returns ``{repaired, strategy, backup_path,
        error}``."""
        self._require_writable("repair_schema")
        report: dict[str, Any] = {"repaired": False, "strategy": None, "backup_path": None, "error": None}
        damaged = self._damaged_files()
        if not damaged and self._projections_unusable():
            damaged = [PROJECTIONS_DB]
        if not damaged:
            return report
        if damaged != [PROJECTIONS_DB]:
            record = next(name for name in damaged if name != PROJECTIONS_DB)
            report["error"] = self._record_version_refusal() or (
                f"{record} is damaged; schema repair rebuilds only projections.db. Salvage the transcripts with "
                "`hermes sessions recover --source <state.db> --output <new-path>`")
            return report
        return self._rebuild_projections(report, backup=backup)

    def _rebuild_projections(self, report: dict[str, Any], *, backup: bool) -> dict[str, Any]:
        """Move ``projections.db`` aside (kept as ``backup_path`` when ``backup``) while no process holds the store and
        create it empty; the jobs refill it from ``state.db``."""
        refusal = self.held_refusal(command="repair", force_hint=None)
        if refusal is not None or _registry.wal_active(self.db_path):
            report["error"] = refusal or f"{self.db_path} is open in this process; close the store first"
            return report
        aside = self._move_projections_aside(keep=backup)
        try:
            self._create_projections()
        except sqlite3.Error as exc:                      # e.g. payloads.db is missing too, which nothing can rebuild
            report.update(error=str(exc), backup_path=None if aside is None else str(aside))
            return report
        report.update(repaired=True, strategy="rebuild_projections",
                      backup_path=None if aside is None else str(aside))
        return report

    def _record_version_refusal(self) -> Optional[str]:
        """The version refusal of the first record file (``state.db``, then ``payloads.db``) that carries its
        sqlite-v2 application id at another schema version; None when neither does. Read from the two header pragmas
        against the stamps, so a file at another version is never taken for a damaged one."""
        for name in (STATE_DB, PAYLOADS_DB):
            path = self.existing().get(name)
            if path is None:
                continue
            stamp = _ddl.STAMPS[name]
            try:
                with read_only(path) as conn:
                    app = conn.execute("PRAGMA application_id").fetchone()[0]
                    version = conn.execute("PRAGMA user_version").fetchone()[0]
            except sqlite3.Error:
                continue
            if app == stamp.application_id and version != stamp.user_version:
                return _ddl.version_refusal(name, version)
        return None

    def _damaged_files(self) -> list[str]:
        """The files of the store that fail to open as their kind or fail ``quick_check``, record first."""
        damaged = []
        for name, path in self.existing().items():
            try:
                with read_only(path) as conn:
                    _ddl.check_stamp(conn, name)
                    rows = _integrity.check(conn, limit=1)
                if rows != ["ok"]:
                    damaged.append(name)
            except _ddl.StoreKindMismatch:
                damaged.append(name)
            except sqlite3.Error as exc:
                if _is_corruption(exc) or "malformed" in str(exc).lower():
                    damaged.append(name)
        return damaged

    def _projections_unusable(self) -> bool:
        """Whether ``projections.db`` is missing beside a record, or lacks a declared table or column."""
        path = self.files.get(PROJECTIONS_DB)
        if path is None or self._absent():
            return False
        if not path.exists():
            return True
        with read_only(path) as conn:
            return _ddl.schema_drift(conn, PROJECTIONS_DB) is not None

    def _move_projections_aside(self, *, keep: bool) -> Optional[Path]:
        """Move ``projections.db`` and its sidecars to ``projections.db.damaged-<stamp>`` (deleted when ``keep`` is
        False); the path it was kept at, None when there was none to keep."""
        source = self.files[PROJECTIONS_DB]
        aside = source.with_name(f"{source.name}.damaged-{time.strftime('%Y%m%dT%H%M%S')}")
        kept = keep and source.exists()
        for suffix in ("", "-wal", "-shm"):
            path = source.with_name(source.name + suffix)
            if path.exists():
                if keep:
                    shutil.move(str(path), str(aside.with_name(aside.name + suffix)))
                else:
                    path.unlink()
        return aside if kept else None

    def change_stamp(self) -> Optional[int]:
        """Newest ``st_mtime_ns`` of ``state.db``, ``payloads.db`` and their WALs (the derived ``projections.db``
        changes without the content changing); None when none can be stat'ed."""
        stamps = []
        for name, path in self.files.items():
            if name == PROJECTIONS_DB:
                continue
            for candidate in (path, path.with_name(path.name + "-wal")):
                try:
                    stamps.append(candidate.stat().st_mtime_ns)
                except OSError:
                    continue
        return max(stamps, default=None)
