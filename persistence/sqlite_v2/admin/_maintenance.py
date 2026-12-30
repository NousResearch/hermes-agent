"""MaintenanceAdmin operations of the sqlite-v2 store admin: the schema check per file, the search-index merge and
VACUUM, the page facts the automatic VACUUM is gated on, and the cross-process auto-maintenance lock.

A sqlite-v2 store has one schema version, created whole by the writable open, and one search layout (contentless
FTS5 in ``projections.db``, fed off the turn path), so there is no schema catch-up and no layout rewrite to run: the
schema verbs report drift and the layout verbs compare the stored search tables with the declared ones.
"""

from __future__ import annotations

import logging
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Optional

from persistence import StoreContention, StoreReplaced
from persistence.core import io_guard

from .. import _ddl, sql_registry
from .._backend import translated
from ..projections import search_feeder
from . import _holders
from ._base import PROJECTIONS_DB, STATE_DB, read_only, writer
from ._doctor import DoctorAdmin

logger = logging.getLogger("hermes_state")

_SEARCH_TABLES = ("search_msg", "search_trigram")
_OPTIMIZE = {table: sql_registry.declare(f"admin.search.optimize.{table}", "admin",
                                         f"INSERT INTO {table} ({table}) VALUES ('optimize')")
             for table in _SEARCH_TABLES}
_SEARCH_SCHEMA = sql_registry.declare(
    "admin.search.schema", "admin",
    "SELECT name, sql FROM sqlite_schema WHERE type = 'table' AND name IN ('search_msg', 'search_trigram')",
    reason="admin: the schema table of one file, tens of rows, has no index", expect="SCAN sqlite_schema")
_VACUUM = sql_registry.declare("admin.vacuum", "admin", "VACUUM")
_LOCK_SUFFIX = ".auto-maintenance.lock"


def _declared_search_ddl() -> dict[str, str]:
    """The declared ``CREATE VIRTUAL TABLE`` text of each search table, whitespace-normalized."""
    out = {}
    for statement in _ddl.statements(PROJECTIONS_DB):
        for table in _SEARCH_TABLES:
            if statement.upper().startswith(f"CREATE VIRTUAL TABLE {table.upper()} "):
                out[table] = " ".join(statement.rstrip(";").split())
    return out


def _drift_reason(name: str, conn: sqlite3.Connection) -> Optional[str]:
    """``name``'s stamp mismatch or the first declared table or column it lacks, as text; None when it matches."""
    try:
        _ddl.check_stamp(conn, name)
    except _ddl.StoreKindMismatch as exc:
        return str(exc)
    missing = _ddl.schema_drift(conn, name)
    if missing is None:
        return None
    kind, _, what = missing.partition(" ")
    return f"{name}: no such {kind}: {what}"


def _lock_file(handle: Any, *, unlock: bool = False) -> None:
    """Take (non-blocking) or drop the auto-maintenance gate on ``handle``; never on a write path."""
    if os.name == "nt":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle.fileno(), fcntl.LOCK_UN if unlock else fcntl.LOCK_EX | fcntl.LOCK_NB)


class MaintenanceAdmin(DoctorAdmin):
    def schema_drift_reason(self) -> Optional[str]:
        """The first file whose stamp is not this provider's or that lacks a declared table or column
        (``"<file>: no such table: t"`` / ``"... column: t.c"``); None when every existing file matches. Read on
        ``mode=ro`` connections that never create or migrate a file; a read error raises its typed store error."""
        with translated():
            for name, path in self.existing().items():
                if path.stat().st_size == 0:
                    continue
                with read_only(path) as conn:
                    reason = _drift_reason(name, conn)
                if reason is not None:
                    return reason
        return None

    def repair_declarative_schema(self, *, backup: bool = True) -> dict[str, Any]:
        """Nothing to bring back for a store whose files match; drift in the rebuildable ``projections.db`` is repaired
        by rebuilding it (``repair_schema``); drift in ``state.db`` or ``payloads.db`` (a file another release or kind
        wrote) answers an error naming the migration. Returns ``{repaired, strategy, backup_path, error}``."""
        self._require_writable("repair_declarative_schema")
        report: dict[str, Any] = {"repaired": False, "strategy": None, "backup_path": None, "error": None}
        reason = self.schema_drift_reason()
        if reason is None:
            return report
        if not reason.startswith(f"{PROJECTIONS_DB}: "):
            report["error"] = self._record_version_refusal() or (
                f"{reason}; a sqlite-v2 store has one schema version: migrate a legacy store with "
                "`hermes sessions migrate-store`, or salvage it with `hermes sessions recover`")
            return report
        return self._rebuild_projections(report, backup=backup)

    def reconcile_drift_for_browse(self) -> bool:
        """False: a sqlite-v2 store has no schema catch-up to run before a read-only browse."""
        return False

    def fts_optimize_available(self) -> bool:
        """False: the search layout is the one this provider declares, and an index behind the stored messages is the
        background feeder's lag, not optimize work. A read-only handle never has work."""
        return False

    def optimize_fts_storage(self, *, progress_cb: Optional[Callable[[dict[str, Any]], None]] = None,
                             vacuum: bool = True) -> dict[str, Any]:
        """Merge each search index into one segment, then (``vacuum``) VACUUM ``projections.db`` to give the freed
        pages back; ``progress_cb`` runs between the steps. Returns ``{optimized, vacuumed}``."""
        self._require_writable("optimize_fts_storage")
        report: dict[str, Any] = {"optimized": 0, "vacuumed": False}
        if not self.db_path.exists() or self.db_path.name != STATE_DB:
            return report
        with self._writer("optimize_fts_storage") as holder:
            report["optimized"] = self._merge_search(holder)
            if progress_cb is not None:
                progress_cb({"phase": "optimized", "optimized": report["optimized"]})
            if vacuum:
                self._vacuum_file(holder, "projections")
                report["vacuumed"] = True
                if progress_cb is not None:
                    progress_cb({"phase": "vacuumed"})
        return report

    def fts_rebuild_interrupted(self) -> bool:
        """False: :meth:`rebuild_fts_indexes` empties the indexes and resets the feeder's cursor in one transaction,
        so a rebuild cut short leaves the ordinary feeder refilling them, with no saved progress to resume."""
        return False

    def rebuild_fts_indexes(self, *, restart: bool = True, expected_identity: Optional[tuple[int, int]] = None,
                            progress_cb: Optional[Callable[[dict[str, Any]], None]] = None) -> dict[str, Any]:
        """Refeed both search indexes of ``projections.db`` from the stored messages while the store stays in use,
        a batch per transaction under the projections job lease (``search_feeder.rebuild``; main 2f1a58cf228).
        ``StoreReplaced`` when ``state.db`` is not ``expected_identity`` (device, inode); ``StoreContention`` when
        another runner holds the lease. ``restart`` has nothing to choose: there is no saved progress to resume."""
        self._require_writable("rebuild_fts_indexes")
        try:
            stat = self.db_path.stat()
        except OSError:
            stat = None
        if stat is None or (expected_identity is not None and (stat.st_dev, stat.st_ino) != tuple(expected_identity)):
            raise StoreReplaced(f"{self.db_path} is not the file that was checked")
        with self._writer("rebuild_fts_indexes") as holder:
            rebuilt = search_feeder.rebuild(holder)
        if rebuilt != 2:
            raise StoreContention(f"another runner holds the search index rebuild authority for {self.db_path}")
        if progress_cb is not None:
            progress_cb({"phase": "rebuilt", "indexes": list(_SEARCH_TABLES)})
        return {"ok": True, "vacuumed": None}

    def fts_layout_drift(self) -> list[str]:
        """The search tables of ``projections.db`` whose stored definition differs from the declared one (a missing
        table included); empty without a ``projections.db``."""
        path = self.files.get(PROJECTIONS_DB)
        if path is None or not path.exists() or path.stat().st_size == 0:
            return []
        with translated(), read_only(path) as conn:
            stored = {name: " ".join(str(sql).split()) for name, sql in conn.execute(_SEARCH_SCHEMA).fetchall()}
        return [table for table, text in _declared_search_ddl().items() if stored.get(table) != text]

    def fts_storage_notice(self) -> dict[str, Any]:
        """What the optimize-storage notice reads: the layout drift, no inline index (the index is contentless), and
        no interrupted optimize (the merge runs in one transaction per index)."""
        return {"drift": self.fts_layout_drift(), "legacy_inline": False, "interrupted": False}

    def vacuum(self) -> int:
        """Merge the search indexes, then VACUUM every file of the store on the process's writers, each under its
        in-process write lock; returns the number of search indexes merged. Callers make sure no other process holds
        the store first (``vacuum_blockers``)."""
        self._require_writable("vacuum")
        if not self.db_path.exists() or self.db_path.name != STATE_DB:
            return 0
        with self._writer("vacuum") as holder:
            optimized = self._merge_search(holder)
            for key in ("payloads", "state", "projections"):
                self._vacuum_file(holder, key)
            return optimized

    @staticmethod
    def _merge_search(holder: Any) -> int:
        optimized = 0
        for table, sql in _OPTIMIZE.items():
            try:
                holder.write(lambda conn, sql=sql: conn.execute(sql), file="projections")
                optimized += 1
            except sqlite3.Error as exc:
                logger.warning("Search index optimize of %s before VACUUM failed: %s", table, exc)
        return optimized

    @staticmethod
    def _vacuum_file(holder: Any, key: str) -> None:
        """VACUUM one file on its writer under its in-process lock (no other write of this process interleaves); then,
        with the lock released, a TRUNCATE checkpoint (the rewrite goes through the WAL, which would otherwise keep
        the old size)."""
        io_guard.check_storage_io("write")
        with holder._locks[key]:
            holder._require_open()
            holder._writers[key].execute(_VACUUM)
        with writer(holder.paths[key]) as conn:
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()

    def _page_facts(self) -> Optional[list[tuple[int, int, int]]]:
        """``(page_count, page_size, freelist_count)`` of each existing file over ``mode=ro`` connections; None without
        a ``state.db`` or on a failed read."""
        files = self.existing()
        if STATE_DB not in files:
            return None
        facts: list[tuple[int, int, int]] = []
        try:
            for path in files.values():
                with read_only(path) as conn:
                    pages, page_size, free = (int(conn.execute(f"PRAGMA {pragma}").fetchone()[0])
                                              for pragma in ("page_count", "page_size", "freelist_count"))
                    facts.append((pages, page_size, free))
        except (sqlite3.Error, TypeError, ValueError) as exc:
            logger.debug("Could not read the page facts of %s: %s", self.db_path, exc)
            return None
        return facts

    def logical_size_bytes(self) -> Optional[int]:
        """``page_count * page_size`` summed over the files: the store's size once each WAL is checkpointed in."""
        facts = self._page_facts()
        return None if facts is None else sum(pages * size for pages, size, _free in facts)

    def freelist_ratio(self) -> Optional[float]:
        """Free pages over all pages of the store's files: what a VACUUM would give back; None when unreadable."""
        facts = self._page_facts()
        if facts is None:
            return None
        pages = sum(count for count, _size, _free in facts)
        return sum(free for _count, _size, free in facts) / pages if pages > 0 else 0.0

    def vacuum_blockers(self) -> tuple[tuple[int, str], ...]:
        """Every other process holding a file of the store: VACUUM and its TRUNCATE checkpoint must not run under
        them."""
        return tuple(holder for path in self.files.values() for holder in _holders.foreign_holders(path))

    def try_acquire_auto_maintenance_lock(self) -> Optional[Any]:
        """The non-blocking cross-process lock on ``<state.db>.auto-maintenance.lock`` for one automatic pass (the
        same lock file the legacy provider takes); None when another process holds it, so the pass is skipped."""
        lock_path = Path(f"{self.db_path}{_LOCK_SUFFIX}")
        try:
            handle = open(lock_path, "a+b")
        except OSError as exc:
            logger.warning("Could not open %s; skipping automatic maintenance: %s", lock_path, exc)
            return None
        try:
            _lock_file(handle)
        except OSError:
            handle.close()
            return None
        return handle

    def release_auto_maintenance_lock(self, handle: Any) -> None:
        """Release a lock :meth:`try_acquire_auto_maintenance_lock` returned."""
        try:
            _lock_file(handle, unlock=True)
        except OSError:
            logger.debug("Unlocking the auto-maintenance lock failed", exc_info=True)
        finally:
            handle.close()
