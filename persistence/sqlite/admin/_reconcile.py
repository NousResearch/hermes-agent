"""Additive state.db schema drift: detection, the one-shot browse reconcile, and explicit repair.

Drift (a declared table/column missing) is not corruption. Browsing catches an unowned store up
once, additive DDL only (:func:`reconcile_drift_for_browse`); ``hermes sessions repair`` reconciles
a protected snapshot so failed DDL never leaves the store partly upgraded or escalates into FTS
surgery (:func:`repair_declarative_schema`). Neither runs while a gateway owns the store.
"""
import contextlib
import json
import logging
import os
import re
import sqlite3
import threading
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

import hermes_constants

from persistence.sqlite._state.dbfile import _connect_tracked_db
from persistence.core.admin import BROWSE_RECONCILE_BUDGET_S, BROWSE_RECONCILE_PURPOSE
from persistence.core.errors import CorruptStoreError, DeclarativeDrift, PersistenceError

from .._schema import apply_declared_schema, declared_schema_drift, schema_read_probe_statements

# Main's logger name for reconciliation warnings.
logger = logging.getLogger("hermes_state_reconcile")


def schema_drift_reason(path: Path):
    """Return a missing declared table/column, not a corruption diagnosis."""
    with closing(_connect_tracked_db(path.resolve().as_uri() + '?mode=ro', uri=True, tracking_path=path)) as conn:
        return declared_schema_drift(conn, path.parent)


def _reconcile_snapshot(path, guard):
    from persistence.sqlite._state.repair import (
        _copy_database_snapshot, _db_opens_cleanly, _repair_conn,
        _repair_scratch_space_error, _unlink_db_triple,
    )

    scratch = path.with_name(path.name + '.reconcile-scratch')
    if error := _repair_scratch_space_error(path):
        raise RuntimeError(error)
    if error := _unlink_db_triple(scratch):
        raise RuntimeError(error)
    try:
        _copy_database_snapshot(path, scratch, source_connection=guard)
        with _repair_conn(scratch) as conn:
            _require_history_tables(conn)
            # The final probe fails closed if an additive change is not possible.
            apply_declared_schema(conn.cursor(), path.parent)
            conn.commit()
        if reason := schema_drift_reason(scratch):
            raise RuntimeError(f'schema reconciliation incomplete: {reason}')
        if reason := _db_opens_cleanly(scratch):
            raise RuntimeError(f'reconciled snapshot is unhealthy: {reason}')
        _copy_database_snapshot(scratch, path, destination_connection=guard)
    finally:
        if error := _unlink_db_triple(scratch):
            logger.warning('Could not remove reconciliation snapshot: %s', error)


def _require_history_tables(conn):
    tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if {'sessions', 'messages'} - tables:
        raise RuntimeError('canonical history tables are missing; use sessions recover, not additive reconciliation')


def _reconcile_locked(path, backup, report):
    from persistence.sqlite._state.repair import (
        _backup_db_file, _db_opens_cleanly, _exclusive_repair_db_guard,
        _live_writer_holds_db,
    )

    if _live_writer_holds_db(path):
        raise RuntimeError('a live writer still holds state.db; stop it and retry')
    with closing(_connect_tracked_db(path.resolve().as_uri() + '?mode=ro', uri=True, tracking_path=path)) as conn:
        _require_history_tables(conn)
    if schema_drift_reason(path) is None:
        report.update(repaired=True, strategy='already_healthy')
        return
    # Additive repair is not a substitute for corruption recovery.
    if reason := _db_opens_cleanly(path):
        raise RuntimeError(reason)
    if backup:
        bpath, error = _backup_db_file(path)
        if bpath is None:
            raise RuntimeError(f'pre-repair backup refused: {error}')
        report['backup_path'] = str(bpath)
    with _exclusive_repair_db_guard(path) as (guard, error):
        if guard is None:
            raise RuntimeError(f'could not acquire exclusive state.db repair ownership: {error}')
        _reconcile_snapshot(path, guard)
        report.update(repaired=True, strategy='reconcile_declarative_schema')


# Browse-time reconcile. A store whose tables/columns lag SCHEMA_SQL is not corrupt: a writable
# open would catch it up, but an idle profile with no gateway never gets one, so every read-only
# surface (sidebar, /api/sessions/<id>/messages?profile=) lost its whole history.
# Catch it up ONCE, additive DDL only, in one short transaction, and only while holding that
# profile's gateway runtime lock. When a gateway owns the store it is the only writer: refuse
# by name with the remedy instead of becoming a second one.
#
# The full integrity scan is read-only and scales with file size, so it runs BEFORE the lock, on the
# same 3 s budget (BROWSE_INTEGRITY_BUDGET_S); a gateway booting meanwhile simply takes the lock. A
# store too large to verify and catch up in that budget is refused with a retryable 503 that names
# `hermes sessions repair` (repair_declarative_schema: same additive catch-up, no time limit). The
# scan is tied to the file's (size, mtime) signature: if the store changed by the time the lock is
# held, the scan no longer vouches for it and nothing is written. Under the lock only the cheap drift
# re-check and the DDL run, cut off by BROWSE_RECONCILE_BUDGET_S (a sqlite progress handler; the DDL
# rolls back). Busy waiting does not run the progress handler, so each connection's busy timeout is
# capped at the remaining budget. Gateway boot waits this budget out (gateway.run_bootstrap).
BROWSE_INTEGRITY_BUDGET_S = BROWSE_RECONCILE_BUDGET_S
_BUDGET_PROGRESS_OPS = 1000


def canonical_home(home: Path) -> Path:
    return Path(os.path.normcase(str(Path(home).expanduser().resolve())))


def _canonical_hermes_home(path: Path | str) -> Path:
    """Stable absolute HERMES_HOME path for persisted identity data."""
    return Path(path).expanduser().resolve(strict=False)


def _same_hermes_home(left: Path | str, right: Path | str) -> bool:
    """Compare HERMES_HOME paths with the host platform's case semantics."""
    left_c = os.path.normcase(str(_canonical_hermes_home(left)))
    return left_c == os.path.normcase(str(_canonical_hermes_home(right)))


_PROFILE_LABEL_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def _profile_label_for_home(home: Path | str) -> Optional[str]:
    """Best-effort label: ``<root>/profiles/<name>`` -> name, root home -> "default", else None."""
    try:
        canonical = _canonical_hermes_home(home)
    except Exception:  # health: allow BLE001 -- a home that cannot be canonicalized has no label
        return None
    if canonical.parent.name == "profiles" and _PROFILE_LABEL_RE.match(canonical.name):
        return canonical.name
    default_homes = (hermes_constants.get_default_hermes_root, hermes_constants._get_platform_default_hermes_home)
    for default_home in default_homes:
        with contextlib.suppress(Exception):
            if _same_hermes_home(canonical, default_home()):
                return "default"
    return None


def _read_json_file(path: Path, *, bare_pid_ok: bool = False) -> Optional[dict[str, Any]]:
    """JSON object at ``path``, or None when absent/empty/unreadable/invalid. ``bare_pid_ok`` also
    accepts legacy bare-integer PID files as ``{"pid": N}``."""
    try:
        raw = path.read_text(encoding="utf-8-sig").strip()
    except (OSError, UnicodeDecodeError):
        # OSError: file vanished or permission flipped between exists() and
        # read. UnicodeDecodeError: file holds non-UTF-8 / binary garbage
        # (a truncated or clobbered status file). Either way it's unusable.
        return None
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        payload = None
        if bare_pid_ok:
            with contextlib.suppress(ValueError):
                payload = int(raw)
    if bare_pid_ok and isinstance(payload, int):
        return {"pid": payload}
    return payload if isinstance(payload, dict) else None


def _repair_command(home: Path) -> str:
    """The `hermes sessions repair` invocation that targets *home* (no time limit, additive only)."""
    label = _profile_label_for_home(home)
    if label == 'default':
        return 'hermes sessions repair'
    if label:
        return f'hermes -p {label} sessions repair'
    return f'HERMES_HOME={home} hermes sessions repair'


def _owner_remedy(home: Path) -> tuple[str, str]:
    label = _profile_label_for_home(home)
    if label and label != 'default':
        return label, f'hermes -p {label} gateway restart'
    return label or str(home), 'hermes gateway restart'


def _owning_gateway_restart(home: Path) -> str:
    """Restart command for the gateway that holds *home*'s lock. A multiplexer launched from another
    home (usually the default) records that home in ``hermes_home``; `hermes -p <named> gateway
    restart` is refused there ("Manage the host gateway instead"), so name the owner's own command."""
    record = _read_json_file(canonical_home(home) / 'gateway.lock', bare_pid_ok=True) or {}
    owner_home = record.get('hermes_home')
    if isinstance(owner_home, str) and owner_home and canonical_home(Path(owner_home)) != canonical_home(home):
        return _owner_remedy(Path(owner_home))[1]
    return _owner_remedy(home)[1]


def _lockless_gateway_holder(path: Path) -> str | None:
    """A Hermes gateway process holding *path* open without this profile's gateway.lock: a pre-v0.22.1
    multiplexer serves named profiles without reserving their per-profile lock, so the lock alone
    misses it. Only holders whose command line is a Hermes ``gateway`` run count; plain readers
    (Desktop, sibling browses, CLI reads) are not owners. Returns a description, else None."""
    from persistence.sqlite._state.holders import _looks_like_hermes, _read_proc_argv, describe_holder_pid, foreign_state_db_holders
    for pid, _target in foreign_state_db_holders(path):
        if pid <= 0:
            continue
        argv = _read_proc_argv(pid)
        if argv is None:
            try:
                import psutil
                argv = psutil.Process(pid).cmdline() or None
            except (ImportError, OSError, psutil.Error):  # gone, denied, or no psutil: not provably ours
                argv = None
        if argv and _looks_like_hermes(argv) and 'gateway' in argv[1:]:
            return describe_holder_pid(pid)
    return None


class BrowseBudgetExceeded(RuntimeError):
    """The browse reconcile could not finish inside BROWSE_RECONCILE_BUDGET_S; nothing was written."""


class _Budget:
    """One monotonic deadline for everything a browse does while holding ``gateway.lock``."""

    def __init__(self, seconds: float):
        import time
        self._clock = time.monotonic
        self.deadline = self._clock() + seconds
        self.expired = False

    def remaining(self) -> float:
        return max(self.deadline - self._clock(), 0.0)

    def busy_timeout(self) -> float:
        return max(self.remaining(), 0.05)

    def arm(self, conn) -> None:
        def progress():
            if self._clock() >= self.deadline:
                self.expired = True
                return 1  # sqlite raises OperationalError('interrupted'); the caller rolls back
            return 0
        conn.set_progress_handler(progress, _BUDGET_PROGRESS_OPS)

    def check(self) -> None:
        if self.expired or self.remaining() <= 0:
            self.expired = True
            raise BrowseBudgetExceeded('browse schema catch-up exceeded its time budget')


def _apply_additive_schema(path: Path, budget: _Budget | None = None) -> None:
    """Missing SCHEMA_SQL tables and columns, in ONE ``BEGIN IMMEDIATE`` transaction.

    No data migration, no FTS work, no schema_version stamp (that stays the owner's: the
    version gates data migrations this path does not run). Every statement is additive and
    idempotent. The declared shape is verified inside the transaction before COMMIT: a column
    the shared reconciler could not add (it logs and continues) or an expired budget rolls the
    store back to exactly what it was, never a partial upgrade."""
    from persistence.sqlite._state.repair import _reapply_durability_barriers, _schema_not_built

    budget = budget or _Budget(BROWSE_RECONCILE_BUDGET_S)
    budget.check()
    with closing(_connect_tracked_db(path, tracking_path=path, timeout=budget.busy_timeout(),
                                     isolation_level=None)) as conn:
        _reapply_durability_barriers(conn)
        budget.arm(conn)
        conn.execute('BEGIN IMMEDIATE')
        try:
            cursor = conn.cursor()
            apply_declared_schema(cursor, path.parent)
            # Postcondition, still inside the transaction: every declared table/column resolves.
            for statement in schema_read_probe_statements(path.parent):
                try:
                    cursor.execute(statement).fetchone()
                except sqlite3.OperationalError as exc:
                    if _schema_not_built(exc):
                        raise DeclarativeDrift(str(exc)) from exc
                    raise
            budget.check()
            conn.execute('COMMIT')
        except BaseException as exc:
            with contextlib.suppress(sqlite3.Error):
                conn.execute('ROLLBACK')
            if budget.expired and isinstance(exc, sqlite3.OperationalError):
                raise BrowseBudgetExceeded('browse schema catch-up exceeded its time budget') from exc
            raise


_BROWSE_SIBLING_POLL_S = 0.1


class _LaggingStoreDamaged(CorruptStoreError):
    """The lagging store is also damaged: browsing must not write DDL into it. Worded like sqlite's
    own malformed-image error so every caller maps it to the corrupt-store status (``hermes doctor``)."""

    def __init__(self, detail: str):
        super().__init__(f'database disk image is malformed (integrity_check: {detail})')


def _integrity_problem(path: Path, budget: _Budget | None):
    """``PRAGMA integrity_check`` on a read-only connection under *budget* (None: no time limit): None
    when ``ok``, else the first problems. Full integrity_check, not quick_check: quick_check skips
    index-vs-table content, so an index with the right entry count but the wrong keys passes it. Raises
    :class:`BrowseBudgetExceeded` when the scan cannot finish in time (fail closed: no write)."""
    if budget is not None:
        budget.check()
    timeout = {} if budget is None else {'timeout': budget.busy_timeout()}
    try:
        with closing(_connect_tracked_db(path.resolve().as_uri() + '?mode=ro', uri=True, tracking_path=path,
                                         **timeout)) as conn:
            if budget is not None:
                budget.arm(conn)
            rows = conn.execute('PRAGMA integrity_check(3)').fetchall()
    except sqlite3.DatabaseError as exc:
        if budget is not None and budget.expired:
            raise BrowseBudgetExceeded('integrity check exceeded the browse time budget') from exc
        from storage_errors import is_malformed_db_error
        if is_malformed_db_error(exc):
            return str(exc)
        raise
    if budget is not None:
        budget.check()
    problems = [str(r[0]) for r in rows if r and str(r[0]).lower() != 'ok']
    return '; '.join(problems[:3]) or None


def _store_signature(path: Path):
    """(size, mtime_ns) of the main file and its WAL: any committed write changes one of them."""
    out = []
    for p in (path, path.with_name(path.name + '-wal')):
        try:
            st = p.stat()
            out.append((st.st_size, st.st_mtime_ns))
        except FileNotFoundError:
            out.append(None)
    return tuple(out)


_scan_guard = threading.Lock()
_scan_locks: dict[str, threading.Lock] = {}
# Signatures whose integrity scan could not finish inside BROWSE_INTEGRITY_BUDGET_S. A sidebar polls
# every few seconds; rescanning a multi-GB file on each poll only burns I/O for the same answer.
_scan_too_slow: dict[str, tuple] = {}


def _path_scan_lock(path: Path) -> threading.Lock:
    key = str(path.resolve())
    with _scan_guard:
        return _scan_locks.setdefault(key, threading.Lock())


class _SiblingStillBusy(RuntimeError):
    """Another browse/maintenance holder kept gateway.lock past its own budget; carries the drift."""


@contextlib.contextmanager
def _reserving(home: Path):
    """``exclusive_maintenance`` for a browse. A lock this user cannot open at all (a root-run
    gateway's) is not drift and not a crash: refuse by name with its recovery text."""
    from gateway.runtime_ownership import exclusive_maintenance
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(exclusive_maintenance([home], purpose=BROWSE_RECONCILE_PURPOSE))
        except OSError as exc:
            raise DeclarativeDrift(
                f'Session store is behind this Hermes version, but its gateway.lock cannot be used '
                f'({exc}); nothing was changed.') from exc
        yield


@contextlib.contextmanager
def _reserve_for_ddl(home: Path, path: Path, owned):
    """Hold gateway.lock for the DDL. A sibling holder (another browse's flock probe or DDL, never a
    gateway) is retried, bounded by its own budget, rather than waited on passively: a probe holds
    the lock for no work and a sibling's DDL finishes inside BROWSE_RECONCILE_BUDGET_S. Yields True
    when the store is already current (nothing to do). Raises ``owned(drift)`` when a gateway turns
    out to own it, and :class:`_SiblingStillBusy` past the bound."""
    import time
    from gateway.runtime_ownership import OwnershipConflict, live_runtime_owner
    deadline = time.monotonic() + BROWSE_RECONCILE_BUDGET_S + 0.5
    with contextlib.ExitStack() as stack:
        while True:
            try:
                stack.enter_context(_reserving(home))
                break
            except OwnershipConflict as exc:
                pending = schema_drift_reason(path)
                if pending is None:
                    break  # a sibling caught it up; the re-check below yields True without the lock
                if live_runtime_owner(home) is not None:
                    raise owned(pending) from exc
                if time.monotonic() >= deadline:
                    raise _SiblingStillBusy(pending) from exc
                time.sleep(_BROWSE_SIBLING_POLL_S)
        # Re-check (under the lock when held): a gateway that started and released between probes,
        # or a sibling browse, may already have caught the store up.
        yield schema_drift_reason(path) is None


def _verify_clean_before_lock(path: Path, too_slow, *, unbudgeted: bool = False):
    """The pre-lock phase of the browse catch-up: a full read-only integrity scan OUTSIDE gateway.lock
    (it may be slow on a large store and must never block a gateway boot). Returns the file signature
    the scan vouches for. Raises :class:`CorruptStoreError` for a damaged store (latched, so polls do
    not rescan it) and ``too_slow()`` when the scan cannot finish in its budget (remembered for the
    same signature, so a polling sidebar does not rescan a multi-GB file every few seconds).
    ``unbudgeted`` scans with no time limit, so ``too_slow`` is never called."""
    from persistence.sqlite._state.health import STORAGE_CORRUPT, mark_storage_corrupt, storage_corrupt_reason, storage_state
    if storage_state(path) == STORAGE_CORRUPT:
        raise _LaggingStoreDamaged(storage_corrupt_reason(path) or 'latched corrupt')
    key = str(path.resolve())
    signature = _store_signature(path)
    if not unbudgeted and _scan_too_slow.get(key) == signature:
        raise too_slow()
    try:
        problem = _integrity_problem(path, None if unbudgeted else _Budget(BROWSE_INTEGRITY_BUDGET_S))
    except BrowseBudgetExceeded as exc:
        _scan_too_slow[key] = signature
        raise too_slow() from exc
    if problem:
        # A failing column probe hides damage elsewhere in the file: additive DDL is not
        # corruption recovery, so never write into a store that is not verified clean.
        mark_storage_corrupt(path, problem)
        raise _LaggingStoreDamaged(problem)
    return signature


def reconcile_drift_for_browse(path: Path) -> bool:
    """Catch a lagging store up for a read-only browse; True when DDL ran, False when already current.

    Raises :class:`DeclarativeDrift` (``owned=True`` when a running gateway owns the store)
    with a user-facing detail naming the drift and the remedy, and :class:`CorruptStoreError`
    when the lagging store is also damaged. Never touches a store missing its history tables:
    recreating them empty would hide lost sessions."""
    from gateway.runtime_ownership import OwnershipConflict, live_runtime_owner

    reason = schema_drift_reason(path)
    if reason is None:
        return False
    with closing(_connect_tracked_db(path.resolve().as_uri() + '?mode=ro', uri=True, tracking_path=path)) as conn:
        try:
            _require_history_tables(conn)
        except RuntimeError as exc:
            raise DeclarativeDrift(
                f'Session store is missing its history tables ({reason}); this is not upgrade drift. '
                'Run `hermes sessions recover`.') from exc
    home = path.parent
    label, _ = _owner_remedy(home)

    def owned(drift, holder=None):
        restart = 'hermes gateway restart' if holder else _owning_gateway_restart(home)
        who = f' ({holder})' if holder else ''
        return DeclarativeDrift(
            f"Session store for profile '{label}' is behind this Hermes version ({drift}), and a "
            f'running gateway owns it{who}, so browsing will not write to it. Restart that gateway '
            f'(`{restart}`) to bring the store up to date.', owned=True)

    def too_slow():
        # A gateway that booted while browse was verifying the store is the real answer: name it.
        if live_runtime_owner(home) is not None:
            return owned(reason)
        # Otherwise no gateway owns the store: never tell the user to restart one that is not
        # running. The repair path has no time limit.
        return DeclarativeDrift(
            f"Session store for profile '{label}' is behind this Hermes version ({reason}) and is too "
            f'large to verify and update within {BROWSE_RECONCILE_BUDGET_S:.0f}s while browsing. Your '
            f'history is untouched: nothing was changed and the list was not cleared. Run '
            f'`{_repair_command(home)}` to bring it up to date (it has no time limit), then reload.')

    # A gateway already owns it: never scan or write, refuse by name at once. Probe the flock itself
    # (a record left by a released holder still names a live PID), holding it for no work at all.
    try:
        with _reserving(home):
            pass
    except OwnershipConflict as exc:
        if live_runtime_owner(home) is not None:
            raise owned(reason) from exc
    if holder := _lockless_gateway_holder(path):
        raise owned(reason, holder)
    with _path_scan_lock(path):  # one scan per store per process; concurrent polls wait for it
        if schema_drift_reason(path) is None:
            return False
        signature = _verify_clean_before_lock(path, too_slow)
        try:
            with _reserve_for_ddl(home, path, owned) as current:
                if current:
                    return False
                budget = _Budget(BROWSE_RECONCILE_BUDGET_S)
                if holder := _lockless_gateway_holder(path):  # a legacy gateway started during the scan
                    raise owned(reason, holder)
                if _store_signature(path) != signature:
                    # Written since the scan (a gateway that came and went): the scan no longer
                    # vouches for these bytes. Refuse; the next browse scans the new state.
                    raise DeclarativeDrift(
                        f"Session store for profile '{label}' changed while browsing verified it "
                        f'({reason}); nothing was changed. Retry in a moment; the list was not cleared.')
                def not_writable(why):
                    return DeclarativeDrift(
                        f"Session store for profile '{label}' is behind this Hermes version ({reason}), "
                        f'but {why} is not writable by this user, so browsing cannot add the missing '
                        f'tables/columns; nothing was changed. Fix the permissions, then reload.')
                # The shared column reconciler logs a readonly ALTER failure and continues, so check
                # first: the file plus its directory (SQLite creates its journal/WAL beside it).
                for target in (path, path.parent):
                    if not os.access(target, os.W_OK):
                        raise not_writable(str(target))
                try:
                    _apply_additive_schema(path, budget)
                except sqlite3.OperationalError as exc:
                    if 'readonly' in str(exc).lower():
                        raise not_writable(str(path)) from exc
                    raise
                except DeclarativeDrift as exc:
                    raise DeclarativeDrift(
                        f"Session store for profile '{label}' is behind this Hermes version and could not "
                        f'be caught up ({exc}); nothing was changed. Run `hermes sessions repair` for that '
                        'profile.') from exc
        except BrowseBudgetExceeded as exc:
            raise too_slow() from exc
        except _SiblingStillBusy as exc:
            raise DeclarativeDrift(
                f"Session store for profile '{label}' is being brought up to date by another Hermes "
                f'process ({exc}). Retry in a moment; the list was not cleared.') from exc
    if after := schema_drift_reason(path):
        raise DeclarativeDrift(
            f"Session store for profile '{label}' is behind this Hermes version and could not be "
            f'caught up ({after}). Run `hermes sessions repair` for that profile.')
    logger.warning(
        'state.db at %s lagged SCHEMA_SQL (%s); added the missing tables/columns for browsing', path, reason)
    return True


# The idle-store upgrade retries its locked phase: a sibling holding the lock, a DDL cut off by its budget, another
# connection holding SQLite's write lock or a commit landing after the scan are transient. Each attempt releases the
# lock, so a booting gateway never waits longer than for one browse.
_UPGRADE_ATTEMPTS = 3
_UPGRADE_RETRY_PAUSE_S = 0.5


class _ChangedAfterScan(RuntimeError):
    """The store's bytes moved between its integrity scan and the lock; the scan no longer vouches for them."""


def upgrade_declarative_schema(path: Path) -> dict[str, Any]:
    """Bring an idle store's declared tables and columns up to date: ``{'upgraded': bool, 'error': str | None}``.

    The browse catch-up's two phases for a caller that can wait (backend startup, ``hermes update``). The full
    integrity scan runs outside every lock with no time limit, and a damaged store is reported, never written. Then,
    under the profile's gateway runtime lock with the browse purpose, the drift re-check and the additive DDL run
    inside BROWSE_RECONCILE_BUDGET_S, so a gateway booting meanwhile waits no longer than it waits for a browse. That
    locked phase is tried up to _UPGRADE_ATTEMPTS times, releasing the lock in between, and a store written since its
    scan is scanned again first. Nothing is written when a running or lockless legacy gateway owns the store, when the
    store lacks its history tables, or when every attempt fails; ``error`` names why. No backup copy and no
    schema_version stamp: the DDL is additive and rolls back whole."""
    report: dict[str, Any] = {'upgraded': False, 'error': None}
    try:
        report['upgraded'] = _upgrade_idle_store(path)
    except (PersistenceError, RuntimeError, OSError, sqlite3.Error) as exc:
        report['error'] = str(exc)
    return report


def _upgrade_idle_store(path: Path) -> bool:
    import time
    from gateway.runtime_ownership import OwnershipConflict, live_runtime_owner
    from storage_errors import is_sqlite_lock_error

    reason = schema_drift_reason(path)
    if reason is None:
        return False
    with closing(_connect_tracked_db(path.resolve().as_uri() + '?mode=ro', uri=True, tracking_path=path)) as conn:
        _require_history_tables(conn)
    home = path.parent

    def owned(drift, holder=None):
        who = f' ({holder})' if holder else ''
        return DeclarativeDrift(f'a running gateway owns the store{who}; it brings the schema up to date ({drift})',
                                owned=True)

    try:
        with _reserving(home):
            pass
    except OwnershipConflict as exc:
        if live_runtime_owner(home) is not None:
            raise owned(reason) from exc
    signature = None
    for attempt in range(1, _UPGRADE_ATTEMPTS + 1):
        if signature is None or _store_signature(path) != signature:
            if schema_drift_reason(path) is None:
                return False  # a sibling or this process's own catch-up got there first
            signature = _verify_clean_before_lock(path, None, unbudgeted=True)
        # Outside the lock: the holder scan reads every process's open files, and the lock adds nothing to it.
        if holder := _lockless_gateway_holder(path):
            raise owned(reason, holder)
        try:
            with _reserve_for_ddl(home, path, owned) as current:
                if current:
                    return False
                budget = _Budget(BROWSE_RECONCILE_BUDGET_S)
                if _store_signature(path) != signature:
                    raise _ChangedAfterScan()
                for target in (path, path.parent):  # SQLite creates its journal beside the file
                    if not os.access(target, os.W_OK):
                        raise DeclarativeDrift(f'{target} is not writable by this user, so the missing tables/columns '
                                               'cannot be added; nothing was changed. Fix the permissions, then retry')
                _apply_additive_schema(path, budget)
            break
        except (BrowseBudgetExceeded, _SiblingStillBusy, _ChangedAfterScan, sqlite3.OperationalError) as exc:
            if isinstance(exc, sqlite3.OperationalError) and not is_sqlite_lock_error(exc):
                raise
            if attempt < _UPGRADE_ATTEMPTS:
                time.sleep(_UPGRADE_RETRY_PAUSE_S)
                continue
            if isinstance(exc, _SiblingStillBusy):
                raise DeclarativeDrift(f'another Hermes process is bringing the store up to date ({exc})') from exc
            if isinstance(exc, sqlite3.OperationalError):
                raise DeclarativeDrift(f'another connection kept the store busy ({exc}); nothing was changed') from exc
            if isinstance(exc, _ChangedAfterScan):
                changed = f'the store changed after its integrity scan ({reason}); nothing was changed'
                raise DeclarativeDrift(changed) from exc
            # Always `-p <profile>`: a sticky active profile retargets a bare `hermes sessions repair`.
            label = _profile_label_for_home(home)
            repair = f'hermes -p {label} sessions repair' if label else f'HERMES_HOME={home} hermes sessions repair'
            raise DeclarativeDrift(
                f'the additive schema upgrade did not finish within {BROWSE_RECONCILE_BUDGET_S:.0f}s in '
                f'{_UPGRADE_ATTEMPTS} attempts ({reason}); nothing was changed. Run `{repair}` (it has no time '
                'limit)') from exc
    if after := schema_drift_reason(path):
        raise DeclarativeDrift(f'the store is still behind after the upgrade ({after})')
    logger.info('state.db at %s lagged SCHEMA_SQL (%s); added the missing tables/columns', path, reason)
    return True


def repair_declarative_schema(path: Path, *, backup: bool = True):
    """Reuse repair's snapshot/SQLite exclusion beneath the runtime owner lock."""
    from gateway.runtime_ownership import OwnershipConflict, exclusive_maintenance
    from persistence.sqlite._state.repair import _cross_process_repair_lock

    report = {'repaired': False, 'strategy': None, 'backup_path': None, 'error': None}
    try:
        with exclusive_maintenance([path.parent]):
            with _cross_process_repair_lock(path) as holding:
                if not holding:
                    raise RuntimeError('could not obtain the state.db repair lock')
                _reconcile_locked(path, backup, report)
    except (OwnershipConflict, OSError, sqlite3.Error, RuntimeError, TimeoutError) as exc:
        report['error'] = str(exc)
    return report
