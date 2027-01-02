"""Process-wide registry of writable sqlite-v2 holders, and the store health answered without opening a store.

One shared ``StoreHolder`` per resolved ``state.db`` path per process, refcounted, so every handle on a profile writes
through the same writer connections and in-process locks. When the ``state.db`` at the path is replaced (restore,
recovery swap) the current generation is retired: it stays alive, fenced, for the handles that hold it, and the next
``acquire`` opens the new file. A holder closes on its last release, or on a sweep (``close_all`` at shutdown,
``close_all_under`` before a profile delete), outside the registry lock. A sweep returns only once every holder in its
scope has closed, one whose last release was already closing it included.
"""

from __future__ import annotations

import contextlib
import logging
import threading
from pathlib import Path
from typing import Generator, Optional

from persistence.core.health import StorageProbe, StorageState

from . import _holder as holder_module
from . import sql_registry
from ._ddl import StoreFileMissing
from ._holder import StoreHolder, _identity, storage_corrupt

__all__ = [
    "V2StorageHealth", "acquire", "borrow_live", "close_all", "close_all_under", "is_current", "probe_store",
    "release", "release_or_close", "stats", "wal_active",
]

logger = logging.getLogger("hermes_state_registry")

_PROBE = sql_registry.declare("health.probe", "admin", "SELECT store_id FROM store WHERE singleton = 1")
# The probe through a live holder's pooled reader: one read of each file (the store ids of state.db and projections.db,
# payloads.db's schema), so damage to any of the three surfaces as it does on a fresh read-only open.
_PROBE_LIVE = sql_registry.declare(
    "health.probe.live", "admin",
    "SELECT (SELECT store_id FROM main.store WHERE singleton = 1), "
    "(SELECT store_id FROM pj.projection_state WHERE singleton = 1), (SELECT COUNT(*) FROM pl.sqlite_master)",
    reason="payloads.db's schema table (its few declared objects) is read whole to touch that file's header",
    expect="SCAN sqlite_master")
_PROBE_PATIENCE_S = 1.0


class _Generation:
    __slots__ = ("closed", "holder", "identity", "path", "refcount", "retired")

    def __init__(self, path: Path, holder: StoreHolder, identity: Optional[tuple[int, int]]) -> None:
        self.path = path
        self.holder = holder
        self.refcount = 1
        self.identity = identity
        self.retired = False
        self.closed = threading.Event()


_lock = threading.Lock()
_generations: dict[Path, _Generation] = {}
_retired: dict[int, _Generation] = {}
_closing: set[_Generation] = set()          # dropped from the two maps above, their holders still closing
_path_locks: dict[Path, threading.Lock] = {}
_probe_reader = threading.Lock()            # held while a health probe's reader outside the read budget is open


def _resolve(path: Path | str) -> Path:
    try:
        return Path(path).expanduser().resolve()
    except OSError:
        return Path(path).expanduser()


def _path_lock(path: Path) -> threading.Lock:
    with _lock:
        lock = _path_locks.get(path)
        if lock is None:
            lock = _path_locks[path] = threading.Lock()
        return lock


def _close_quietly(holder: StoreHolder) -> None:
    holder._shared_registry_owned = False
    try:
        holder.close()
    except Exception:  # health: allow BLE001 -- a teardown failure must not stop the sweep
        logger.debug("closing sqlite-v2 holder %s failed", holder.db_path, exc_info=True)


def _close_generation(generation: _Generation) -> None:
    """Close the holder of a generation the caller moved to ``_closing``, and wake the sweeps waiting for it."""
    try:
        with _path_lock(generation.path):
            _close_quietly(generation.holder)
    finally:
        with _lock:
            _closing.discard(generation)
        generation.closed.set()


def acquire(db_path: Path | str) -> StoreHolder:
    """The shared writable holder for ``db_path`` (a ``state.db`` path), opening it on first use; bumps its refcount.
    A replaced file retires the old generation and opens the new one. Raises whatever opening raises."""
    path = _resolve(db_path)
    with _path_lock(path):
        with _lock:
            generation = _generations.get(path)
            if generation is not None:
                current = _identity(path)
                if current is not None and generation.identity is not None and current != generation.identity:
                    generation.retired = True
                    del _generations[path]
                    _retired[id(generation.holder)] = generation
                else:
                    generation.refcount += 1
                    return generation.holder
        holder = StoreHolder(path)
        holder._shared_registry_owned = True
        with _lock:
            _generations[path] = _Generation(path, holder, _identity(path))
        return holder


def release(holder: Optional[StoreHolder]) -> bool:
    """Drop one reference; the last one closes the holder. False when ``holder`` is not registry-managed."""
    if holder is None:
        return False
    with _lock:
        generation = _retired.get(id(holder))
        if generation is None:
            generation = _generations.get(_resolve(holder.db_path))
            if generation is None or generation.holder is not holder:
                return False
        generation.refcount -= 1
        last = generation.refcount <= 0
        if last:
            if generation.retired:
                _retired.pop(id(holder), None)
            elif _generations.get(generation.path) is generation:
                del _generations[generation.path]
            _closing.add(generation)
    if last:
        _close_generation(generation)
    return True


def release_or_close(holder: StoreHolder) -> None:
    """Release a shared holder, or close one the registry does not manage (a read-only holder)."""
    if not release(holder):
        _close_quietly(holder)


def _sweep(selected: list[_Generation], closing: list[_Generation]) -> int:
    """Close ``selected`` and wait for ``closing``, the holders in scope that another caller is closing."""
    for generation in selected:
        generation.retired = True
    for generation in selected:
        _close_generation(generation)
    for generation in closing:
        generation.closed.wait()
    return len(selected)


def close_all() -> int:
    """Close every shared holder regardless of references (gateway shutdown); returns how many closed."""
    with _lock:
        closing = list(_closing)
        selected = list(_generations.values()) + list(_retired.values())
        _generations.clear()
        _retired.clear()
        _closing.update(selected)
        for generation in selected:
            generation.holder._closed_by_close_all = True
    return _sweep(selected, closing)


def close_all_under(directory: Path | str) -> int:
    """Force-close every shared holder whose store lies under ``directory`` (profile delete); returns how many."""
    root = _resolve(directory)
    with _lock:
        closing = [g for g in _closing if g.path == root or root in g.path.parents]
        selected = [g for g in list(_generations.values()) + list(_retired.values())
                    if g.path == root or root in g.path.parents]
        for generation in selected:
            if _generations.get(generation.path) is generation:
                del _generations[generation.path]
            _retired.pop(id(generation.holder), None)
        _closing.update(selected)
    return _sweep(selected, closing)


@contextlib.contextmanager
def borrow_live() -> Generator[list[StoreHolder], None, None]:
    """Every live shared holder, each pinned by one extra reference for the block."""
    with _lock:
        borrowed = [g for g in _generations.values() if not g.retired]
        for generation in borrowed:
            generation.refcount += 1
        holders = [g.holder for g in borrowed]
    try:
        yield holders
    finally:
        for holder in reversed(holders):
            release(holder)


def is_current(holder: StoreHolder) -> bool:
    """Whether ``holder`` is the live shared generation of its store and the file at its path is still the one it
    opened (False for a retired, swept or replaced holder)."""
    path = _resolve(holder.db_path)
    with _lock:
        generation = _generations.get(path)
        if generation is None or generation.retired or generation.holder is not holder:
            return False
        identity = generation.identity
    return identity is not None and _identity(path) == identity


def wal_active(db_path: Path | str) -> bool:
    """Whether a live shared holder writes the store at ``db_path`` in WAL mode, and the file there is still the one it
    opened."""
    return wal_active_on(db_path, _identity(_resolve(db_path)))


def wal_active_on(db_path: Path | str, identity: Optional[tuple[int, int]], *, store_id: Optional[str] = None) -> bool:
    """Whether a live shared holder writes the store at ``db_path`` in WAL mode on the file whose ``(st_dev, st_ino)``
    is ``identity`` (and, when ``store_id`` is given and the holder has one, of that store); False when no holder for
    that file is open, or either identity is unknown."""
    path = _resolve(db_path)
    with _lock:
        generation = _generations.get(path)
        if generation is None or generation.retired or not generation.holder.wal_active:
            return False
        if identity is None or generation.identity != identity:
            return False
        held_id = generation.holder.store_id
    return store_id is None or held_id is None or store_id == held_id


def stats() -> dict[str, int]:
    """Registry census for tests and diagnostics."""
    with _lock:
        return {"live_generations": len(_generations), "retired_generations": len(_retired),
                "total_refcounts": sum(g.refcount for g in _generations.values())}


def _borrow_current(path: Path) -> Optional[StoreHolder]:
    """The live shared holder of the ``state.db`` at ``path``, pinned by one extra reference the caller releases, while
    the file there is still the one it opened; None otherwise."""
    key = _resolve(path)
    with _lock:
        generation = _generations.get(key)
        if generation is None or generation.retired or generation.identity is None:
            return None
        generation.refcount += 1
        holder, identity = generation.holder, generation.identity
    if _identity(key) != identity:
        release(holder)
        return None
    return holder


def _live_probe_ok(path: Path) -> bool:
    """Whether a live shared holder of the store at ``path`` answers the probe: one statement reading each file on its
    pooled reader, in place of a fresh read-only holder's connect, stamp checks and attaches. Anything else (no live
    holder, a file replaced under it, a projections.db of another store, a busy pool, any read failure) is False, and
    the fresh read-only open answers instead, as it did before."""
    live = _borrow_current(path)
    if live is None:
        return False
    try:
        if live.generation[1] != tuple(_identity(live.paths[key]) for key in holder_module.FILE_KEYS):
            return False
        with live.read(patience_s=_PROBE_PATIENCE_S) as conn:
            state_id, projections_id, _ = conn.execute(_PROBE_LIVE).fetchone()
        return state_id == projections_id == live.store_id
    except Exception:  # health: allow BLE001 -- the fresh open below judges and reports the same store
        logger.debug("sqlite-v2 live probe of %s fell back to a fresh open", path, exc_info=True)
        return False
    finally:
        release(live)


def probe_store(path: Path) -> StorageProbe:
    """Readiness of the store whose ``state.db`` is ``path``, never creating or migrating it: a latched store is
    ``degraded`` / ``corrupt``; no file is ``ok`` / ``not initialized``; otherwise one read-only read of each file's
    header and schema, whose structural failure latches and reports ``corrupt`` and whose other failures report their
    class name. A ``state.db`` lost under siblings that hold data is the writable open's refusal,
    ``degraded`` / ``StoreFileMissing``, never ``not initialized``."""
    if storage_corrupt(path):
        return StorageProbe(status="degraded", detail="corrupt")
    try:
        if not path.exists():
            paths = {key: path.parent / name for key, name in holder_module.FILE_KEYS.items()}
            if not holder_module.siblings_hold_data(paths):
                return StorageProbe(status="ok", detail="not initialized")
            return StorageProbe(status="degraded", detail=StoreFileMissing.__name__)
        if _live_probe_ok(path):
            return StorageProbe(status="ok", detail=None)
        # Outside the read budget: a healthy store must not read as degraded because every pooled reader is lent. One
        # such reader at a time in the process; a probe that cannot have it within its patience counts its reader.
        unbudgeted = _probe_reader.acquire(timeout=_PROBE_PATIENCE_S)
        try:
            holder = StoreHolder(path, read_only=True, read_patience_s=_PROBE_PATIENCE_S, budgeted=not unbudgeted)
            try:
                with holder.read() as conn:
                    conn.execute(_PROBE).fetchone()
            finally:
                holder.close()
        finally:
            if unbudgeted:
                _probe_reader.release()
        return StorageProbe(status="ok", detail=None)
    except Exception as exc:  # health: allow BLE001 -- a probe reports every failure, never raises
        holder_module._latch_if_corrupt(path, exc)
        if storage_corrupt(path):
            return StorageProbe(status="degraded", detail="corrupt")
        return StorageProbe(status="degraded", detail=type(exc).__name__)


class V2StorageHealth:
    """``StorageHealth`` over the process-wide corruption latch, bound to one sqlite-v2 store."""

    def __init__(self, path: Path) -> None:
        self._path = Path(path)

    def storage_state(self) -> StorageState:
        return StorageState.CORRUPT if storage_corrupt(self._path) else StorageState.OK

    def initialized(self) -> bool:
        if self._path.exists() or storage_corrupt(self._path):
            return True
        paths = {key: self._path.parent / name for key, name in holder_module.FILE_KEYS.items()}
        return holder_module.siblings_hold_data(paths)

    def probe(self) -> StorageProbe:
        return probe_store(self._path)
