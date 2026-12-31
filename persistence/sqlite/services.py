"""Store services that answer without a healthy store: the corruption latch and the readiness probe.

Neither creates, opens writable, migrates or repairs a database; the probe reads the schema through a ``mode=ro``
connection only when the file already exists.
"""

from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path

from persistence.sqlite._state.health import STORAGE_CORRUPT, note_storage_error, storage_state

from persistence import StorageProbe, StorageState

from ._backend import register_repository

__all__ = ["SQLiteStorageHealth", "probe_state_db", "probe_state_db_cached"]

_PROBE_OK_CACHE: dict[Path, tuple[tuple, float, StorageProbe]] = {}
_PROBE_OK_TTL = 60.0


def _probe_signature(path: Path) -> tuple:
    sig = []
    for suffix in ("", "-wal"):
        try:
            st = Path(str(path) + suffix).stat()
        except OSError:
            sig.append(None)
        else:
            sig.append((st.st_ino, st.st_mtime_ns, st.st_size))
    return tuple(sig)


def _initialized(path: Path) -> bool:
    return path.exists()


def _probe_state_db_uncached(path: Path) -> StorageProbe:
    try:
        # ``closing`` is required: sqlite3's context manager only commits or rolls back, never closes.
        from hermes_cli.sqlite_safe_read import connect_tracked  # tracked: raw byte probes must see this reader
        from persistence.sqlite._state.holders import read_only_db_uri

        with closing(connect_tracked(read_only_db_uri(path), uri=True, timeout=1.0, tracking_path=path)) as conn:
            # A readiness probe must never compete with normal state writers.
            conn.execute("PRAGMA query_only = ON")
            conn.execute("SELECT name FROM sqlite_master LIMIT 1").fetchone()
        return StorageProbe(status="ok", detail=None)
    except Exception as exc:  # health: allow BLE001 -- any probe failure is reported, never raised, as the readiness probe does
        if note_storage_error(path, exc):
            return StorageProbe(status="degraded", detail=STORAGE_CORRUPT)
        return StorageProbe(status="degraded", detail=type(exc).__name__)


def probe_state_db(path: Path) -> StorageProbe:
    """Read-only schema probe plus the process-wide corruption latch (``persistence.sqlite._state.health``).

    The schema read only catches an unreadable header or schema; damage deeper in the file surfaces when a reader
    or writer touches it, and those publish into the latch. Always opens the store: live readiness must not
    mistake an unchanged file signature for proof that SQLite can still open it."""
    if not _initialized(path):
        return StorageProbe(status="ok", detail="not initialized")
    if storage_state(path) == STORAGE_CORRUPT:
        return StorageProbe(status="degraded", detail=STORAGE_CORRUPT)
    return _probe_state_db_uncached(path)


def probe_state_db_cached(path: Path) -> StorageProbe:
    """Dashboard reuse of the read-only probe: cache only healthy results, bounded by file signature and TTL."""
    if not _initialized(path):
        return StorageProbe(status="ok", detail="not initialized")
    if storage_state(path) == STORAGE_CORRUPT:
        return StorageProbe(status="degraded", detail=STORAGE_CORRUPT)
    signature = _probe_signature(path)
    now = time.monotonic()
    cached = _PROBE_OK_CACHE.get(path)
    if cached is not None and cached[0] == signature and now - cached[1] < _PROBE_OK_TTL:
        return cached[2]
    result = _probe_state_db_uncached(path)
    if result.status == "ok" and result.detail is None:
        _PROBE_OK_CACHE[path] = (signature, now, result)
    else:
        _PROBE_OK_CACHE.pop(path, None)
    return result


class SQLiteStorageHealth:
    """``StorageHealth`` over the process-wide latch, bound to one ``state.db``."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def storage_state(self) -> StorageState:
        corrupt = storage_state(self._path) == STORAGE_CORRUPT
        return StorageState.CORRUPT if corrupt else StorageState.OK

    def initialized(self) -> bool:
        return _initialized(self._path)

    def probe(self) -> StorageProbe:
        return probe_state_db(self._path)

    def probe_cached(self) -> StorageProbe:
        return probe_state_db_cached(self._path)


register_repository("health", lambda store: SQLiteStorageHealth(store.store_path))
