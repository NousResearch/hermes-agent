"""One unchanged project listing per store, with a short-lived generation check around each scan."""

from __future__ import annotations

import atexit
import logging
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from persistence.core.io_guard import check_storage_io

from ._state.common import stat_db_file_identity

if TYPE_CHECKING:
    from persistence.conversation.sessions import ProjectSessionRow
    from ._holder import StoreHolder

logger = logging.getLogger("hermes_state")
_Generation = tuple[sqlite3.Connection, int]


@dataclass(frozen=True)
class _Listing:
    key: object
    generation: _Generation
    rows: tuple[ProjectSessionRow, ...]


class ProjectRows:
    """Serialize only identical windows, and never hold the bookkeeping lock across storage I/O."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[object, threading.Event] = {}
        self._last: _Listing | None = None

    def read(
        self,
        key: object,
        scan: Callable[[], tuple[ProjectSessionRow, ...]],
        patience_s: float,
        observe: Callable[[sqlite3.Connection | None], _Generation | None],
    ) -> tuple[ProjectSessionRow, ...]:
        deadline = time.monotonic() + patience_s
        while True:
            with self._lock:
                waiting = self._pending.get(key)
                if waiting is None:
                    self._pending[key] = threading.Event()
                    previous = self._last
                    break
            # A waiter already holds a side-reader slot. Prefer an independent scan to parking it.
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not waiting.wait(remaining):
                return scan()

        try:
            # A waiter must observe the database *after* waking. The first caller's scan may
            # have straddled a commit and the later caller is entitled to read that commit.
            version = observe(previous.generation[0] if previous is not None else None)
            if version is None:
                return scan()
            if (
                previous is not None
                and previous.key == key
                and version == previous.generation
            ):
                return previous.rows
            rows = scan()
            if version == observe(version[0]):
                with self._lock:
                    self._last = _Listing(key, version, rows)
            return rows
        finally:
            with self._lock:
                self._pending.pop(key).set()


def generation(
    owner: StoreHolder, preferred: sqlite3.Connection | None
) -> _Generation | None:
    """SQLite data_version values are comparable only on the very same connection."""
    try:
        with owner._read_ctx(pooled_only=True, preferred=preferred) as conn:
            if conn is not None and not conn.in_transaction:
                return conn, conn.execute("PRAGMA main.data_version").fetchone()[0]
    except sqlite3.Error:
        logger.debug(
            "Project generation unavailable, reading the side store", exc_info=True
        )
    return None


class _Profile:
    """A secondary profile's RPC reader closes on return. Keep only a budgeted, read-only observer."""

    def __init__(self, reader: StoreHolder) -> None:
        self.identity = (reader._db_file_identity, reader._db_file_application_id)
        self.rows = ProjectRows()
        self._budget = reader._read_budget
        self._observer: sqlite3.Connection | None = None
        self._lock = threading.Lock()
        self._closed = False

    def observe(self, reader: StoreHolder) -> _Generation | None:
        check_storage_io("read")
        with self._lock:
            if self._closed:
                return None
            try:
                if self._observer is None:
                    if not self._budget.acquire(reader):
                        return None
                    try:
                        self._observer = reader._connect_read_only(timeout=0)
                    finally:
                        if self._observer is None:
                            self._budget.release()
                    # A replacement can be swapped back between connect and stat. Check the
                    # opened file's own generation stamp before retaining the observer.
                    expected = self.identity[1]
                    if (
                        expected
                        and self._observer.execute(
                            "PRAGMA main.application_id"
                        ).fetchone()[0]
                        != expected
                    ):
                        self._release()
                        return None
                if stat_db_file_identity(reader.db_path) == self.identity[0]:
                    return self._observer, self._observer.execute(
                        "PRAGMA main.data_version"
                    ).fetchone()[0]
            except (sqlite3.Error, OSError):
                logger.debug(
                    "Profile generation unavailable, reading the store", exc_info=True
                )
            self._release()
            return None

    def _release(self) -> None:
        if self._observer is not None:
            try:
                self._observer.close()
            except sqlite3.Error:
                logger.warning(
                    "Failed to close read-only project observer", exc_info=True
                )
            finally:
                self._observer = None
                self._budget.release()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._release()


# Each retained observer counts against both the path and process ceilings. Bound the number
# of snapshots as well, even on a gateway that has browsed many different profiles.
_MAX_PROFILES = 4
_profiles: OrderedDict[Path, _Profile] = OrderedDict()
_profiles_lock = threading.Lock()
_shutdown_registered = False


def profile_rows(
    reader: StoreHolder,
    key: object,
    scan: Callable[[], tuple[ProjectSessionRow, ...]],
) -> tuple[ProjectSessionRow, ...]:
    global _shutdown_registered
    path = reader.db_path
    retire = None
    with _profiles_lock:
        if not _shutdown_registered:
            atexit.register(close_profiles)
            _shutdown_registered = True
        profile = _profiles.pop(path, None)
        if profile is None or profile.identity != (
            reader._db_file_identity,
            reader._db_file_application_id,
        ):
            retire, profile = profile, _Profile(reader)
        _profiles[path] = profile
        if len(_profiles) > _MAX_PROFILES:
            _, retire = _profiles.popitem(last=False)
    if retire is not None:
        retire.close()
    return profile.rows.read(
        key, scan, reader._read_busy_timeout_s, lambda _: profile.observe(reader)
    )


def close_profiles(root: Path | None = None) -> None:
    """Release observers at shutdown or before a profile folder can be removed or replaced."""
    with _profiles_lock:
        paths = [p for p in _profiles if root is None or p == root or root in p.parents]
        removed = [_profiles.pop(path) for path in paths]
    for profile in removed:
        profile.close()
