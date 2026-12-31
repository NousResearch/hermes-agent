"""One unchanged project listing per store, with a short-lived generation check around each scan."""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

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
        with owner._read_ctx(reopen=False, pooled_only=True, preferred=preferred) as conn:
            if conn is not None and not conn.in_transaction:
                return conn, conn.execute("PRAGMA main.data_version").fetchone()[0]
    except sqlite3.Error:
        logger.debug(
            "Project generation unavailable, reading the side store", exc_info=True
        )
    return None
