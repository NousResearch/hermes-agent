"""A side read-only reader for one long read of a writable sqlite-v2 store, so the read never queues on the writer or
the shared read pool (``persistence_assembly.open_long_read``).

``_PathReadBudget`` is this provider's own per-store admission: at most :data:`LONG_READS_PER_PATH` side readers per
store at once, and only while the process keeps :data:`FD_RESERVE` descriptors free above the side readers already
opening (each holds :data:`LONG_READ_FDS`: three database files and their WAL and shared-memory files). An admitted side
reader opens outside the budget the pooled readers share (``_read_budget``).
"""

from __future__ import annotations

import logging
import os
import sqlite3
import threading
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Generator, Optional

from persistence.core.errors import PersistenceError

from . import _registry

__all__ = ["FD_RESERVE", "LONG_READS_PER_PATH", "LONG_READ_FDS", "side_reader"]

logger = logging.getLogger("hermes_state")

LONG_READS_PER_PATH = 2
LONG_READ_FDS = 9
FD_RESERVE = 64

_admission_lock = threading.Lock()
_opening = 0


def _open_fds() -> Optional[int]:
    for directory in ("/dev/fd", "/proc/self/fd"):
        try:
            return len(os.listdir(directory))
        except OSError:
            continue
    return None


def _fd_limit() -> Optional[int]:
    try:
        import resource
    except ImportError:  # pragma: no cover - Windows has no descriptor ceiling to guard
        return None
    soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    return None if soft == resource.RLIM_INFINITY else int(soft)


def _fd_headroom_ok(need: int) -> bool:
    limit, used = _fd_limit(), _open_fds()
    if limit is None or used is None:
        return True
    return limit - used - need >= FD_RESERVE


class _PathReadBudget:
    """Side-reader slots of one store file, shared by every holder of it in this process."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._long_reads = 0

    def admit_long_read(self) -> bool:
        """Take a slot, counted as opening, when one is free and the descriptor headroom allows it; False otherwise
        (holding nothing). After True the caller calls ``long_read_opened`` once the open finished or failed and
        ``release_long_read`` once the reader closed."""
        global _opening
        with _admission_lock:
            with self._lock:
                if self._long_reads >= LONG_READS_PER_PATH:
                    return False
            if not _fd_headroom_ok(LONG_READ_FDS * (1 + _opening)):
                return False
            with self._lock:
                self._long_reads += 1
            _opening += 1
            return True

    def long_read_opened(self) -> None:
        global _opening
        with _admission_lock:
            _opening -= 1

    def release_long_read(self) -> None:
        with self._lock:
            self._long_reads -= 1

    def long_reads(self) -> int:
        with self._lock:
            return self._long_reads


_budgets: dict[str, _PathReadBudget] = {}
_budgets_lock = threading.Lock()


def _budget_for(db_path: Path) -> _PathReadBudget:
    try:
        key = str(Path(db_path).resolve())
    except OSError:
        key = str(db_path)
    with _budgets_lock:
        budget = _budgets.get(key)
        if budget is None:
            budget = _budgets[key] = _PathReadBudget(key)
        return budget


@contextmanager
def side_reader(
    db_path: Path,
    open_reader: Callable[[], AbstractContextManager[Any]],
    reader_store: Callable[[Any], Any],
) -> Generator[Optional[Any], None, None]:
    """Yield a ready reader from ``open_reader`` on ``db_path``, or None when one is not safe or cannot open.

    None when no shared holder of this process writes the store in WAL mode at that path (a reader on a store nobody
    here writes could hold a lock the writer needs), when the reader opened a file other than the one that holder
    writes (its ``state.db`` identity or store id differs: the file was replaced while the reader opened), when the
    budget refuses a slot, or when the open fails (logged at debug). A reader that failed to open or opened another
    file is closed and frees its slot before None is yielded. ``reader_store`` maps the reader to its store. The reader
    closes and its slot frees when the block exits."""
    if not _registry.wal_active(db_path):
        yield None
        return
    budget = _budget_for(db_path)
    with ExitStack() as held:
        reader = None
        if budget.admit_long_read():
            held.callback(budget.release_long_read)
            try:
                reader = held.enter_context(open_reader())
                store = reader_store(reader)
                if hasattr(store, "leave_read_budget"):
                    store.leave_read_budget()
                reader.ready()
                holder = store.holder() if hasattr(store, "holder") else None
                identity = holder._identity.get("state") if holder is not None else None
                store_id = holder.store_id if holder is not None else None
                if not _registry.wal_active_on(db_path, identity, store_id=store_id):
                    logger.debug("long-read handle for %s opened a file its writer does not hold, reading the shared "
                                 "store", db_path)
                    reader = None
            except (PersistenceError, sqlite3.Error, OSError, ValueError) as exc:
                logger.debug("long-read handle for %s unavailable, reading the shared store: %s", db_path, exc)
                reader = None
            finally:
                try:
                    if reader is None:
                        held.close()
                finally:
                    budget.long_read_opened()
        yield reader
