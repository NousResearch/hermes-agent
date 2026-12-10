"""A side read-only reader for one long read of a writable SQLite store, so the read never queues on the writer mutex
(``persistence_assembly.open_long_read``)."""

from __future__ import annotations

import logging
import sqlite3
from contextlib import AbstractContextManager, ExitStack, contextmanager
from pathlib import Path
from typing import Any, Callable, Generator, Optional

from persistence.core.errors import PersistenceError
from persistence.sqlite import _registry
from persistence.sqlite._state.readpool import _read_budget_for

# caplog tests pin the "hermes_state" logger name.
logger = logging.getLogger("hermes_state")


@contextmanager
def side_reader(db_path: Path, open_reader: Callable[[], AbstractContextManager[Any]]) -> Generator[Optional[Any], None, None]:
    """Yield a ready reader from ``open_reader`` on *db_path*, or None when one is not safe or cannot open.

    None when the file's open shared holder does not write in WAL mode or no longer holds the file now at the path
    (a rollback-journal reader's shared lock would block the writer's commits; a store no holder has open counts as
    not WAL), or when ``_PathReadBudget.admit_long_read`` refuses a slot. A failed open is logged at debug and frees
    its slot before None is yielded, so a fallback read holds none. The reader closes and its slot frees when the
    block exits."""
    if not _registry.wal_active(db_path):
        yield None
        return
    budget = _read_budget_for(db_path)
    with ExitStack() as held:
        reader = None
        if budget.admit_long_read():
            held.callback(budget.release_long_read)
            try:
                reader = held.enter_context(open_reader())
                reader.ready()
            except (PersistenceError, sqlite3.Error, OSError, ValueError) as exc:
                logger.debug("long-read handle for %s unavailable, reading the shared store: %s", db_path, exc)
                reader = None
                held.close()
            finally:
                budget.long_read_opened()
        yield reader
