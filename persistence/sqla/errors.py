"""Driver failures raised as the persistence contract's error family, as ``persistence.sqlite._backend`` does for
``sqlite3``. Postgres is classified by SQLSTATE, SQLite by the driver's error name; an unclassified failure is
permanent (retrying a schema, constraint or read-only failure cannot succeed), as in the SQLite backend."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, Optional

from sqlalchemy.exc import DBAPIError, OperationalError, SQLAlchemyError
from sqlalchemy.exc import TimeoutError as PoolTimeout

from persistence.core.errors import (
    CorruptStoreError, DiskFull, MalformedSchema, PermanentStoreError, PersistenceError, StoreContention,
    StoreUnavailable, TransientStoreError,
)

__all__ = ["translated"]

# SQLSTATE code or class → contract error. Codes are matched before their two-character class.
_POSTGRES_SQLSTATE = {
    "40001": StoreContention,  # serialization_failure
    "40P01": StoreContention,  # deadlock_detected
    "55P03": StoreContention,  # lock_not_available
    "57014": StoreContention,  # query_canceled (statement_timeout)
    "53100": DiskFull,  # disk_full
    "XX001": CorruptStoreError,  # data_corrupted
    "XX002": CorruptStoreError,  # index_corrupted
    "08": StoreUnavailable,  # connection_exception
    "53": TransientStoreError,  # insufficient_resources
    "57": StoreUnavailable,  # operator_intervention (admin_shutdown, cannot_connect_now)
}

# Messages the SQLite backend classifies more finely than their result code does; checked first.
_SQLITE_MESSAGES = (
    ("malformed database schema", MalformedSchema),  # SQLITE_CORRUPT, but repairable
    ("no more rows available", StoreContention),
)

# sqlite3 primary result code name (``sqlite_errorname`` without an extended suffix) → contract error.
_SQLITE_ERRORNAME = {
    "SQLITE_BUSY": StoreContention,
    "SQLITE_LOCKED": StoreContention,
    "SQLITE_FULL": DiskFull,
    "SQLITE_IOERR": TransientStoreError,
    "SQLITE_CORRUPT": CorruptStoreError,
    "SQLITE_NOTADB": CorruptStoreError,
    "SQLITE_CANTOPEN": StoreUnavailable,
}


def _postgres_error(exc: DBAPIError) -> Optional[type[PersistenceError]]:
    sqlstate = getattr(exc.orig, "sqlstate", None) or ""
    if not sqlstate and isinstance(exc, OperationalError):
        return StoreUnavailable  # psycopg raises connection failures client-side, without a server SQLSTATE
    return _POSTGRES_SQLSTATE.get(sqlstate) or _POSTGRES_SQLSTATE.get(sqlstate[:2])


def _sqlite_error(exc: DBAPIError) -> Optional[type[PersistenceError]]:
    message = str(exc.orig).lower()
    by_message = next((error for marker, error in _SQLITE_MESSAGES if marker in message), None)
    primary = "_".join((getattr(exc.orig, "sqlite_errorname", None) or "").split("_")[:2])
    return by_message or _SQLITE_ERRORNAME.get(primary)


_CLASSIFIERS = {"postgresql": _postgres_error, "sqlite": _sqlite_error}


def _contract_error(exc: SQLAlchemyError, dialect: str) -> PersistenceError:
    if isinstance(exc, PoolTimeout):
        return StoreContention(str(exc))  # every pooled connection stayed checked out past the pool timeout
    if not isinstance(exc, DBAPIError):
        return PermanentStoreError(str(exc))
    if exc.connection_invalidated:
        return StoreUnavailable(str(exc.orig))
    error = _CLASSIFIERS[dialect](exc) or PermanentStoreError
    return error(str(exc.orig))


@contextmanager
def translated(dialect: str) -> Iterator[None]:
    """Raise SQLAlchemy and driver failures on ``dialect`` as the contract's error family, chaining the original."""
    try:
        yield
    except SQLAlchemyError as exc:
        raise _contract_error(exc, dialect) from exc
