"""Engines for the supported dialects, configured the way the SQLite backend configures its connections.

SQLite: the driver's implicit transactions are disabled so SQLAlchemy's ``begin`` event decides how a transaction
opens. A connection opened by ``write_connection`` begins ``IMMEDIATE`` (takes the write lock up front, so a
read-then-write never fails mid-transaction on lock upgrade); every other connection begins deferred.

Postgres: psycopg 3 under the default READ COMMITTED isolation. Single-statement upserts and compare-and-set
``UPDATE``s are atomic there without explicit locks.
"""

from __future__ import annotations

import sqlite3
import sys
from contextlib import contextmanager
from typing import Any, Callable, Iterator

from sqlalchemy import Connection, Engine, create_engine, event
from sqlalchemy.engine import make_url

__all__ = ["make_engine", "write_connection"]

# The SQLite backend waits this long for a busy writer before reporting contention.
_SQLITE_BUSY_TIMEOUT_MS = 30_000
_WRITE_OPTION = "hermes_write"
# sqlite3's legacy transaction control is what honours isolation_level=None below; Python 3.12 made it an explicit
# `autocommit` mode and a later release stops making it the default, so it is pinned (3.11 has only that mode).
_SQLITE_CONNECT_ARGS = {"autocommit": sqlite3.LEGACY_TRANSACTION_CONTROL} if sys.version_info >= (3, 12) else {}


def _configure_sqlite(engine: Engine) -> None:
    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: Any, _record: Any) -> None:
        dbapi_connection.isolation_level = None  # SQLAlchemy's begin event emits BEGIN, not the driver
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute(f"PRAGMA busy_timeout={_SQLITE_BUSY_TIMEOUT_MS}")
            cursor.execute("PRAGMA foreign_keys=ON")
        finally:
            cursor.close()

    @event.listens_for(engine, "begin")
    def _on_begin(connection: Connection) -> None:
        writing = connection.get_execution_options().get(_WRITE_OPTION, False)
        connection.exec_driver_sql("BEGIN IMMEDIATE" if writing else "BEGIN")


def _configure_postgresql(_engine: Engine) -> None:
    """Nothing beyond the engine options: Postgres transactions need no per-connection setup here."""


_DIALECTS: dict[str, tuple[str, dict[str, Any], Callable[[Engine], None]]] = {
    # dialect name: (the one supported driver, create_engine options, post-create configuration)
    "sqlite": ("pysqlite", {"connect_args": _SQLITE_CONNECT_ARGS}, _configure_sqlite),
    "postgresql": ("psycopg", {"pool_pre_ping": True}, _configure_postgresql),
}


def make_engine(url: str) -> Engine:
    """An engine for a ``sqlite:///…`` or ``postgresql://…`` URL. Each dialect runs on one driver (pysqlite,
    psycopg 3): error classification reads that driver's error attributes, so another named driver is refused."""
    parsed = make_url(url)
    dialect = parsed.get_backend_name()
    if dialect not in _DIALECTS:
        raise ValueError(f"unsupported database dialect {dialect!r}; supported: {sorted(_DIALECTS)}")
    driver, options, configure = _DIALECTS[dialect]
    if "+" in parsed.drivername and parsed.get_driver_name() != driver:
        raise ValueError(f"unsupported {dialect} driver {parsed.get_driver_name()!r}; use {dialect}+{driver}")
    engine = create_engine(parsed.set(drivername=f"{dialect}+{driver}"), **options)
    configure(engine)
    return engine


@contextmanager
def write_connection(engine: Engine) -> Iterator[Connection]:
    """A connection inside a write transaction (``BEGIN IMMEDIATE`` on SQLite), committed on clean exit."""
    with engine.connect().execution_options(**{_WRITE_OPTION: True}) as connection, connection.begin():
        yield connection
