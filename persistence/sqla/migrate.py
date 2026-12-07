"""Alembic, run programmatically: no ``alembic.ini``, the caller's engine, one write transaction per upgrade."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from alembic import command
from alembic.config import Config
from alembic.util import CommandError
from sqlalchemy import Connection, Engine, text

from persistence.core.errors import PermanentStoreError

from .engine import write_connection
from .errors import translated

__all__ = ["upgrade"]

_SCRIPTS = Path(__file__).with_name("migrations")
# Fixed key of the Postgres advisory lock every Hermes migrator takes ("HERMES" in ASCII).
_MIGRATION_LOCK_KEY = 0x4845524D4553


def _serialize_postgresql(connection: Connection) -> None:
    # READ COMMITTED takes no lock on a missing alembic_version, so two first starts would both run the DDL.
    connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": _MIGRATION_LOCK_KEY})


def _serialize_sqlite(_connection: Connection) -> None:
    """Nothing to take: the write transaction began IMMEDIATE, so migrators already run one at a time."""


_SERIALIZE: dict[str, Callable[[Connection], None]] = {
    "postgresql": _serialize_postgresql,
    "sqlite": _serialize_sqlite,
}


def _config() -> Config:
    config = Config()
    config.set_main_option("script_location", str(_SCRIPTS))
    config.set_main_option("path_separator", "os")
    return config


def upgrade(engine: Engine, revision: str = "head") -> None:
    """Migrate ``engine``'s database to ``revision`` inside one write transaction, one migrator at a time (DDL is
    transactional on both dialects, so a failed upgrade leaves the previous revision in place)."""
    config = _config()
    dialect = engine.dialect.name
    with translated(dialect), write_connection(engine) as connection:
        _SERIALIZE[dialect](connection)
        config.attributes["connection"] = connection
        try:
            command.upgrade(config, revision)
        except CommandError as exc:  # e.g. the database is at a revision these scripts do not know
            raise PermanentStoreError(str(exc)) from exc
