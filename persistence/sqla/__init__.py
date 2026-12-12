"""Stage-0 proof of concept: persistence contracts on SQLAlchemy Core, one code path for SQLite and Postgres.

Nothing in the application imports this package; the production SQLite backend is ``persistence.sqlite`` and is
untouched. It needs the ``sql`` extra (SQLAlchemy, Alembic, psycopg) and never opens a profile's ``state.db``.

- ``engine``: ``make_engine(url)``, the per-dialect connection setup (SQLite WAL, busy timeout, ``BEGIN IMMEDIATE``
  for writes; Postgres pool liveness) and ``write_connection``.
- ``schema``: the SQLAlchemy ``MetaData`` the Alembic revisions must match.
- ``migrate``: ``upgrade(engine)``, Alembic run programmatically over the ``migrations/`` scripts.
- ``errors``: driver failures raised as the contract's error family.
- ``state_meta``: ``SQLAStateMetaRepository``, the ``StateMetaRepository`` contract on Core.
"""

from __future__ import annotations

from .engine import make_engine, write_connection
from .migrate import upgrade
from .schema import metadata
from .state_meta import SQLAStateMetaRepository

__all__ = ["SQLAStateMetaRepository", "make_engine", "metadata", "upgrade", "write_connection"]
