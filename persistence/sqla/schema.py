"""The SQLAlchemy schema. Alembic revisions under ``migrations/versions`` must produce exactly this ``MetaData``.

One database can hold many profiles (a shared Postgres server), so every table is keyed by ``profile_key``: the
scope's ``ProfileScope.hermes_home_key``. On SQLite this column is constant per file but kept, so both dialects
share one schema and one query path.
"""

from __future__ import annotations

from sqlalchemy import BigInteger, Column, Identity, Integer, MetaData, Table, Text, UniqueConstraint

__all__ = ["metadata", "state_meta"]

# Deterministic constraint names: Alembic batch mode on SQLite and later ALTERs on Postgres address them by name.
metadata = MetaData(naming_convention={
    "pk": "pk_%(table_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
})

# ``id`` gives ``list_prefix`` its first-stored order: SQLite reads ``rowid`` order, Postgres has no such order.
state_meta = Table(
    "state_meta",
    metadata,
    Column("id", BigInteger().with_variant(Integer, "sqlite"), Identity(), primary_key=True),
    Column("profile_key", Text, nullable=False),
    Column("key", Text, nullable=False),
    Column("value", Text, nullable=False),
    UniqueConstraint("profile_key", "key"),
)
