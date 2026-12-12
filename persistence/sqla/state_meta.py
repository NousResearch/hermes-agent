"""``StateMetaRepository`` on SQLAlchemy Core: one query path for SQLite and Postgres, with dialect differences
held in tables (the upsert construct, the ``list_prefix`` match) rather than branches in the verbs."""

from __future__ import annotations

from typing import Any, Callable, Optional

from sqlalchemy import ColumnElement, Engine, func, select, update
from sqlalchemy.dialects import postgresql, sqlite

from persistence.core.context import ProfileScope
from persistence.housekeeping.state_meta import StateMetaEntry

from .engine import write_connection
from .errors import translated
from .schema import state_meta

__all__ = ["SQLAStateMetaRepository"]

# Both dialects spell an upsert ``INSERT … ON CONFLICT … DO UPDATE``, through dialect-specific constructs.
_INSERT = {"sqlite": sqlite.insert, "postgresql": postgresql.insert}

_ASCII_LOWER = str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")


def _sqlite_prefix_match(prefix: str) -> ColumnElement[bool]:
    # SQLite's LIKE already folds ASCII case only.
    return state_meta.c.key.startswith(prefix, autoescape=True)


def _postgres_prefix_match(prefix: str) -> ColumnElement[bool]:
    # Postgres LIKE is case-sensitive and ILIKE folds by locale; lower() under the "C" collation folds ASCII only.
    folded = func.lower(state_meta.c.key.collate("C"))
    return folded.startswith(prefix.translate(_ASCII_LOWER), autoescape=True)


_PREFIX_MATCH: dict[str, Callable[[str], ColumnElement[bool]]] = {
    "sqlite": _sqlite_prefix_match,
    "postgresql": _postgres_prefix_match,
}


def _require(name: str, text: str) -> None:
    if not text:
        raise ValueError(f"state_meta {name} must be non-empty")


class SQLAStateMetaRepository:
    """Core-owned bookkeeping keys of one profile scope, in a database that may hold many profiles."""

    def __init__(self, engine: Engine, scope: ProfileScope) -> None:
        self._engine = engine
        self._dialect = engine.dialect.name
        self._profile_key = scope.hermes_home_key

    def _row(self, key: str) -> ColumnElement[bool]:
        return (state_meta.c.profile_key == self._profile_key) & (state_meta.c.key == key)

    def get(self, key: str) -> Optional[str]:
        _require("key", key)
        with translated(self._dialect), self._engine.connect() as connection:
            return connection.execute(select(state_meta.c.value).where(self._row(key))).scalar_one_or_none()

    def set(self, key: str, value: str) -> None:
        _require("key", key)
        insert: Any = _INSERT[self._dialect](state_meta).values(profile_key=self._profile_key, key=key, value=value)
        upsert = insert.on_conflict_do_update(
            index_elements=[state_meta.c.profile_key, state_meta.c.key],
            set_={"value": insert.excluded.value},
        )
        with translated(self._dialect), write_connection(self._engine) as connection:
            connection.execute(upsert)

    def replace(self, key: str, expected: str, value: str) -> bool:
        _require("key", key)
        statement = update(state_meta).where(self._row(key), state_meta.c.value == expected).values(value=value)
        with translated(self._dialect), write_connection(self._engine) as connection:
            return connection.execute(statement).rowcount == 1

    def list_prefix(self, prefix: str) -> tuple[StateMetaEntry, ...]:
        _require("prefix", prefix)
        statement = (
            select(state_meta.c.key, state_meta.c.value)
            .where(state_meta.c.profile_key == self._profile_key, _PREFIX_MATCH[self._dialect](prefix))
            .order_by(state_meta.c.id)
        )
        with translated(self._dialect), self._engine.connect() as connection:
            return tuple(StateMetaEntry(key, value) for key, value in connection.execute(statement))
