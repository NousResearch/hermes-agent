"""Reconcile only missing columns; preserve the release's SQL and historical ALTER order."""

import hashlib
import json
import sqlite3
from contextlib import closing
from functools import cache
from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import Image, Platform
from hermes_upgrade.lib.writers.jsonfiles import build_schema_columns
from hermes_upgrade.passes.state_open_memory import (
    State,
    cache_pending,
    save_cache,
)

from .ddl import DEFERRED_INDEX_SQL, SCHEMA_SQL

ROUTINE = "state-declared-schema"
SINCE = "0.23.1"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:944-951; changes: joined strings.
PLATFORM = (
    "CREATE INDEX IF NOT EXISTS idx_messages_platform_msg_id ON messages(session_id, "
    "platform_message_id) WHERE platform_message_id IS NOT NULL"
)


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-729; changes: writer supplies bytes;
# memoize the miss recipe.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-729; changes: memoize writer-based recipe.
@cache
def reference(
    platform: Platform, schema_sql: str = SCHEMA_SQL
) -> tuple[dict[str, dict[str, str]], dict[str, str], Image]:
    image = build_schema_columns(SINCE, schema_sql, platform=platform)
    with closing(sqlite3.connect(":memory:")) as ref:
        for statement in sqlitex.statements(schema_sql):
            ref.execute(statement)
        ref.execute(PLATFORM)
        for statement in sqlitex.statements(DEFERRED_INDEX_SQL):
            ref.execute(statement)
        objects = dict(
            ref.execute(
                "SELECT name,sql FROM sqlite_master WHERE type IN ('trigger','index') AND sql IS NOT NULL"
            )
        )
    return json.loads(image.data)["tables"], objects, image


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-699; changes: parse overlay bytes.
def cached_tables(data: bytes | None, schema_sql: str = SCHEMA_SQL) -> dict[str, dict[str, str]] | None:
    if data is None:
        return None
    try:
        blob = json.loads(data.decode("utf-8"))
    except ValueError, RecursionError:
        return None
    digest = hashlib.sha256(schema_sql.encode()).hexdigest()
    if not isinstance(blob, dict) or blob.get("schema_hash") != digest:
        return None
    tables = blob.get("tables")
    if isinstance(tables, dict) and all(
        isinstance(cols, dict) and all(isinstance(v, str) for v in cols.values()) for cols in tables.values()
    ):
        return tables
    return None


# Original: eligibility for the regenerable cache write.
def cache_miss(data: bytes | None) -> bool:
    return cached_tables(data) is None


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State, *, schema_sql: str = SCHEMA_SQL) -> bool:
    schema_sql = state.extra.schema_sql or schema_sql
    if cache_pending(state):
        return True
    tables = state.extra.schema_cache
    base, objects, _ = reference(state.machine.platform, schema_sql)
    if tables is None:
        tables = base
    if any(not sqlitex.table_exists(db, name) for name in base):
        return True
    if any(
        (live := sqlitex.columns(db, table))
        and any(col.casefold() not in {n.casefold() for n in live} for col in cols)
        for table, cols in tables.items()
    ):
        return True
    live = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type IN ('trigger','index')"))
    return any(
        name not in live or (sql.startswith("CREATE TRIGGER") and sql != live[name])
        for name, sql in objects.items()
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:915-915; changes: scoped stop
# on fatal DDL, preserving previous autocommitted statements.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:915-915; changes: stop on fatal DDL.
def run_base(db: Connection, state: State, *, schema_sql: str = SCHEMA_SQL) -> None:
    for stmt in sqlitex.statements(state.extra.schema_sql or schema_sql):
        try:
            db.execute(stmt)
        except sqlite3.Error:
            state.stop("Q01", "Base schema statement failed; schema open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-729,734-762; changes: quoted
# identifiers, engine cache writer and diagnostics; each ADD is still one SQLite statement.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:734-762; changes: staged cache writer, quoted names.
def run_columns(db: Connection, state: State, *, schema_sql: str = SCHEMA_SQL) -> None:
    tables = state.extra.schema_cache
    if tables is None:
        tables, _, image = reference(state.machine.platform, state.extra.schema_sql or schema_sql)
        save_cache(state, image)
    for table, cols in tables.items():
        try:
            live = {row[1] for row in db.execute(f"PRAGMA table_info({sqlitex.q(table)})")}
        except sqlite3.OperationalError:
            continue
        if not live:
            continue
        for name, definition in cols.items():
            if name in live:
                continue
            try:
                db.execute(f"ALTER TABLE {sqlitex.q(table)} ADD COLUMN {sqlitex.q(name)} {definition}")
            except sqlite3.OperationalError as error:
                if "duplicate column" not in str(error).lower() and sqlitex.is_lock_error(error):
                    state.stop("Q01", "Column reconciliation encountered a SQLite lock; open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:942-949; changes: scoped stop for fatal DDL only.
def run_deferred(db: Connection, state: State) -> None:
    with state.suppressed(sqlite3.OperationalError, source="v0.23.1:hermes_state_schema.py:942-949"):
        db.execute(PLATFORM)
    try:
        _deferred(db)
    except sqlite3.Error:
        state.stop("Q01", "Deferred schema statement failed; schema open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:281-313; changes: use statement iterator.
def _deferred(db: Connection, ddl: str = DEFERRED_INDEX_SQL) -> None:
    live = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    drop = None
    for statement in sqlitex.statements(ddl):
        upper = statement.upper()
        if upper.startswith("DROP TRIGGER IF EXISTS "):
            drop = statement
            continue
        if upper.startswith("CREATE TRIGGER IF NOT EXISTS "):
            desired = statement.replace("IF NOT EXISTS ", "", 1).rstrip(";")
            if live.get(desired.split(None, 3)[2]) == desired:
                drop = None
                continue
        if drop:
            db.execute(drop)
            drop = None
        db.execute(statement)
