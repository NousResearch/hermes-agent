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
)

from .ddl import DEFERRED_INDEX_SQL, SCHEMA_SQL

ROUTINE = "state-declared-schema"
SINCE = "0.23.1"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:944-951; changes: joined strings.
PLATFORM = (
    "CREATE INDEX IF NOT EXISTS idx_messages_platform_msg_id ON messages(session_id, "
    "platform_message_id) WHERE platform_message_id IS NOT NULL"
)


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-729; changes: recompute tables even on hit.
@cache
def reference(platform: Platform) -> tuple[dict[str, dict[str, str]], dict[str, str], Image]:
    image = build_schema_columns(SINCE, SCHEMA_SQL, platform=platform)
    with closing(sqlite3.connect(":memory:")) as ref:
        for statement in sqlitex.statements(SCHEMA_SQL):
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


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:688-729; changes: recompute tables even on hit.
def cache_miss(data: bytes | None) -> bool:
    if data is None:
        return True
    try:
        blob = json.loads(data.decode())
    except ValueError, RecursionError:
        return True
    return not (
        isinstance(blob, dict)
        and blob.get("schema_hash") == hashlib.sha256(SCHEMA_SQL.encode()).hexdigest()
        and isinstance(blob.get("tables"), dict)
        and all(
            isinstance(cols, dict) and all(isinstance(v, str) for v in cols.values())
            for cols in blob["tables"].values()
        )
    )


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    if state.extra.cache_miss:
        return True
    tables, objects, _ = reference(state.machine.platform)
    if any(not cols.keys() <= sqlitex.columns(db, name).keys() for name, cols in tables.items()):
        return True
    live = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type IN ('trigger','index')"))
    return any(
        name not in live or (sql.startswith("CREATE TRIGGER") and sql != live[name])
        for name, sql in objects.items()
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:915-915; changes: stop on missing index column.
def run_base(db: Connection, state: State) -> None:
    for stmt in sqlitex.statements(SCHEMA_SQL):
        try:
            db.execute(stmt)
        except sqlite3.OperationalError as exc:
            if "no such column" not in str(exc):
                raise
            state.stop("Q01", "Missing base index column; schema open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:734-762; changes: use trusted definitions.
def run_columns(db: Connection, state: State) -> None:
    # Never execute data from the recomputable JSON cache as SQL.
    for table, cols in reference(state.machine.platform)[0].items():
        if live := sqlitex.columns(db, table):
            for name, definition in cols.items():
                if name not in live:
                    try:
                        db.execute(
                            f"ALTER TABLE {sqlitex.q(table)} ADD COLUMN {sqlitex.q(name)} {definition}"
                        )
                    except sqlite3.OperationalError as error:
                        if "locked" in str(error).lower() or "busy" in str(error).lower():
                            raise


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:942-949; changes: split script into statements.
def run_deferred(db: Connection, state: State) -> None:
    with state.suppressed(sqlite3.OperationalError, source="v0.23.1:hermes_state_schema.py:942-949"):
        db.execute(PLATFORM)
    live = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    for stmt in sqlitex.statements(DEFERRED_INDEX_SQL):
        if stmt.startswith("DROP TRIGGER IF EXISTS "):
            name = stmt.split()[-1].rstrip(";")
            if live.get(name) == reference(state.machine.platform)[1][name]:
                continue
        db.execute(stmt)
