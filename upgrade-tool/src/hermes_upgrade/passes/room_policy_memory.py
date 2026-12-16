"""Shared checks for the fixed policy checkpoint declarations of one admitted hosted store."""

import re
import sqlite3
from contextlib import nullcontext
from pathlib import PurePosixPath

from hermes_upgrade.lib.writers import since
from hermes_upgrade.passes.room_existing_memory import State, schema_transaction

ROUTINE = "rooms-policy-schema"
# v0.22.6:gateway/hosted_room_policy_checkpoint.py:21,121;
# v1.0.2:persistence/sqlite/gateway/hosted_room_policy.py:34,409.
MINIMUM_CAPACITY = 64
_DECLARATION = re.compile(r"\s*CREATE\s+(TABLE|INDEX)\s+IF\s+NOT\s+EXISTS\s+(\w+)", re.IGNORECASE)


def _declared(db: sqlite3.Connection, statement: str) -> bool:
    """Whether the tagged IF NOT EXISTS statement would be a no-op (a same-named table or view
    satisfies a table, only an index satisfies an index; any other holder makes SQLite raise)."""
    match = _DECLARATION.match(statement)
    if match is None:
        raise ValueError("not a tagged policy declaration")
    kinds = ("table", "view") if match[1].upper() == "TABLE" else ("index",)
    row = db.execute(
        f"SELECT 1 FROM sqlite_master WHERE name=? COLLATE NOCASE AND type IN ({','.join('?' * len(kinds))})",
        (match[2], *kinds),
    ).fetchone()
    return row is not None


def pending(db: sqlite3.Connection, state: State, statements: tuple[str, ...], capacity: str | None) -> bool:
    """Missing declaration, or (from 0.22.6) a singleton the constructor's MAX would still change."""
    if not state.extra.admitted:
        return state.extra.unreadable
    try:
        if not all(_declared(db, statement) for statement in statements):
            return True
        if capacity is None:
            return False
        row = db.execute(
            "SELECT max_active_events IS NOT MAX(max_active_events, ?) FROM hosted_room_policy_capacity"
            " WHERE singleton=1",
            (MINIMUM_CAPACITY,),
        ).fetchone()
        return row is None or bool(row[0])
    except sqlite3.Error:
        return True


def run(db: sqlite3.Connection, state: State, statements: tuple[str, ...], capacity: str | None) -> None:
    """The constructor's declarations, then from 0.22.6 its capacity upsert with the release constant.

    Through 0.23.2 every constructor connection is legacy-mode Python sqlite3, so each CREATE commits
    by itself and only the upsert runs in an implicit transaction. From 0.23.3 a ``state.db`` placement
    runs the whole unit in the holder's BEGIN IMMEDIATE; ``shared-state.db`` keeps the legacy form.
    """
    if state.extra.unreadable:
        state.stop(ROUTINE, f"{state.key}: cannot read hosted room policy schema")
    if not state.extra.admitted:
        return
    atomic = since(state.target, "0.23.3") and PurePosixPath(state.key).name == "state.db"
    current = None
    try:
        with schema_transaction(db) if atomic else nullcontext():
            for statement in statements:
                current = statement
                db.execute(statement)
            if capacity is not None:
                current = capacity
                db.execute(capacity, (MINIMUM_CAPACITY,))
                current = "hosted_room_policy_capacity"
                value = db.execute("SELECT max_active_events FROM hosted_room_policy_capacity"
                                   " WHERE singleton=1").fetchone()[0]
                int(value)
    except (sqlite3.Error, ValueError, TypeError) as failure:
        match = _DECLARATION.match(current or "")
        name = match[2] if match else (current or "").split("(", 1)[0].split()[-1]
        state.stop(ROUTINE, f"{state.key}: {name}: {failure}")
