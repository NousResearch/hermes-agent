"""Delivery queue and terminal tombstone declarations."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.deliveries_open_memory import WIDE, State, attempted, stop_on_input_error
from hermes_upgrade.passes.executions_open_memory import PREEXISTING_DAMAGE

# Copied from hermes-agent v2026.9.7 cron/delivery_queue.py:98-124; changes: extracted SQL.
DDL = (
    """CREATE TABLE IF NOT EXISTS deliveries (
                     execution_id TEXT PRIMARY KEY,
                     job_json TEXT NOT NULL,
                     content TEXT NOT NULL,
                     for_failure INTEGER NOT NULL DEFAULT 0,
                     status TEXT NOT NULL CHECK(status IN
                       ('pending','delivering','delivered','failed','unknown')),
                     owner_process_id TEXT,
                     owner_pid INTEGER,
                     owner_started_at INTEGER,
                     created_at TEXT NOT NULL,
                     finished_at TEXT,
                     error TEXT
                   )""",
    """CREATE TABLE IF NOT EXISTS delivery_tombstones (
                     execution_id TEXT PRIMARY KEY,
                     terminal_status TEXT NOT NULL CHECK(terminal_status IN
                       ('delivered','failed','unknown')),
                     finished_at TEXT
                   )""",
)


# A same-name view satisfies CREATE IF NOT EXISTS but not ALTER (whatever it exposes), so the
# release attempts the statement on every open; never introspect a view, whose columns need its
# source to resolve.
# Original: the ALTER is a no-op only on an ordinary table that already has the column.
def failure_bit_declared(db: sqlite3.Connection) -> bool:
    return sqlitex.table_exists(db, "deliveries") and sqlitex.has_column(db, "deliveries", "for_failure")


# Original: probe for the exact target declarations and mode updates.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return (
        bool(state.extra.damage)
        or (state.extra.private and "mode-not-decided" not in attempted(state))
        or state.extra.journal.enable_wal
        or not failure_bit_declared(db)
        or not (
            sqlitex.table_exists(db, "delivery_tombstones") or sqlitex.view_exists(db, "delivery_tombstones")
        )
    )


# Original: project the shared initializer's released literal indentation and CHECK choice.
def ddl_for(target: str) -> tuple[str, str]:
    delivery, tombstone = DDL
    if target in ("0.21.1", "0.21.2"):
        return delivery, tombstone
    delivery, tombstone = (s.replace("\n        ", "\n") for s in (delivery, tombstone))
    if target in WIDE:
        return (
            delivery.replace("'unknown'", "'unknown','suppressed'"),
            tombstone.replace("'unknown'", "'unknown','suppressed'"),
        )
    return delivery, tombstone


# Copied from hermes-agent v2026.9.7 cron/delivery_queue.py:97-124; changes: staged SQLite connection.
def declare(db: sqlite3.Connection, target: str) -> None:
    for ddl in ddl_for(target):
        db.execute(ddl)
    try:
        db.execute("ALTER TABLE deliveries ADD COLUMN for_failure INTEGER NOT NULL DEFAULT 0")
    except sqlite3.OperationalError as exc:
        if "duplicate column name" not in str(exc).lower():
            raise


# Copied from hermes-agent v2026.9.21 cron/delivery_queue.py:107-134; changes: select release CHECK by target.
def run(db: sqlite3.Connection, state: State) -> None:
    if state.extra.damage:
        state.stop("deliveries-open", f"{state.key}: {state.extra.damage}")
    try:
        declare(db, state.target)
    except sqlite3.DatabaseError as exc:
        stop_on_input_error(db, state, exc, "declare the queue schema")


VARIANTS = (
    Variant("deliveries-declared-schema", "0.21.1", pending, run, deviations=(PREEXISTING_DAMAGE,)),
    Variant("deliveries-declared-schema", "0.21.4", pending, run, deviations=(PREEXISTING_DAMAGE,)),
)
__all__ = ["VARIANTS", "declare"]
