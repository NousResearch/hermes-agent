"""Floor ledger schema; no incident table or column backfill at this release."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.executions_open_memory import State

ROUTINE = "executions-declared-schema"
SINCE = "0.20.0"

# Copied from hermes-agent v2026.8.3 cron/executions.py:40-62; changes: none to SQL.
DDL = """CREATE TABLE IF NOT EXISTS executions (
             id TEXT PRIMARY KEY,
             job_id TEXT NOT NULL,
             source TEXT NOT NULL,
             process_id TEXT NOT NULL,
             pid INTEGER NOT NULL,
             process_started_at INTEGER,
             status TEXT NOT NULL CHECK(status IN
               ('claimed','running','completed','failed','unknown')),
             claimed_at TEXT NOT NULL,
             started_at TEXT,
             finished_at TEXT,
             error TEXT
           )"""
INDEXES = {
    "idx_executions_job_claimed": "CREATE INDEX IF NOT EXISTS idx_executions_job_claimed "
    "ON executions(job_id, claimed_at DESC, id DESC)",
    "idx_executions_status_claimed": "CREATE INDEX IF NOT EXISTS idx_executions_status_claimed "
    "ON executions(status, claimed_at DESC, id DESC)",
}


# Original: declare probe work without creating a store or changing its journal mode.
def base_pending(db: sqlite3.Connection, state: State) -> bool:
    return state.extra.enable_wal or not sqlitex.table_exists(db, "executions")


# Copied from hermes-agent v2026.8.3 cron/executions.py:39-54; changes: use staged connection.
def base(db: sqlite3.Connection, state: State) -> None:
    db.execute(DDL)


# Original: check the object names used by the tagged IF NOT EXISTS statements.
def indexes_pending(db: sqlite3.Connection, state: State) -> bool:
    return any(not sqlitex.index_exists(db, name) for name in INDEXES)


# Copied from hermes-agent v2026.8.3 cron/executions.py:55-62; changes: iterate literal statements.
def indexes(db: sqlite3.Connection, state: State) -> None:
    for sql in INDEXES.values():
        db.execute(sql)


# Original: generated plan has placeholders for phases not present at the floor.
def no_pending(db: sqlite3.Connection, state: State) -> bool:
    return False


# Original: generated plan has placeholders for phases not present at the floor.
def absent_phase(db: sqlite3.Connection, state: State) -> None:
    return None


PENDING = {"base": base_pending, "indexes": indexes_pending, "tail": no_pending, "incidents": no_pending}
PHASES = {"base": base, "indexes": indexes, "tail": absent_phase, "incidents": absent_phase}
