"""Inline handoff fields on creation; occurrence index after ALTER."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.executions_open_memory import State

from . import since_0_20_0 as floor
from . import since_0_20_6 as incident

ROUTINE = floor.ROUTINE
SINCE = "0.21.1"

# Copied from hermes-agent v2026.9.7 cron/executions.py:43-58,79-81; changes: reuse equal SQL.
DDL = floor.DDL.replace(
    "             claimed_at TEXT NOT NULL,",
    "             handoff_pending INTEGER NOT NULL DEFAULT 0,\n"
    "             handoff_started_at REAL,\n"
    "             claimed_at TEXT NOT NULL,",
)
INDEX = "idx_executions_occurrence"
INDEX_SQL = (
    "CREATE INDEX IF NOT EXISTS idx_executions_occurrence "
    "ON executions(job_id, scheduled_instant) WHERE status='completed'"
)


# Copied from hermes-agent v2026.9.7 cron/executions.py:42-59; changes: use staged connection.
def base(db: sqlite3.Connection, state: State) -> None:
    db.execute(DDL)


# Original: mirror the release's conditional index creation.
def tail_pending(db: sqlite3.Connection, state: State) -> bool:
    return not sqlitex.index_exists(db, INDEX)


# Copied from hermes-agent v2026.9.7 cron/executions.py:78-81; changes: use staged connection.
def tail(db: sqlite3.Connection, state: State) -> None:
    db.execute(INDEX_SQL)


PENDING = incident.PENDING | {"tail": tail_pending}
PHASES = incident.PHASES | {"base": base, "tail": tail}
