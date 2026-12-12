"""Add the release's execution ledger column declarations."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.executions_open_memory import State, add_column

COLUMNS = ("handoff_pending INTEGER NOT NULL DEFAULT 0", "handoff_started_at REAL")


# Original: probe for the columns without mutating SQLite.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return any(not sqlitex.has_column(db, "executions", ddl.split()[0]) for ddl in COLUMNS)


# Copied from hermes-agent v2026.9.7 cron/executions.py:62-68; changes: iterate literal declarations.
def run(db: sqlite3.Connection, state: State) -> None:
    for ddl in COLUMNS:
        add_column(db, state, ddl)


VARIANT = Variant("executions-handoff-columns", "0.21.1", pending, run)
