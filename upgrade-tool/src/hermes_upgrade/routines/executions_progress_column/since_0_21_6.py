"""Declare the nullable progress timestamp without inventing a heartbeat."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.executions_open_memory import State, add_column


# Original: observe the column without staging a write.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return not sqlitex.has_column(db, "executions", "progress_at")


# Copied from hermes-agent v0.21.6 cron/executions.py:94-94; changes: staged ALTER helper.
def run(db: sqlite3.Connection, state: State) -> None:
    add_column(db, state, "progress_at TEXT")


VARIANT = Variant("executions-progress-column", "0.21.6", pending, run)
