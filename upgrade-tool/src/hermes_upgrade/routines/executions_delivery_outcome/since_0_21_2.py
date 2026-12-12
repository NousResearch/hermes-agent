"""Add the nullable outcome without inferring any historic delivery."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.executions_open_memory import State, add_column


# Original: probe for the column without mutating SQLite.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return not sqlitex.has_column(db, "executions", "delivery_outcome")


# Copied from hermes-agent v2026.9.11 cron/executions.py:77-77; changes: staged ALTER helper.
def run(db: sqlite3.Connection, state: State) -> None:
    add_column(db, state, "delivery_outcome TEXT")


VARIANT = Variant("executions-delivery-outcome", "0.21.2", pending, run)
