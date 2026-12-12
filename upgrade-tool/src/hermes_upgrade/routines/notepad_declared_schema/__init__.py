"""The unchanged notes declaration carried by every target."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.notepad_open_memory import State


# Original: the release only creates the missing named table.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return state.extra.enable_wal or not sqlitex.table_exists(db, "cron_notepad")


# Copied from hermes-agent v2026.8.13 cron/notepad.py:52-60; changes: staged SQLite connection.
def run(db: sqlite3.Connection, state: State) -> None:
    db.execute(
        """CREATE TABLE IF NOT EXISTS cron_notepad (
             job_id TEXT NOT NULL,
             key TEXT NOT NULL,
             value TEXT NOT NULL,
             updated_at TEXT NOT NULL,
             PRIMARY KEY (job_id, key)
           )"""
    )


VARIANTS = (Variant("notepad-declared-schema", "0.20.1", pending, run),)
