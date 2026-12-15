import sqlite3

from hermes_upgrade import RELEASES
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.retain_open_memory import State

ROUTINE = "retaindb-queue-schema"
_EARLY = RELEASES[:RELEASES.index("0.21.1")]
# v2026.8.13:plugins/memory/retaindb/__init__.py:384-388.
_EARLY_DDL = """CREATE TABLE IF NOT EXISTS pending (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT, session_id TEXT, messages_json TEXT,
            created_at TEXT, last_error TEXT
        )"""
# v2026.9.7:plugins/memory/retaindb/__init__.py:194-195.
_DDL = ("CREATE TABLE IF NOT EXISTS pending (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, "
        "session_id TEXT, messages_json TEXT, created_at TEXT, last_error TEXT)")


# Original: declare only on an existing queue, not an inactive installation.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return state.extra.existing and db.execute(
        "SELECT 1 FROM sqlite_schema WHERE name='pending' COLLATE NOCASE AND type IN ('table','view')",
    ).fetchone() is None


# Copied from hermes-agent v2026.8.13 plugins/memory/retaindb/__init__.py:381-390; changes: DDL only.
def run(db: sqlite3.Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        db.execute(_EARLY_DDL if state.target in _EARLY else _DDL)
    except sqlite3.Error:
        state.stop(ROUTINE, "The RetainDB queue could not be declared.")


VARIANTS = (Variant(ROUTINE, "0.20.0", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
