"""The one owner UPDATE both callers run; the callers differ in whose name they pass."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.owner_boot_memory import State

ROUTINE = "sessions-owner-profile"

# Copied from hermes-agent v2026.8.27 hermes_state.py:9410-9425; changes: WHERE factored for the probe.
# Identical SQL: v0.22.1 hermes_state_sessions.py:882-887;
# v1.0.2 persistence/sqlite/conversation/_store/sessions.py:896-901.
_WHERE = "profile_name IS NULL OR TRIM(profile_name) = ''"


# A store without the column has nothing to stamp: the tagged UPDATE fails there and the caller logs it.
# Original: read-only test of the tagged WHERE.
def pending(db: sqlite3.Connection, owner: str) -> bool:
    return bool(owner) and sqlitex.has_column(db, "sessions", "profile_name") and (
        db.execute(f"SELECT 1 FROM sessions WHERE {_WHERE} LIMIT 1").fetchone() is not None
    )


# Copied from hermes-agent v0.22.1 hermes_state_sessions.py:871-887; changes: savepoint, no rowcount.
def run(db: sqlite3.Connection, state: State, owner: str, *, source: str) -> None:
    if pending(db, owner):
        with state.suppressed(sqlite3.Error, source=source), sqlitex.savepoint(db):
            db.execute(f"UPDATE sessions SET profile_name = ? WHERE {_WHERE}", (owner,))
