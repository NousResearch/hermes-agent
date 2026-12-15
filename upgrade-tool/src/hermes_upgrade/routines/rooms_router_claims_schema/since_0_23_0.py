import sqlite3

from hermes_upgrade.passes.room_open_memory import State

ROUTINE = "rooms-router-claims-schema"
SINCE = "0.23.0"

# Copied from hermes-agent v0.23.0 tui_gateway/hosted_room_router_call.py:85-87; changes: none.
_DDL = """CREATE TABLE IF NOT EXISTS hosted_room_router_claims (
    room_id TEXT NOT NULL, discussion_event_id TEXT NOT NULL, owner TEXT NOT NULL, expires_at REAL NOT NULL,
    PRIMARY KEY(room_id, discussion_event_id))"""


# Original: SQLite's tagged IF NOT EXISTS is a no-op for a case-insensitive table or view name.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return state.extra.existing and db.execute(
        "SELECT 1 FROM sqlite_master WHERE name=? COLLATE NOCASE AND type IN ('table','view')",
        ("hosted_room_router_claims",),
    ).fetchone() is None


# Copied from hermes-agent v0.23.0 tui_gateway/hosted_room_router_call.py:105-110; changes: DDL only.
def run(db: sqlite3.Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        db.execute(_DDL)
    except sqlite3.Error as error:
        state.stop("G24", f"{state.key}: hosted_room_router_claims declaration failed ({error}).")
