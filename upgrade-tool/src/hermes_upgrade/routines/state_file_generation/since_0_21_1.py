"""Tie the application header to a once-per-file generation token."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import (
    State,
    has_meta,
    meta,
)

ROUTINE = "state-file-generation"
SINCE = "0.21.1"


KEY = "db_file_generation"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return has_meta(db) and (not meta(db, KEY) or db.execute("PRAGMA application_id").fetchone()[0] == 0)


# Copied from hermes-agent v0.23.1 hermes_state.py:1191-1224; changes: no lock; engine checkpoints.
def run(db: Connection, state: State) -> None:
    with state.suppressed(Error, source="v0.23.1:hermes_state.py:1191-1224"):
        _stamp(db, state)


# Copied from hermes-agent v0.23.1 hermes_state.py:1191-1217; changes: stop on invalid hex;
# engine handles checkpoint.
# Copied from hermes-agent v0.23.1 hermes_state.py:1191-1217; changes: stop on invalid hex; engine checkpoint.
def _stamp(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    token = state.machine.new_uuid_hex()
    if not meta(db, KEY):
        db.execute("INSERT OR IGNORE INTO state_meta(key,value) VALUES(?,?)", (KEY, token))
    if not db.execute("PRAGMA application_id").fetchone()[0]:
        try:
            ident = (int(str(meta(db, KEY) or token)[:8], 16) & 0x7FFFFFFF) or 1
        except ValueError:
            state.stop("Q01", "Invalid generation token retained; application ID not set.")
        db.execute(f"PRAGMA application_id={ident}")
