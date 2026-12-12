"""Drain positive intrinsic rowids, not potentially textual message IDs."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    clear,
    cursor_value,
    has_meta,
    present,
    put,
)

ROUTINE = "messages-uid-backfill"
SINCE = "0.22.3"


DONE = "message_uid_backfill"
CURSOR = DONE + "_id"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return has_meta(db) and not present(db, DONE) and sqlitex.has_column(db, "messages", "message_uid")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1093-1093,1140-1156;
# changes: report fatal SQLite errors without discarding earlier autocommitted chunks.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1093-1093; changes: staged adaptation (see above).
def run(db: Connection, state: State) -> None:
    try:
        _advance(db, state)
    except (Error, OverflowError):
        state.stop("S07", "UID backfill failed; retained earlier commits and stopped this open.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1140-1156; changes: drain without
# deadline, jump empty windows, and stop on invalid cursor instead of raising from int.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1140-1156; changes: staged adaptation (see above).
def _advance(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        low = cursor_value(db, CURSOR) if present(db, CURSOR) else 0
    except TypeError, ValueError:
        state.stop("S07", "Invalid UID cursor retained; schema version withheld.")
    high = db.execute("SELECT max(rowid) FROM messages").fetchone()[0] or 0
    while low < high:
        # Skip wholly empty windows even across very large gaps.
        first = db.execute(
            "SELECT rowid FROM messages WHERE rowid>? ORDER BY rowid LIMIT 1", (low,)
        ).fetchone()[0]
        upper = low + 2000 * ((first - low - 1) // 2000 + 1)
        db.execute(
            "UPDATE messages SET message_uid=lower(hex(randomblob(16))) "
            "WHERE rowid>? AND rowid<=? AND message_uid IS NULL",
            (low, upper),
        )
        low = upper
        if high > 0:
            state.progress(min(high, max(low, 0)), high)
    put(db, DONE, "1")
    clear(db, CURSOR)
