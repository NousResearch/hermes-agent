"""Drain positive intrinsic rowids, not potentially textual message IDs.

The release resumes at its saved UID cursor and walks even empty windows, saving
again when its time budget expires. Offline, skip those empty windows; if the next
populated window cannot bind its upper bound, keep the last committed checkpoint
without the completion flag. The schema publisher is independent of that flag.
"""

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
CHUNK = 2000
MAX_SQLITE_INT = 2**63 - 1


# The tags start from an absent cursor at the implicit 0 and save it only after a processed window
# (v0.22.3:hermes_state_schema.py:1152-1168; v1.0.2:persistence/sqlite/_schema.py:1364-1380), so an
# absent cursor stays absent until a window ran: a stored '0' is a state no tag passes through.
# Original: jump empty windows without changing the tagged range or binding an overflowing endpoint.
def bound(db: Connection, low: int, first: int) -> int | None:
    upper = low + CHUNK * ((first - low - 1) // CHUNK + 1)
    if upper > MAX_SQLITE_INT:
        if cursor_value(db, CURSOR) != low if present(db, CURSOR) else low != 0:
            put(db, CURSOR, str(low))
        return None
    return upper


# An absent cursor is the tags' implicit 0.
# Original: a checkpoint with only unbindable populated windows has no remaining offline work.
def pending(db: Connection, state: State, *, key: str = "rowid") -> bool:
    if not has_meta(db) or present(db, DONE) or not sqlitex.has_column(db, "messages", "message_uid"):
        return False
    try:
        low = cursor_value(db, CURSOR) if present(db, CURSOR) else 0
    except (ValueError, TypeError):
        return True  # A malformed cursor is handled by the writer.
    high = db.execute(f"SELECT MAX({key}) FROM messages").fetchone()[0]
    if type(high) is not int or high <= low:
        return True
    last = low + CHUNK * ((MAX_SQLITE_INT - low) // CHUNK)
    return high <= last or db.execute(
        f"SELECT 1 FROM messages WHERE {key}>? AND {key}<=? LIMIT 1", (low, last)
    ).fetchone() is not None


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
        upper = bound(db, low, first)
        if upper is None:
            return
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
