"""Drain the original message id cursor without replacing ordered ids with rowids.

Later release opens resume the saved cursor, walking empty windows under their
budget. The offline drain jumps empty windows, never binds an overflowing upper
bound, and leaves schema publication independent of UID completion.
"""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State, clear, cursor_value, present, put

from .since_0_22_3 import CURSOR, DONE, bound
from .since_0_22_3 import pending as rowid_pending

ROUTINE = "messages-uid-backfill"
SINCE = "0.21.6"


# Original: the ID-based worker shares the checkpoint admission rule with the rowid worker.
def pending(db: Connection, state: State) -> bool:
    return rowid_pending(db, state, key="id")


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:1113-1137; changes: offline drain and S07.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        low = cursor_value(db, CURSOR) if present(db, CURSOR) else 0
        high = db.execute("SELECT MAX(id) FROM messages").fetchone()[0] or 0
        if type(high) is not int:
            raise ValueError("unsupported message id")
        while low < high:
            first = db.execute("SELECT id FROM messages WHERE id > ? ORDER BY id LIMIT 1", (low,)).fetchone()[
                0
            ]
            # Skip only empty windows; the populated window retains the tag's uncapped bound.
            upper = bound(db, low, first)
            if upper is None:
                return
            db.execute(
                "UPDATE messages SET message_uid = lower(hex(randomblob(16))) "
                "WHERE id > ? AND id <= ? AND message_uid IS NULL",
                (low, upper),
            )
            low = upper
            if high > 0:
                state.progress(min(high, max(low, 0)), high)
        put(db, DONE, "1")
        clear(db, CURSOR)
    except Error, OverflowError:
        state.stop("S07", "UID backfill failed; retained earlier commits and stopped this open.")
    except TypeError, ValueError:
        state.stop("S07", "UID backfill did not settle; retained its cursor and earlier chunks.")
