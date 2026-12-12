"""Clear duplicate aliases except for the largest rowid."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import State

from .since_0_21_6 import pending as pending

ROUTINE = "sessions-duplicate-titles"
SINCE = "0.20.0"


# Copied from hermes-agent v2026.8.3 hermes_state_schema.py:946-966; changes: split guarded update from retry.
def run(db: Connection, state: State) -> None:
    if not state.extra.title_collision:
        return
    try:
        db.execute("""UPDATE sessions AS older
                       SET title = NULL
                       WHERE title IS NOT NULL
                         AND EXISTS (
                             SELECT 1 FROM sessions AS newer
                             WHERE newer.title = older.title
                               AND newer.rowid > older.rowid
                         )""")
    except Error as error:
        state.extra.title_collision = False
        with state.suppressed(Error, source="v2026.8.3:hermes_state_schema.py:965-966"):
            raise error
