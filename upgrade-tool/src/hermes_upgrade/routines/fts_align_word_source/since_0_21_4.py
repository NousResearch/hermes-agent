"""Rebuild only the raw external word index and publish its alignment stamp."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, meta, present, put
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema import prepare

ROUTINE = "fts-align-word-source"
SINCE = "0.21.4"


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:350-362; changes: staged guard.
def pending(db: Connection, state: State) -> bool:
    word = f.stored(db, f.WORD, "table")
    return (
        state.extra.fts5
        and not present(db, "fts_stale")
        and "tool_name" in word
        and "messages_fts_src" not in word
    )


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:364-374; changes: stage DDL; keep later stamps.
def _drop_word(db: Connection) -> None:
    f.detach(db, f.WORD)
    db.execute("DROP TABLE IF EXISTS messages_fts")


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:370-374; changes: retain later stamps.
def _publish_alignment(db: Connection) -> None:
    f.reset(db)
    marker = meta(db, "fts_storage_version")
    if not (isinstance(marker, str) and marker.isdecimal() and int(marker) > 3):
        put(db, "fts_storage_version", "3")


# Copied from hermes-agent v0.22.1 hermes_state_schema.py:375-388; changes: staged open owns admission.
def run(db: Connection, state: State) -> None:
    prepare(db, state)
    if state.extra.search_blocked or not pending(db, state):
        return
    try:
        if db.execute("SELECT 1 FROM messages LIMIT 1").fetchone():
            _drop_word(db)
            f.ensure(db, f.WORD, False, state)
            f.rebuild(db, f.WORD)
            _publish_alignment(db)
        else:
            # executescript commits the drops before creating the replacement.
            with sqlitex.savepoint(db):
                _drop_word(db)
            with state.suppressed(Error, source="v0.22.1:hermes_state_schema.py:376-385"):
                f.ensure(db, f.WORD, False, state)
                _publish_alignment(db)
    except Error:
        state.stop("F04", "Word-source alignment failed; open stopped.")
