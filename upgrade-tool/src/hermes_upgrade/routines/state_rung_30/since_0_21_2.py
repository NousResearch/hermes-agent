"""Replace the filtered trigram source and rebuild even after an interrupted swap."""

from sqlite3 import Connection

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    version,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "state-rung-30"
SINCE = "0.21.2"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5
        and 25 <= (version(db) or 0) < 30
        and not f.inline(db)
        and sqlitex.table_exists(db, f.TRI)
        and "tool_calls" not in f.stored(db, f.TRI).lower()
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:395-414; changes: explicit stamp veto.
def run(db: Connection, state: State) -> None:
    if state.extra.search_blocked or not pending(db, state):
        return
    if not state.extra.trigram:
        state.hold("F04", "Cannot inspect existing trigram index; version withheld.")
        return
    if not f.known(db, f.TRI):
        raise UpgradeError("state.db: unrecognized trigram layout")
    db.execute("SELECT * FROM messages_fts_trigram LIMIT 0")
    f.detach(db, f.TRI)
    db.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
    f.ensure(db, f.TRI, False)
    f.rebuild(db, f.TRI)
