"""Replace the filtered trigram source and rebuild even after an interrupted swap."""

from sqlite3 import Connection, DatabaseError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    ladder_version,
)
from hermes_upgrade.routines.early_search import rung as early_rung
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "state-rung-30"
SINCE = "0.21.2"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5
        and 25 <= ladder_version(db, state) < 30
        and not f.inline(db)
        and sqlitex.table_exists(db, f.TRI)
        and "tool_calls" not in f.stored(db, f.TRI, "table").lower()
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:395-414; changes: scoped F04 failure;
# omit live rebuild admission.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:395-414; changes: staged adaptation (see above).
def run(db: Connection, state: State) -> None:
    if state.target in ("0.21.2", "0.21.3"):
        early_rung(db, state)
        return
    if state.extra.search_blocked or not pending(db, state):
        return
    try:
        if f.probe(db, f.TRI, state) is not True:
            state.hold("F04", "Cannot inspect existing trigram index; version withheld.")
            return
        if not f.known(db, f.TRI):
            state.hold("F04", "Unexpected trigram layout; version withheld.")
            return
        f.detach(db, f.TRI)
        db.execute("DROP VIEW IF EXISTS messages_fts_trigram_src")
        if not f.ensure(db, f.TRI, False, state):
            state.hold("F04", "Trigram index unavailable; version withheld.")
            return
        f.rebuild(db, f.TRI)
        state.extra.rung_30_rebuilt_trigram = True
    except DatabaseError:
        state.stop("F04", "Trigram ladder rebuild failed; open stopped.")
