"""Replace broad UPDATE triggers only, without reindexing."""

from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    present,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "fts-narrow-update-triggers"
SINCE = "0.23.1"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:237-267; changes: no holder flags.
def _broad(db: Connection, state: State) -> list[str]:
    if not state.extra.fts5 or present(db, "fts_stale") or not sqlitex.table_exists(db, f.WORD):
        return []
    out = []
    for table in (f.WORD, f.TRI):
        sql = " ".join(f.stored(db, table + "_update").upper().split())
        if "AFTER UPDATE ON " in sql and "AFTER UPDATE OF " not in sql:
            out.append(table)
    return out


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return bool(_broad(db, state))


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:245-265; changes: per-family drop and ensure.
def run(db: Connection, state: State) -> None:
    if state.extra.search_blocked:
        return
    for table in _broad(db, state):
        db.execute(f"DROP TRIGGER {table}_update")
        if table == f.WORD or state.extra.trigram:
            f.ensure(db, table, f.inline(db))
