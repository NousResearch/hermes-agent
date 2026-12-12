"""Replace broad UPDATE triggers only, without reindexing."""

from sqlite3 import Connection, Error

from hermes_upgrade.passes.state_open_memory import (
    State,
    present,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

ROUTINE = "fts-narrow-update-triggers"
SINCE = "0.23.1"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:237-267; changes: no holder flags.
def _broad(db: Connection, state: State) -> list[str]:
    if not state.extra.fts5 or present(db, "fts_stale") or f.probe(db, f.WORD, state) is not True:
        return []
    out = []
    for table in (f.WORD, f.TRI):
        sql = " ".join(f.stored(db, table + "_update", "trigger").upper().split())
        if "AFTER UPDATE ON " in sql and "AFTER UPDATE OF " not in sql:
            out.append(table)
    return out


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return bool(_broad(db, state))


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:245-265; changes: no holder flags;
# execute individual statements and stop the open on SQLite errors.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:245-265; changes: staged adaptation (see above).
def run(db: Connection, state: State) -> None:
    if state.extra.search_blocked:
        return
    broad = _broad(db, state)
    if not broad:
        return
    try:
        legacy = f.inline(db)
        for table in broad:
            db.execute(f"DROP TRIGGER IF EXISTS {table}_update")
        for table in (f.WORD, f.TRI):
            f.ensure(db, table, legacy, state)
    except Error:
        state.stop("F04", "FTS update trigger narrowing failed; open stopped.")
