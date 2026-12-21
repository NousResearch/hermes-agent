"""Align recognized external word layouts without promoting inline indexes."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    present,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema import prepare

ROUTINE = "fts-align-word-source"
SINCE = "0.22.3"


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    if not state.extra.fts5 or present(db, "fts_stale") or not f.known(db, f.WORD) or f.inline(db):
        return False
    return "messages_fts_src" not in f.stored(db, f.WORD) or f.stored(db, "messages_fts_src", "view") not in (
        "",
        f.VIEW,
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:337-379; changes: pre-alignment cleanup
# at the start of this slot, no admission lock, fatal error stops this member.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:337-379; changes: cleanup first; no live admission.
def run(db: Connection, state: State) -> None:
    prepare(db, state)
    if state.extra.search_blocked or not pending(db, state):
        return
    try:
        if db.execute("SELECT 1 FROM messages LIMIT 1").fetchone():
            _align(db, state, populated=True)
        else:
            # The tagged executescript commits the preceding drops before starting its DDL.
            with sqlitex.savepoint(db):
                _drop_word(db)
            with state.suppressed(Error, source="v0.23.2:hermes_state_schema.py:369-378"):
                try:
                    f.ensure(db, f.WORD, False, state)
                    f.reset(db)
                except Error:
                    if pending(db, state):
                        state.stop("F04", "Word-source alignment failed; open stopped.")
                    # The next tagged open skips alignment and proceeds with ordinary ensure.
                    raise
    except Error:
        state.stop("F04", "Word-source alignment failed; open stopped.")


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:344-366; changes: explicit
# capability probes against the staged connection and individual script statements.
# Copied from hermes-agent v0.23.1 hermes_state_schema.py:344-366; changes: staged adaptation (see above).
def _align(db: Connection, state: State, *, populated: bool) -> None:
    _drop_word(db)
    f.ensure(db, f.WORD, False, state)
    if populated:
        f.rebuild(db, f.WORD)
        if present(db, f.HIGH):
            trigram = f.probe(db, f.TRI, state)
            if trigram:
                f.rebuild(db, f.TRI)
            elif trigram is None:
                f.detach(db, f.TRI)
    f.reset(db)


# Copied from hermes-agent v0.23.2 hermes_state_schema.py:345-351; changes: shared with atomic swap.
def _drop_word(db: Connection) -> None:
    f.detach(db, f.WORD)
    db.execute("DROP TABLE messages_fts")
    if f.stored(db, "messages_fts_src", "view") not in ("", f.VIEW):
        db.execute("DROP VIEW messages_fts_src")
