"""Drain a claimed external frontier and sweep only missing boundary rows."""

from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    clear,
    cursor_value,
    present,
    put,
)
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f
from hermes_upgrade.routines.fts_reconcile_search_schema.ddl import eligible

ROUTINE = "fts-finish-rebuild"
SINCE = "0.22.6"


# Copied from hermes-agent v0.23.1 hermes_state_search.py:341-367; changes: shared sweep suffix.
WORD = """INSERT INTO messages_fts(rowid,content,tool_name,tool_calls)
 SELECT m.id,CASE WHEN m.role='tool' THEN substr(COALESCE(m.content,''),1,8192) ELSE m.content END,
 m.tool_name,m.tool_calls FROM messages m WHERE m.id>? AND m.id<=?"""
TRI = f"""INSERT INTO messages_fts_trigram(rowid,content,tool_name)
 SELECT m.id,m.content,m.tool_name FROM messages m JOIN sessions s ON s.id=m.session_id
 WHERE m.id>? AND m.id<=? AND m.role<>'tool' AND {eligible("s.")}"""


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return (
        state.extra.fts5
        and present(db, f.HIGH)
        and not present(db, "fts_stale")
        and f.known(db, f.WORD)
        and not f.inline(db)
    )


# Copied from hermes-agent v0.23.1 hermes_state_search.py:341-367; changes: parameterized sweep.
def _index(db: Connection, state: State, low: int, high: int, *, sweep: bool = False) -> None:
    for name, sql in ((f.WORD, WORD), (f.TRI, TRI)):
        if name == f.TRI and not (state.extra.trigram and sqlitex.table_exists(db, name)):
            continue
        suffix = f" AND NOT EXISTS (SELECT 1 FROM {name}_docsize d WHERE d.id=m.id)" if sweep else ""
        db.execute(sql + suffix, (low, high))


# Copied from hermes-agent v0.23.1 hermes_state_search.py:366-434; changes: UPSERT; skip cursor if high<=0.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        high = cursor_value(db, f.HIGH)
        while True:
            with sqlitex.savepoint(db):
                low = cursor_value(db, f.PROGRESS) if high > 0 else high
                if low >= high:
                    _index(db, state, high - 1000, high + 1000, sweep=True)
                    clear(db, f.HIGH, f.PROGRESS)
                    return
                row = db.execute(
                    "SELECT id FROM messages WHERE id>? AND id<=? ORDER BY id LIMIT 1 OFFSET 499", (low, high)
                ).fetchone()
                upper = int(row[0]) if row else high
                if not low < upper <= high:
                    raise ValueError("stalled FTS cursor")
                _index(db, state, low, upper)
                put(db, f.PROGRESS, str(upper))
            if high > 0:
                state.progress(max(0, upper), high)
    except ValueError, TypeError, OverflowError:
        state.hold("F06", "Invalid FTS frontier; retained the last committed progress.")
