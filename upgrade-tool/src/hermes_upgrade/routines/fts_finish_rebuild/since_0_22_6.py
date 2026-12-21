"""Drain a claimed external frontier and sweep only missing boundary rows."""

from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    clear,
    cursor_value,
    present,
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


# Copied from hermes-agent v0.23.1 hermes_state_search.py:341-367; changes: parameterized sweep; F07.
def _index(db: Connection, state: State, low: int, high: int, *, sweep: bool = False) -> None:
    for name, sql in ((f.WORD, WORD), (f.TRI, TRI)):
        if name == f.TRI and (
            (not sweep and state.extra.rung_30_rebuilt_trigram) or f.probe(db, name, state) is not True
        ):
            continue
        suffix = f" AND NOT EXISTS (SELECT 1 FROM {name}_docsize d WHERE d.id=m.id)" if sweep else ""
        db.execute(sql + suffix, (low, high))


# Copied from hermes-agent v0.23.1 hermes_state_search.py:395-428; changes: fixed 500-row
# claims on an offline connection; return the upper ID for the progress indicator.
# Copied from hermes-agent v0.23.1 hermes_state_search.py:395-428; changes: fixed claims; emit upper ID.
def _claim(db: Connection, state: State, high: int) -> int | None:
    with sqlitex.savepoint(db):
        if not present(db, f.PROGRESS):
            return None
        low = cursor_value(db, f.PROGRESS)
        if low >= high:
            return None
        row = db.execute(
            "SELECT id FROM messages WHERE id>? AND id<=? ORDER BY id LIMIT 1 OFFSET 499", (low, high)
        ).fetchone()
        upper = int(row[0]) if row else high
        if not low < upper <= high:
            raise ValueError("stalled FTS cursor")
        _index(db, state, low, upper)
        db.execute("UPDATE state_meta SET value=? WHERE key=?", (str(upper), f.PROGRESS))
        return upper


# Copied from hermes-agent v0.23.1 hermes_state_search.py:325-335,369-434; changes: drain
# without background scheduling; report unsettled progress instead of spinning or aborting the migration.
# Copied from hermes-agent v0.23.1 hermes_state_search.py:369-434; changes: staged adaptation (see above).
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        high = cursor_value(db, f.HIGH)
        while (upper := _claim(db, state, high)) is not None:
            if high > 0:
                state.progress(max(0, upper), high)
            if upper == high:
                break
        current_high = cursor_value(db, f.HIGH)
        current_low = cursor_value(db, f.PROGRESS) if present(db, f.PROGRESS) else 0
        if high <= 0 or 0 < current_high <= current_low:
            with sqlitex.savepoint(db):
                _index(db, state, current_high - 1000, current_high + 1000, sweep=True)
                clear(db, f.HIGH, f.PROGRESS)
            return
        raise ValueError("incomplete FTS claim")
    except (Error, ValueError, TypeError, OverflowError) as error:
        state.hold(
            "F06", f"Unsettled FTS frontier; retained the last committed progress ({type(error).__name__})."
        )
