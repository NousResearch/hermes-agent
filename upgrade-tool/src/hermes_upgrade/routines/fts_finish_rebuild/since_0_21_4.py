"""Settle a claimed word/trigram rebuild using the released 500-ID windows."""

from sqlite3 import Connection, Error, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, clear, cursor_value, meta, present
from hermes_upgrade.routines.fts_reconcile_search_schema import layout as f

from .since_0_22_6 import _index, pending

ROUTINE = "fts-finish-rebuild"
SINCE = "0.21.4"


# Copied from hermes-agent v2026.9.21 hermes_state_search.py:312-338; changes: staged savepoint.
def _claim(db: Connection, state: State, high: int) -> int | None:
    with sqlitex.savepoint(db):
        if not present(db, f.PROGRESS):
            return None
        low = cursor_value(db, f.PROGRESS)
        if low >= high:
            return None
        upper = min(low + 500, high)
        _index(db, state, low, upper)
        db.execute("UPDATE state_meta SET value = ? WHERE key = ?", (str(upper), f.PROGRESS))
        return upper


# Copied from hermes-agent v2026.9.21 hermes_state_search.py:261-290; changes: staged savepoint.
def _finish(db: Connection, state: State) -> None:
    with sqlitex.savepoint(db):
        if present(db, f.HIGH):
            high = cursor_value(db, f.HIGH)
            _index(db, state, high - 1000, high + 1000, sweep=True)
        clear(db, f.HIGH, f.PROGRESS)


# Copied from hermes-agent v2026.9.21 hermes_state_search.py:312-350; changes: bound offline retries.
def run(db: Connection, state: State) -> None:
    if not pending(db, state):
        return
    try:
        high = cursor_value(db, f.HIGH)
        while True:
            try:
                upper = _claim(db, state, high)
            except OperationalError as error:
                with state.suppressed(OperationalError, source="v2026.9.21:hermes_state_search.py:339-343"):
                    raise error
                break  # The tagged caller retries; a stopped installation has no competing writer.
            if upper is None or upper == high:
                current_high = cursor_value(db, f.HIGH)
                if high <= 0 or (current_high > 0 and int(meta(db, f.PROGRESS) or 0) >= current_high):
                    _finish(db, state)
                    return
                break
            if high > 0:
                state.progress(max(0, upper), high)
    except (Error, ValueError, TypeError, OverflowError) as error:
        state.hold(
            "F06", f"Unsettled FTS frontier; retained the last committed progress ({type(error).__name__})."
        )
        return
    state.hold("F06", "Unsettled FTS frontier; retained the last committed progress.")
