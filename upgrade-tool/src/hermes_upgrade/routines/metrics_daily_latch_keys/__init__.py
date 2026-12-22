import sqlite3
from datetime import UTC, timedelta

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.metrics_latch_memory import State
from hermes_upgrade.routines.metrics_daily_latch_keys.eligibility import bases

ROUTINE = "metrics-daily-latch-keys"
_LOCAL_HISTORY_RETENTION_DAYS = 30


# Original: pure probe; only an eligible old key admits the work.
def pending(db: sqlite3.Connection, state: State) -> bool:
    try:
        return state.extra.existing and next(bases(db, state.target), None) is not None
    except sqlite3.Error:
        return True


# Copied from hermes-agent v1.0.2 hermes_cli/observability/shared_metrics.py:370-377; changes: none.
def _carry(db: sqlite3.Connection, base: str, cutoff: str) -> None:
    db.execute(
        "INSERT OR IGNORE INTO telemetry_state(key, value)"
        " SELECT ? || '@' || value, value FROM telemetry_state WHERE key = ?", (base, base),
    )
    db.execute(
        "DELETE FROM telemetry_state WHERE key = ? OR (key > ? AND key < ? AND value < ?)",
        (base, f"{base}@", f"{base}@\uffff", cutoff),
    )


# Original: one savepoint per base keeps the tagged committed prefix on failure.
def run(db: sqlite3.Connection, state: State) -> None:
    if not state.extra.existing:
        return
    try:
        old = tuple(bases(db, state.target))
        if not old:
            return
        today = state.machine.now().astimezone(UTC).date()
        cutoff = (today - timedelta(days=_LOCAL_HISTORY_RETENTION_DAYS)).isoformat()
        for base in old:
            with sqlitex.savepoint(db):
                _carry(db, base, cutoff)
    except sqlite3.Error:
        state.stop(ROUTINE, "Could not convert the daily latches in metrics.sqlite3.")


VARIANTS = (Variant(ROUTINE, "1.0.0", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
