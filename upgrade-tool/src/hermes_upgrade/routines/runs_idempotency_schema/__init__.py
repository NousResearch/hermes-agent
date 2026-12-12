import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.idempotency_open_memory import COLUMNS, TABLE, State, schema_pending

ROUTINE = 'runs-idempotency-schema'
# Tagged declarations: gateway/platforms/api_server_run_idempotency.py (see binding).
_DDL = (
    """CREATE TABLE IF NOT EXISTS run_idempotency (
                scope TEXT NOT NULL,
                idempotency_key TEXT NOT NULL,
                fingerprint TEXT NOT NULL,
                run_id TEXT NOT NULL,
                status_json TEXT NOT NULL,
                owner_pid INTEGER NOT NULL DEFAULT 0,
                owner_started INTEGER NOT NULL DEFAULT 0,
                retention_until REAL NOT NULL DEFAULT 0,
                acknowledged_at REAL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (scope, idempotency_key)
            )""",
    """CREATE UNIQUE INDEX IF NOT EXISTS run_idempotency_run_id ON run_idempotency(run_id)""",
)



# Original: a proved mode-only open is pending even with canonical declarations.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return state.extra.active and (state.extra.tighten or schema_pending(db))


# Original: reproduce the tagged declared opener, without applying live application writes.
def run(db: sqlite3.Connection, state: State) -> None:
    if state.extra.mode_only:
        return
    try:
        db.execute(_DDL[0])
        for column in COLUMNS:
            sqlitex.add_column_if_missing(db, TABLE, column)
    except sqlite3.Error:
        state.stop(ROUTINE, "Could not declare the run identity columns in runs_idempotency.db.")
    try:
        db.execute(_DDL[1])
    except sqlite3.IntegrityError:
        state.stop("O18", "Duplicate run IDs prevented run_idempotency_run_id in runs_idempotency.db.")
    except sqlite3.Error:
        state.stop(ROUTINE, "Could not declare run_idempotency_run_id in runs_idempotency.db.")


VARIANTS = (Variant(ROUTINE, '0.21.0', pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
