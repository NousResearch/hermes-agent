"""One member's proven idempotency opener scope."""

import sqlite3
from dataclasses import dataclass

from hermes_upgrade.engine.api import HomeView
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.other_store_boundary import followed

MODE_SUFFIXES = ("", "-wal", "-shm")
TABLE = 'run_idempotency'
INDEX = 'run_idempotency_run_id'
COLUMNS = (
    'owner_pid INTEGER NOT NULL DEFAULT 0',
    'owner_started INTEGER NOT NULL DEFAULT 0',
    'retention_until REAL NOT NULL DEFAULT 0',
    'acknowledged_at REAL',
)


def schema_pending(db: sqlite3.Connection) -> bool:
    try:
        return (not sqlitex.table_exists(db, TABLE)
                or any(not sqlitex.has_column(db, TABLE, col.split()[0]) for col in COLUMNS)
                or not sqlitex.index_exists(db, INDEX))
    except sqlite3.Error:
        return True


def needs_mode(home: HomeView, key: str) -> bool:
    try:
        info = followed(home, key)
    except (OSError, ValueError):
        # The release's own chmod of an entry it cannot look up fails, and it goes on. The main file and
        # a companion SQLite uses were looked at by the store boundary before this.
        return False
    return info is not None and info.mode != 0o600 and info.owned_by_effective_user is not False


@dataclass(frozen=True, slots=True)
class Memory:
    active: bool
    tighten: bool = False
    mode_only: bool = False


type State = PassState[Memory]
