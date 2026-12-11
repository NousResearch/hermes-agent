"""One writable-open's memory and state_meta access shared by the state routines."""

from dataclasses import dataclass
from sqlite3 import Connection

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import PassState

CACHE = "cache/schema_columns.json"


@dataclass(slots=True)
class Memory:
    original_version: int | None
    cache_miss: bool = False
    fts5: bool = True
    trigram: bool = True
    title_collision: bool = False
    enable_wal: bool = False
    journal_policy: str = "wal"
    needs_mode: bool = False
    search_blocked: bool = False


type State = PassState[Memory]


def version(db: Connection) -> int | None:
    if not sqlitex.has_column(db, "schema_version", "version"):
        return None
    row = db.execute("SELECT version FROM schema_version LIMIT 1").fetchone()
    if row and type(row[0]) is not int:
        raise UpgradeError("state.db: invalid schema version")
    return row[0] if row else None


def has_meta(db: Connection) -> bool:
    return {"key", "value"} <= sqlitex.columns(db, "state_meta").keys()


def present(db: Connection, key: str) -> bool:
    return has_meta(db) and db.execute("SELECT 1 FROM state_meta WHERE key=?", (key,)).fetchone() is not None


def meta(db: Connection, key: str) -> str | None:
    if has_meta(db) and (row := db.execute("SELECT value FROM state_meta WHERE key=?", (key,)).fetchone()):
        return row[0]
    return None


def put(db: Connection, key: str, value: str) -> None:
    db.execute(
        "INSERT INTO state_meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
        (key, value),
    )


def cursor_value(db: Connection, key: str) -> int:
    """An absent or NULL checkpoint is not a recorded zero."""
    value = meta(db, key)
    if value is None:
        raise ValueError(f"Missing {key}")
    number = int(value)
    if not -(2**63) <= number < 2**63:
        raise ValueError(f"Out-of-range {key}")
    return number


def clear(db: Connection, *keys: str) -> None:
    db.executemany("DELETE FROM state_meta WHERE key=?", ((key,) for key in keys))
