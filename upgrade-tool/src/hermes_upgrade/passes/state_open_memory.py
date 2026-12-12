"""One writable-open's memory and state_meta access shared by the state routines."""

from collections.abc import Callable
from dataclasses import dataclass
from sqlite3 import Connection
from typing import Literal

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import Image
from hermes_upgrade.passes.api import PassState

CACHE = "cache/schema_columns.json"
type JournalPolicy = Literal["wal", "delete", "cross-vm", "vulnerable", "unknown"]


@dataclass(slots=True)
class Memory:
    original_version: int | None
    cache_miss: bool = False
    fts5: bool = True
    trigram: bool = True
    title_collision: bool = False
    enable_wal: bool = False
    journal_policy: JournalPolicy = "wal"
    needs_mode: bool = False
    search_blocked: bool = False
    orphan_families: tuple[str, ...] | None = None
    legacy_fts: bool | None = None
    schema_cache: dict[str, dict[str, str]] | None = None
    save_schema_cache: Callable[[Image], None] | None = None


type State = PassState[Memory]


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:973-985; changes: missing-column
# probe and typed admission; conflicting rows are not consolidated.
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
