"""One writable-open's memory and state_meta access shared by the state routines."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from sqlite3 import Connection
from typing import Literal

from hermes_upgrade.engine.api import UpgradeError
from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers import Image
from hermes_upgrade.passes.api import PassState

CACHE = "cache/schema_columns.json"
type JournalPolicy = Literal["wal", "delete", "cross-vm", "network", "vulnerable", "unknown"]


@dataclass(slots=True)
class Memory:
    original_version: int | None
    cache_miss: bool = False
    ladder_json_unsettled: bool = False
    floor_fresh: bool = False
    early_word_gap: bool = False
    schema_sql: str | None = None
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
    save_schema_cache: Callable[[Image], bool | None] | None = None
    rung_30_rebuilt_trigram: bool = False
    title_repair: Callable[[Connection], None] | None = None
    ladder_version: int | None = None
    ladder_entered: bool = False
    native_detached: bool = False
    cache_leaf_withheld: bool = False  # only the umask keeps the schema cache file from the pair (Q08)
    uncertain_workers: Callable[[], Iterator[str]] | None = None


type State = PassState[Memory]


@dataclass(slots=True)
class OpenAttempt:
    cache_failed: bool = False
    title_ended: bool = False
    wal_deferred: bool = False
    native_claim_reported: bool = False


def cache_pending(state: State) -> bool:
    return state.extra.cache_miss and not (
        isinstance(state.invocation, OpenAttempt) and state.invocation.cache_failed
    )


def save_cache(state: State, image: Image) -> None:
    writer = state.extra.save_schema_cache
    if (
        writer is not None
        and not (isinstance(state.invocation, OpenAttempt) and state.invocation.cache_failed)
        and writer(image) is False
        and isinstance(state.invocation, OpenAttempt)
    ):
        state.invocation.cache_failed = True


# Original: admit only a typed, unambiguous stamp before any write (state-schema.md §3).
class InvalidVersion(UpgradeError):
    pass


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:973-985; changes: typed all-row admission.
def version(db: Connection) -> int | None:
    if not sqlitex.has_column(db, "schema_version", "version"):
        return None
    stamp = None
    for (value,) in db.execute("SELECT version FROM schema_version"):
        if type(value) is not int:
            raise InvalidVersion("state.db: invalid schema version row; original family retained.")
        if stamp is not None and value != stamp:
            raise InvalidVersion("state.db: ambiguous schema version rows; original family retained.")
        stamp = value
    return stamp


def stamp_at_entry(db: Connection, state: State) -> None:
    state.extra.ladder_version = version(db)
    state.extra.ladder_entered = True


def ladder_version(db: Connection, state: State) -> int:
    stamp = state.extra.ladder_version if state.extra.ladder_entered else version(db)
    return stamp or 0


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


# Original: identify targets that still carry the native CJK family and its pre-33 open.
def retains_cjk(target: str) -> bool:
    if target in {"0.21.4", "0.21.5"}:
        return True
    if target in {"0.21.6", "0.21.7", "0.22.0", "0.22.2"}:
        return True
    if target == "0.22.1":
        return True
    return target in {"0.22.3", "0.22.4", "0.22.5"} or target in {"0.22.6", "0.22.7", "0.23.0"}


# Copied from hermes-agent v0.23.0 hermes_state_search.py:181-182; changes: typed connection.
def clear(db: Connection, *keys: str) -> None:
    db.execute(f"DELETE FROM state_meta WHERE key IN ({','.join('?' for _ in keys)})", keys)
