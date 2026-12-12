import hashlib
import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.responses_open_memory import State, constructor_pending, terminal

ROUTINE = "response-admission-settlement"
_PENDING = (
    "SELECT a.admission_id, k.request_key FROM response_keys k JOIN response_admissions a "
    "ON a.request_key=k.request_key WHERE k.settled_at IS NULL"
)


# Original: use the tagged map (duplicates take the last value) and same-home evidence.
def _settlement(db: sqlite3.Connection, state: State) -> list[str]:
    pending = dict(db.execute(_PENDING))
    return [pending[admission] for admission in terminal(state.home, list(pending))]


# Original: probe without consuming a clock or stamping unresolved admissions.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not constructor_pending(state):
        return False
    try:
        return (sqlitex.has_column(db, "response_keys", "settled_at")
                and sqlitex.table_exists(db, "response_admissions") and bool(_settlement(db, state)))
    except sqlite3.Error:
        return True


# Copied from hermes-agent v0.22.1 gateway/platforms/api_server_response_identity.py:12-15; changes: none.
def _id(key: str) -> str:
    return "resp_" + hashlib.sha256(key.encode()).hexdigest()[:28]


# Copied from hermes-agent v1.0.2 gateway/platforms/api_server_response_store.py:195-199; changes: seams.
def settle(db: sqlite3.Connection, state: State, at: float | None = None) -> None:
    db.executemany(
        "UPDATE response_keys SET settled_at=COALESCE(?, created_at), "
        "response_id=COALESCE(response_id, ?) WHERE request_key=? AND settled_at IS NULL",
        [(at, _id(key), key) for key in _settlement(db, state)],
    )


# Original: preserve the first canonical read within the engine's atomic group.
def run(db: sqlite3.Connection, state: State) -> None:
    if not state.extra.active or state.extra.mode_only:
        return
    try:
        settle(db, state)
    except sqlite3.Error, TypeError, UnicodeError:
        state.stop(ROUTINE, "Response admission settlement failed.")


VARIANTS = (Variant(ROUTINE, "0.22.1", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS", "settle"]
