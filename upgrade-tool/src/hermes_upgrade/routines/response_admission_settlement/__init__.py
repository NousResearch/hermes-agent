import hashlib
import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.responses_open_memory import (
    InvalidResponseIdentity,
    State,
    constructor_pending,
    terminal,
)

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
        return ("settled_at" in {name.lower() for name in sqlitex.columns(db, "response_keys")}
                and {"request_key", "admission_id"} <= {
                    name.lower() for name in sqlitex.columns(db, "response_admissions")
                } and bool(_settlement(db, state)))
    except (sqlite3.Error, InvalidResponseIdentity):
        return True


# Copied from hermes-agent v0.22.1 gateway/platforms/api_server_response_identity.py:12-15; changes: error.
def _id(key: str) -> str:
    try:
        raw = key.encode()
    except (AttributeError, UnicodeEncodeError) as exc:
        raise InvalidResponseIdentity from exc
    return "resp_" + hashlib.sha256(raw).hexdigest()[:28]


# Copied from hermes-agent v1.0.2 gateway/platforms/api_server_response_store.py:195-199; changes: seams.
def settle(db: sqlite3.Connection, state: State, at: float | None = None) -> None:
    try:
        keys = _settlement(db, state)
    except (sqlite3.Error, InvalidResponseIdentity):
        state.stop(ROUTINE, f"{state.key}: could not read canonical admission identities.")
    try:
        values = [(at, _id(key), key) for key in keys]
    except InvalidResponseIdentity:
        state.stop(ROUTINE, f"{state.key}: could not encode a request identity.")
    try:
        db.executemany(
            "UPDATE response_keys SET settled_at=COALESCE(?, created_at), "
            "response_id=COALESCE(response_id, ?) WHERE request_key=? AND settled_at IS NULL",
            values,
        )
    except sqlite3.Error:
        state.stop(ROUTINE, f"{state.key}: could not write canonical admission identities.")


# Original: preserve the first canonical read within the engine's atomic group.
def run(db: sqlite3.Connection, state: State) -> None:
    if not state.extra.active or state.extra.mode_only:
        return
    settle(db, state)


VARIANTS = (Variant(ROUTINE, "0.22.1", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS", "settle"]
