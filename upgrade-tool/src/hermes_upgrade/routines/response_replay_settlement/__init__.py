import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.responses_open_memory import State, constructor_pending

ROUTINE = "response-replay-settlement"
_RECORD = "json_extract(CASE WHEN json_valid(data) THEN data END, '$.response"
_MATCH = (
    "settled_at IS NULL AND EXISTS (SELECT 1 FROM responses WHERE responses.response_id=request_key "
    f"AND {_RECORD}') IS NOT NULL)"
)


# Original: the release probes matching replay bodies without creating synthetic keys.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not constructor_pending(state):
        return False
    if not sqlitex.has_column(db, "response_keys", "settled_at") or not sqlitex.table_exists(db, "responses"):
        return False
    try:
        return db.execute(f"SELECT 1 FROM response_keys WHERE {_MATCH} LIMIT 1").fetchone() is not None
    except sqlite3.Error:
        return True


# Copied from hermes-agent v1.0.2 gateway/platforms/api_server_response_store.py:157-163; changes: clock seam.
def run(db: sqlite3.Connection, state: State) -> None:
    if not state.extra.active or state.extra.mode_only:
        return
    try:
        db.execute(
            f"UPDATE response_keys SET settled_at=?, response_id=(SELECT {_RECORD}.id') FROM responses "
            f"WHERE responses.response_id=request_key) WHERE {_MATCH}",
            (state.machine.now().timestamp(),),
        )
    except sqlite3.Error:
        state.stop(ROUTINE, "The response replay identities could not be settled.")


VARIANTS = (Variant(ROUTINE, "0.22.1", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
