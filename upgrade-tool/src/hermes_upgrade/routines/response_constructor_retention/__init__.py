import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.responses_open_memory import ResponseOpen, State, constructor_pending
from hermes_upgrade.routines.response_admission_settlement import settle

ROUTINE = "response-constructor-retention"
# Both stock callers omit the bounds: v0.22.1 api_server.py:1148,1788;
# v0.23.3:1099,1703; v1.0.2:1081,1682. Defaults in api_server_response_store.py.
_BODY_BOUND = 100
_IDENTITY_BOUND = 10 * _BODY_BOUND


# Original: the preceding slots admit work if settlement can put a store over bound.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not constructor_pending(state):
        return False
    try:
        return ((sqlitex.table_exists(db, "responses") and db.execute(
            "SELECT 1 FROM responses LIMIT 1 OFFSET ?", (_BODY_BOUND,),
        ).fetchone() is not None) or (sqlitex.has_column(db, "response_keys", "settled_at") and db.execute(
            "SELECT 1 FROM response_keys WHERE settled_at IS NOT NULL LIMIT 1 OFFSET ?", (_IDENTITY_BOUND,),
        ).fetchone() is not None))
    except sqlite3.Error:
        return True


# Copied from hermes-agent v0.22.1 gateway/platforms/api_server_response_store.py:193-205; changes: split.
def _prune_bodies(db: sqlite3.Connection) -> None:
    count = db.execute("SELECT COUNT(*) FROM responses").fetchone()[0]
    if count > _BODY_BOUND:
        ids = [row[0] for row in db.execute(
            "SELECT response_id FROM responses ORDER BY accessed_at ASC LIMIT ?", (count - _BODY_BOUND,),
        )]
        if ids:
            marks = ",".join("?" for _ in ids)
            for table in ("conversations", "responses"):
                db.execute(f"DELETE FROM {table} WHERE response_id IN ({marks})", ids)


# Copied from hermes-agent v0.22.1 gateway/platforms/api_server_response_store.py:182-211; changes: inlined.
def _prune_identities(db: sqlite3.Connection) -> None:
    excess = db.execute(
        "SELECT COUNT(*) FROM response_keys WHERE settled_at IS NOT NULL",
    ).fetchone()[0] - _IDENTITY_BOUND
    if excess > 0:
        keys = ("SELECT request_key FROM response_keys WHERE settled_at IS NOT NULL "
                "AND 1 ORDER BY settled_at, rowid LIMIT ?")
        for table, column in (
            ("response_output_order", "request_key"), ("response_admissions", "request_key"),
            ("responses", "response_id"), ("response_keys", "request_key"),
        ):
            db.execute(f"DELETE FROM {table} WHERE {column} IN ({keys})", (excess,))
        for table in ("response_output_order", "response_admissions"):
            db.execute(f"DELETE FROM {table} WHERE request_key NOT IN "
                       "(SELECT request_key FROM response_keys)")


# Copied from hermes-agent v0.22.1 gateway/platforms/api_server_response_store.py:193-212; changes: seams.
def run(db: sqlite3.Connection, state: State) -> None:
    if not state.extra.active or state.extra.mode_only:
        return
    try:
        _prune_bodies(db)
    except sqlite3.Error:
        state.stop(ROUTINE, f"{state.key}: could not evict response bodies.")
    settle(db, state, state.machine.now().timestamp())
    try:
        _prune_identities(db)
    except sqlite3.Error:
        state.stop(ROUTINE, f"{state.key}: could not evict settled identities.")
    if isinstance(state.invocation, ResponseOpen):
        state.invocation.constructor_ran = True


VARIANTS = (Variant(ROUTINE, "0.22.1", pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
