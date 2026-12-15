import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.responses_open_memory import IDENTITIES, TRIMMED, ResponseOpen, State

# v2026.8.3 gateway/platforms/api_server.py:801-811; v2026.9.7 same path:678-681.
_OLD = (
    """CREATE TABLE IF NOT EXISTS responses (
                response_id TEXT PRIMARY KEY,
                data TEXT NOT NULL,
                accessed_at REAL NOT NULL
            )""",
    """CREATE TABLE IF NOT EXISTS conversations (
                name TEXT PRIMARY KEY,
                response_id TEXT NOT NULL
            )""",
)
_BASE = (
    "CREATE TABLE IF NOT EXISTS responses ("
    "response_id TEXT PRIMARY KEY, data TEXT NOT NULL, accessed_at REAL NOT NULL)",
    "CREATE TABLE IF NOT EXISTS conversations (name TEXT PRIMARY KEY, response_id TEXT NOT NULL)",
)
# v0.22.1 gateway/platforms/api_server_response_store.py:65-77.
_NEW = (
    "CREATE TABLE IF NOT EXISTS response_keys (request_key TEXT PRIMARY KEY, "
    "fingerprint TEXT NOT NULL, created_at INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS response_admissions "
    "(request_key TEXT PRIMARY KEY, admission_id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS response_output_order "
    "(request_key TEXT NOT NULL, item_id TEXT NOT NULL, output_index INTEGER NOT NULL, "
    "PRIMARY KEY(request_key,item_id), UNIQUE(request_key,output_index))",
)
_COLS = ("model_json TEXT", "settled_at REAL", "response_id TEXT")
_INDEXES = (
    "response_keys_settled ON response_keys(settled_at)",
    "response_keys_response ON response_keys(response_id)",
)


# Original: a refused VFS transition is not an unsettled schema in the same open.
def _attempt_wal(state: State) -> bool:
    invocation = state.invocation
    return state.extra.wal and not (isinstance(invocation, ResponseOpen) and invocation.journal_attempted)


# Original: recognize additive work, mode repair, and journal conversion independently.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not state.extra.active:
        return False
    try:
        if state.extra.tighten or (_attempt_wal(state) and sqlitex.journal_mode(db) == "delete"):
            return True
        present = {name.lower() for (name,) in db.execute(
            "SELECT name FROM sqlite_schema WHERE type IN ('table','view')",
        )}
        if not {"responses", "conversations"} <= present:
            return True
        return state.target in IDENTITIES and (
            not {"response_keys", "response_admissions", "response_output_order"} <= present
            or not {c.split()[0] for c in _COLS} <= {k.lower() for k in sqlitex.columns(db, "response_keys")}
            or any(not sqlitex.index_exists(db, i.split()[0]) for i in _INDEXES)
        )
    except sqlite3.Error:
        return True


# Copied from hermes-agent v0.22.1 gateway/platforms/api_server_response_store.py:55-77; changes: era gate.
def run(db: sqlite3.Connection, state: State) -> None:
    if state.extra.unresolved_owner:
        state.stop("response-schema", "The physical owner of response_store.db could not be established.")
    if state.extra.mode_only:
        return
    try:
        if _attempt_wal(state) and sqlitex.journal_mode(db) == "delete":
            if isinstance(state.invocation, ResponseOpen):
                state.invocation.journal_attempted = True
            try:
                db.execute("PRAGMA journal_mode=WAL").fetchone()
            except sqlite3.OperationalError:
                db.execute("PRAGMA journal_mode=DELETE").fetchone()
        for statement in _BASE if state.target in TRIMMED else _OLD:
            db.execute(statement)
        if state.target in IDENTITIES:
            for statement in _NEW:
                db.execute(statement)
            names = {name.lower() for name in sqlitex.columns(db, "response_keys")}
            for column in _COLS:
                if column.split()[0] not in names:
                    sqlitex.add_column_if_missing(db, "response_keys", column)
            for index in _INDEXES:
                db.execute(f"CREATE INDEX IF NOT EXISTS {index}")
    except sqlite3.Error:
        state.stop("response-schema", "The response store schema could not be opened.")
