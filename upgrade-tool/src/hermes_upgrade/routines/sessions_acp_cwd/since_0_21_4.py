"""ACP's one SQL promotion; no use of the current cwd, path resolver, or live client."""

import sqlite3

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.acp_cwd_memory import State

ROUTINE = "sessions-acp-cwd"
SINCE = "0.21.4"

# Copied from hermes-agent v2026.9.21 hermes_state_sessions.py:845-853; changes: factor WHERE for probe.
# Identical SQL after the holder move: v0.23.3 persistence/sqlite/conversation/_store/sessions.py:867-875.
_WHERE = """source = 'acp'
                  AND COALESCE(cwd, '') = ''
                  AND json_valid(model_config)
                  AND COALESCE(json_extract(model_config, '$.cwd'), '') != ''"""


# Original: read-only test of the tagged WHERE on the post-state-open schema.
def pending(db: sqlite3.Connection, state: State) -> bool:
    return {"source", "cwd", "model_config"} <= sqlitex.columns(db, "sessions").keys() and (
        db.execute(f"SELECT 1 FROM sessions WHERE {_WHERE} LIMIT 1").fetchone() is not None
    )


# The caller's catch is v2026.9.21 acp_adapter/session.py:302-311 (no logging, no process-local flag).
# Copied from hermes-agent v2026.9.21 hermes_state_sessions.py:845-853; changes: savepoint, no rowcount.
def run(db: sqlite3.Connection, state: State) -> None:
    if pending(db, state):
        with (
            state.suppressed(sqlite3.Error, source="v2026.9.21:acp_adapter/session.py:306-311"),
            sqlitex.savepoint(db),
        ):
            db.execute(f"UPDATE sessions SET cwd = json_extract(model_config, '$.cwd') WHERE {_WHERE}")
