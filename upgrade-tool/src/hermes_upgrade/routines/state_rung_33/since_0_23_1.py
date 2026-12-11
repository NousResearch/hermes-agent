"""Retag delegated sessions, never compression continuations or already tagged forks."""

from sqlite3 import Connection, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import (
    State,
    version,
)

ROUTINE = "state-rung-33"
SINCE = "0.23.1"


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1083-1092; changes: split probe and write.
WHERE = """ WHERE source='subagent' AND parent_session_id IS NOT NULL
 AND json_valid(COALESCE(model_config,'{}'))
 AND json_extract(CASE WHEN json_valid(model_config) THEN model_config ELSE '{}' END,
                  '$._delegate_from') IS NULL
 AND NOT EXISTS (SELECT 1 FROM sessions p WHERE p.id=sessions.parent_session_id
                 AND p.source='subagent' AND p.end_reason='compression')"""


# Original: read-only eligibility probe for this slot.
def pending(db: Connection, state: State) -> bool:
    return (
        25 <= (version(db) or 0) < 33
        and {"source", "parent_session_id", "model_config", "id", "end_reason"}
        <= sqlitex.columns(db, "sessions").keys()
        and db.execute("SELECT 1 FROM sessions" + WHERE + " LIMIT 1").fetchone() is not None
    )


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:1083-1092; changes: S11 veto for non-object roots.
def run(db: Connection, state: State) -> None:
    with state.suppressed(OperationalError, source="v0.23.1:hermes_state_schema.py:1083-1092"):
        if pending(db, state):
            if db.execute(
                "SELECT 1 FROM sessions"
                + WHERE
                + " AND json_type(COALESCE(model_config,'{}'))!='object' LIMIT 1"
            ).fetchone():
                state.hold("S11", "Non-object delegate model_config left intact; schema 33 withheld.")
            db.execute(
                "UPDATE sessions SET model_config=json_set(COALESCE(model_config,'{}'), "
                "'$._delegate_from', parent_session_id)"
                + WHERE
                + " AND json_type(COALESCE(model_config,'{}'))='object'"
            )
