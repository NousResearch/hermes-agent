"""Retag delegates with the stamp-capable lock boundary."""

from sqlite3 import Connection

from hermes_upgrade.passes.state_open_memory import State, ladder_version
from hermes_upgrade.routines.state_ladder import best_effort, damaged

from .since_0_23_1 import WHERE, pending

__all__ = ("pending", "run")


# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1260-1277; changes: staged S11 guard.
def run(db: Connection, state: State) -> None:
    if 25 <= ladder_version(db, state) < 33:
        damaged(
            db,
            state,
            "source='subagent' AND parent_session_id IS NOT NULL AND NOT EXISTS "
            "(SELECT 1 FROM sessions p WHERE p.id=sessions.parent_session_id "
            "AND p.source='subagent' AND p.end_reason='compression')",
        )
        best_effort(
            db,
            state,
            "UPDATE sessions SET model_config=json_set(COALESCE(model_config,'{}'), "
            "'$._delegate_from', parent_session_id)"
            + WHERE
            + " AND json_type(CASE WHEN json_valid(COALESCE(model_config,'{}')) "
            "THEN COALESCE(model_config,'{}') END)='object'",
            source="v0.23.6:persistence/sqlite/_schema.py:1268-1277",
        )
