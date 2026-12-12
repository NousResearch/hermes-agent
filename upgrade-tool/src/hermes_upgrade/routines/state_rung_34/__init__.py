"""Adopt markerless worker handoffs without traversing true compression edges."""

from sqlite3 import Connection

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Deviation, Variant
from hermes_upgrade.passes.state_open_memory import State, ladder_version
from hermes_upgrade.routines.fts_reconcile_search_schema.ddl import marker
from hermes_upgrade.routines.state_ladder import best_effort, damaged

# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema_ddl.py:34-42; changes: reuse guarded JSON.
CONTINUATION = (
    " AND ".join(
        f"COALESCE({marker('c.model_config', key)}, '') != sessions.id"
        for key in ("_branched_from", "_delegate_from", "_reset_from")
    )
    + " AND COALESCE(c.source, '') != 'tool'"
)

# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1292-1303; changes: split structural guard.
EDGE = (
    "handoff_state IN ('pending','running','completed','failed') AND created_source='subagent' "
    "AND NOT (COALESCE(end_reason,'')='compression' AND EXISTS (SELECT 1 FROM sessions c "
    f"WHERE c.parent_session_id=sessions.id AND {CONTINUATION}))"
)
UNSET = (
    f"COALESCE({marker('model_config', '_delegate_from')}, '')='' "
    f"AND {marker('model_config', '_chat_adopted')} IS NULL"
)
REQUIRED = {
    "id",
    "source",
    "created_source",
    "handoff_state",
    "model_config",
    "end_reason",
    "parent_session_id",
}
OBJECT = "json_type(CASE WHEN json_valid(COALESCE(model_config,'{}')) THEN COALESCE(model_config,'{}') END)"


# Original: immutable probe before declaration reconciliation.
def pending(db: Connection, state: State) -> bool:
    return (
        25 <= ladder_version(db, state) < 34
        and sqlitex.columns(db, "sessions").keys() >= REQUIRED
        and db.execute(f"SELECT 1 FROM sessions WHERE {EDGE} AND {UNSET} LIMIT 1").fetchone() is not None
    )


# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1278-1303; changes: S11 damage guard.
def run(db: Connection, state: State) -> None:
    if not 25 <= ladder_version(db, state) < 34:
        return
    damaged(db, state, f"({EDGE}) AND ({UNSET})")
    best_effort(
        db,
        state,
        "UPDATE sessions SET model_config=json_set(COALESCE(model_config,'{}'), "
        f"'$._chat_adopted',json('true')) WHERE {EDGE} AND {UNSET} AND {OBJECT}='object'",
        source="v0.23.6:persistence/sqlite/_schema.py:1292-1303",
    )


VARIANTS = (
    Variant(
        "state-rung-34",
        "0.23.6",
        pending,
        run=run,
        deviations=(
            Deviation(
                "S11",
                "Retain eligible malformed or non-object configuration and withhold the stamp",
                "Publishing would make the unresolved adoption unreachable",
                "state-schema.md S11",
            ),
        ),
    ),
)
