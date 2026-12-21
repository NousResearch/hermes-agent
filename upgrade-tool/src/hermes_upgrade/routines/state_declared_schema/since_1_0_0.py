"""The v35 schema adds project and local-receipt lookup indexes."""

from functools import partial
from sqlite3 import Connection, Error

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.state_open_memory import State

from . import since_0_23_1
from . import since_0_23_6 as previous

# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema_ddl.py:163-175,514-549; changes: inline SQL.
VALUE_INDEXES = """
CREATE INDEX IF NOT EXISTS idx_state_meta_local_lineage ON state_meta((CASE WHEN key GLOB
'gateway.local_policy.v1:*' AND json_valid(value) THEN json_array_length(value, '$.lineage') END));
CREATE INDEX IF NOT EXISTS idx_state_meta_local_policy_target
    ON state_meta(key, (CASE WHEN json_valid(value) THEN json_extract(value, '$.entry.session_id') END))
    WHERE key GLOB 'gateway.local_policy.v1:*';
CREATE INDEX IF NOT EXISTS idx_state_meta_local_target ON state_meta (
    CAST(CASE WHEN json_valid(value) THEN json_extract(value, '$.entry.session_id') END AS TEXT)
) WHERE key GLOB 'gateway.local_policy.v1:*';
""".replace("key GLOB\n", "key GLOB ")

# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema_ddl.py:727-729; changes: none.
PROJECT_INDEX = """
CREATE INDEX IF NOT EXISTS idx_sessions_project_id
    ON sessions(project_id)
    WHERE project_id IS NOT NULL;
"""

# Copied from hermes-agent v1.0.0 persistence/housekeeping/maintenance.py:85-89; changes: extend fields.
TRIGGERS = previous.TRIGGERS.replace(
    "last_read_at, handoff_state ON",
    "last_read_at, handoff_state, project_id ON",
).replace(
    "old.handoff_state IS NOT new.handoff_state",
    "old.handoff_state IS NOT new.handoff_state\n  OR old.project_id IS NOT new.project_id",
)


# Original: immutable probe for the target declaration, including its changed trigger.
def pending(db: Connection, state: State, *, schema_sql: str) -> bool:
    if since_0_23_1.pending(db, state, schema_sql=schema_sql):
        return True
    live = {name for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    names = {
        "idx_sessions_project_id",
        "idx_state_meta_local_lineage",
        "idx_state_meta_local_policy_target",
        "idx_state_meta_local_target",
        "idx_sessions_model_config_key_live",
    }
    if not names <= live:
        return True
    triggers = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    return any(triggers.get(sql.split(None, 3)[2]) != sql for sql in _projection_triggers())


# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema.py:370-386; changes: read-only desired SQL.
def _projection_triggers() -> tuple[str, ...]:
    return tuple(
        sql.replace("IF NOT EXISTS ", "", 1).rstrip(";")
        for sql in sqlitex.statements(TRIGGERS) if sql.startswith("CREATE TRIGGER IF NOT EXISTS ")
    )


# Value index definitions: v1.0.0:persistence/sqlite/_schema_ddl.py:517-549.
# Copied from hermes-agent v1.0.0 persistence/sqlite/_schema.py:1105-1123; changes: staged stop.
def deferred(db: Connection, state: State) -> None:
    for statement in VALUE_INDEXES.strip().split(";\n"):
        try:
            db.execute(statement.removesuffix(";") + "\n")
        except Error:
            state.stop("Q01", "State metadata index creation failed; open stopped.")
    since_0_23_1.run_deferred(db, state)
    try:
        since_0_23_1._deferred(db, PROJECT_INDEX + previous.INBOX + TRIGGERS)
    except Error:
        state.stop("Q01", "Deferred schema statement failed; schema open stopped.")


# Original: bind the same tagged base recipe even when called outside the pass.
def variant(schema_sql: str) -> Variant:
    return Variant(
        since_0_23_1.ROUTINE,
        "1.0.0",
        partial(pending, schema_sql=schema_sql),
        phases={
            "base": partial(since_0_23_1.run_base, schema_sql=schema_sql),
            "columns": partial(since_0_23_1.run_columns, schema_sql=schema_sql),
            "deferred": deferred,
        },
    )
