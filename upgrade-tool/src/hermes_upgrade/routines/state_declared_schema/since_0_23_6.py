"""Additional deferred state declarations introduced in 0.23.6."""

from functools import partial
from sqlite3 import Connection, Error
from string import Template

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.state_open_memory import State

from . import since_0_23_1 as previous

# Copied from hermes-agent v0.23.6 persistence/housekeeping/maintenance.py:85-89; changes: fold list.
FIELDS = (
    "id",
    "source",
    "session_key",
    "display_name",
    "model",
    "parent_session_id",
    "started_at",
    "ended_at",
    "end_reason",
    "message_count",
    "tool_call_count",
    "cwd",
    "git_branch",
    "git_repo_root",
    "title",
    "title_source",
    "profile_name",
    "archived",
    "pinned",
    "hidden",
    "last_read_at",
    "handoff_state",
)

# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema_ddl.py:649-652; changes: split long literal.
INBOX = (
    "CREATE INDEX IF NOT EXISTS idx_sessions_model_config_key_live\n"
    "    ON sessions(started_at DESC)\n"
    "    WHERE json_extract((CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END), "
    "'$.cron_inbox') IS NOT NULL\n"
    "      AND COALESCE(end_reason, '') != 'compression';\n"
)

# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema_ddl.py:466-493; changes: fold constant bump.
BUMP = (
    "    INSERT INTO state_meta(key, value) VALUES ('sessions_list_revision', 1)\n"
    "    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1;\n"
)
CHANGES = "\n  OR ".join(f"old.{field} IS NOT new.{field}" for field in FIELDS)
# A single template distinguishes the trigger BEGIN from top-level transaction SQL.
TRIGGER_BODY = Template("WHEN $changes\nBEGIN\n${bump}END;\n").substitute(changes=CHANGES, bump=BUMP)
TRIGGERS = (
    "\n".join(
        f"DROP TRIGGER IF EXISTS sessions_list_revision_{event};\n"
        f"CREATE TRIGGER IF NOT EXISTS sessions_list_revision_{event}\n"
        f"AFTER {event.upper()} ON sessions\nBEGIN\n{BUMP}END;"
        for event in ("insert", "delete")
    )
    + f"""
DROP TRIGGER IF EXISTS sessions_list_revision_update;
CREATE TRIGGER IF NOT EXISTS sessions_list_revision_update
AFTER UPDATE OF {", ".join(FIELDS)} ON sessions
{TRIGGER_BODY}"""
)


# Original: immutable probe for deferred objects, plus unchanged declaration checks.
def pending(db: Connection, state: State) -> bool:
    if previous.pending(db, state):
        return True
    live = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type IN ('trigger','index')"))
    for stmt in sqlitex.statements(INBOX + TRIGGERS):
        if stmt.startswith("CREATE TRIGGER IF NOT EXISTS "):
            desired = stmt.replace("IF NOT EXISTS ", "", 1).rstrip(";")
            if live.get(desired.split()[2]) != desired:
                return True
    return "idx_sessions_model_config_key_live" not in live


# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1110-1119; changes: staged error boundary.
def deferred(db: Connection, state: State) -> None:
    previous.run_deferred(db, state)
    try:
        previous._deferred(db, INBOX + TRIGGERS)
    except Error:
        state.stop("Q01", "Deferred schema statement failed; schema open stopped.")


# Original: compose common base and column phases with this release's deferred declarations.
def variant(stamp: str) -> Variant:
    return Variant(
        previous.ROUTINE,
        stamp,
        partial(pending),
        phases={
            "base": previous.run_base,
            "columns": previous.run_columns,
            "deferred": deferred,
        },
    )
