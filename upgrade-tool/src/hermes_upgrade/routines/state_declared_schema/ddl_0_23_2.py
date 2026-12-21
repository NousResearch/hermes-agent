"""The two declaration changes in 0.23.2, at their original positions."""

from .ddl import SCHEMA_SQL as PREVIOUS

# Copied from hermes-agent v0.23.2 hermes_state_common.py:534-534; changes: splice the changed declaration.
CLOCK = "    prompt_cache_clock TEXT,\n"

# Copied from hermes-agent v0.23.2 hermes_state_common.py:758-772; changes: splice the added unit.
RESUMABLE = (
    "-- Durable subagent records (tools/delegate_tool_resumable.py): "
    "what delegate_task(action='continue') rebuilds a\n"
    """-- child from after a restart or crash, and the worktree pin the startup sweep honours (``pinned``).
CREATE TABLE IF NOT EXISTS resumable_subagents (
    subagent_id TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    stop_cause TEXT,
    owner_pid INTEGER,
    owner_started_at INTEGER,
    record_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL
);

"""
)

# Copied from hermes-agent v0.23.2 hermes_state_common.py:773-773; changes: name splice point.
FIRST_INDEX = "CREATE INDEX IF NOT EXISTS idx_sessions_source "

SCHEMA_SQL = PREVIOUS.replace(
    "    transcript_revision INTEGER NOT NULL DEFAULT 0,\n",
    "    transcript_revision INTEGER NOT NULL DEFAULT 0,\n" + CLOCK,
    1,
).replace(FIRST_INDEX, RESUMABLE + FIRST_INDEX, 1)
