import sqlite3

from hermes_upgrade import RELEASES
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.discord_open_memory import State

ROUTINE = 'discord-recovery-schema'
# Tagged declarations: plugins/platforms/discord/recovery.py (see binding).
_DDL = (
    """CREATE TABLE IF NOT EXISTS discord_messages (
                message_id TEXT PRIMARY KEY, channel_id TEXT, thread_id TEXT, parent_channel_id TEXT,
                author_id TEXT, created_at TEXT, status TEXT NOT NULL,
                replied INTEGER NOT NULL DEFAULT 0, emoji_ack INTEGER NOT NULL DEFAULT 0,
                outage_response INTEGER NOT NULL DEFAULT 0, response_message_id TEXT,
                attempts INTEGER NOT NULL DEFAULT 0, last_attempt_at TEXT, last_error TEXT,
                updated_at TEXT NOT NULL
            )""",
    """CREATE TABLE IF NOT EXISTS discord_recovery_scans (
                scan_id TEXT PRIMARY KEY, started_at TEXT NOT NULL, completed_at TEXT, status TEXT NOT NULL,
                channels TEXT NOT NULL, window_seconds REAL NOT NULL, limit_count INTEGER NOT NULL,
                scanned INTEGER NOT NULL DEFAULT 0, missed INTEGER NOT NULL DEFAULT 0,
                dispatched INTEGER NOT NULL DEFAULT 0, error TEXT
            )""",
    """CREATE TABLE IF NOT EXISTS discord_recovery_cursors (
                channel_id TEXT PRIMARY KEY, last_message_id TEXT NOT NULL, updated_at TEXT NOT NULL
            )""",
)
_TABLES = ('discord_messages', 'discord_recovery_scans', 'discord_recovery_cursors')
_EARLY = RELEASES[:RELEASES.index('0.21.1')]
# v2026.8.13:plugins/platforms/discord/recovery.py:59-99.
_EARLY_DDL = (
    """CREATE TABLE IF NOT EXISTS discord_messages (
                message_id TEXT PRIMARY KEY,
                channel_id TEXT,
                thread_id TEXT,
                parent_channel_id TEXT,
                author_id TEXT,
                created_at TEXT,
                status TEXT NOT NULL,
                replied INTEGER NOT NULL DEFAULT 0,
                emoji_ack INTEGER NOT NULL DEFAULT 0,
                outage_response INTEGER NOT NULL DEFAULT 0,
                response_message_id TEXT,
                attempts INTEGER NOT NULL DEFAULT 0,
                last_attempt_at TEXT,
                last_error TEXT,
                updated_at TEXT NOT NULL
            )""",
    """CREATE TABLE IF NOT EXISTS discord_recovery_scans (
                scan_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                completed_at TEXT,
                status TEXT NOT NULL,
                channels TEXT NOT NULL,
                window_seconds REAL NOT NULL,
                limit_count INTEGER NOT NULL,
                scanned INTEGER NOT NULL DEFAULT 0,
                missed INTEGER NOT NULL DEFAULT 0,
                dispatched INTEGER NOT NULL DEFAULT 0,
                error TEXT
            )""",
    """CREATE TABLE IF NOT EXISTS discord_recovery_cursors (
                channel_id TEXT PRIMARY KEY,
                last_message_id TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )""",
)


# Original: the declarations never delete or rewrite application rows.
def pending(db: sqlite3.Connection, state: State) -> bool:
    if not state.extra.active:
        return False
    try:
        present = {row[0].lower() for row in db.execute(
            "SELECT name FROM sqlite_schema WHERE type IN ('table','view')",
        )}
        return bool(set(_TABLES) - present)
    except sqlite3.Error:
        return True


# Original: reproduce the tagged declared opener, without applying live application writes.
def run(db: sqlite3.Connection, state: State) -> None:
    ddl = _EARLY_DDL if state.target in _EARLY else _DDL
    for statement, name in zip(ddl, _TABLES, strict=True):
        try:
            db.execute(statement)
        except sqlite3.Error:
            state.stop(ROUTINE, f"gateway/discord_message_recovery.db: could not declare {name}.")


VARIANTS = (Variant(ROUTINE, '0.20.0', pending, run=run),)
__all__ = ["ROUTINE", "VARIANTS"]
