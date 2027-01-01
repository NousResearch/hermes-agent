"""Operator-requested system prompt refresh epochs, kept in state_meta."""


from __future__ import annotations
from typing import Optional
from persistence.conversation.sessions import END_REASON_COMPRESSION, PromptRefreshSummary
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite.conversation._store.compression import _chain_sql_reader
from persistence.sqlite.conversation._store.sql_common import _PUBLISHED_CONTINUATION_SQL


PROFILE_KEY = "prompt_refresh.epoch"


SESSION_KEY_PREFIX = "prompt_refresh.epoch:"


def request_prompt_refresh(holder: StoreHolder, session_id: Optional[str] = None) -> int:
    """Record a refresh request for every session (or just ``session_id``); returns the epoch."""
    key = PROFILE_KEY if session_id is None else SESSION_KEY_PREFIX + session_id

    def _do(conn) -> int:
        row = conn.execute(
            "SELECT MAX(CAST(value AS INTEGER)) FROM state_meta WHERE key = ? OR substr(key, 1, ?) = ?",
            (PROFILE_KEY, len(SESSION_KEY_PREFIX), SESSION_KEY_PREFIX),
        ).fetchone()
        epoch = int(row[0] or 0) + 1
        conn.execute(
            "INSERT INTO state_meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, str(epoch)),
        )
        return epoch

    return holder._execute_write(_do)


def prompt_refresh_epoch(holder: StoreHolder, session_id: str) -> int:
    """The newest refresh epoch that applies to ``session_id`` (0 = never requested)."""
    row = holder._read_one(
        "SELECT MAX(CAST(value AS INTEGER)) FROM state_meta WHERE key IN (?, ?)",
        (PROFILE_KEY, SESSION_KEY_PREFIX + session_id),
    )
    return int(row[0] or 0) if row else 0


def prompt_refresh_summary(holder: StoreHolder) -> PromptRefreshSummary:
    # Read the profile request, targeted overrides and saved stamps in one snapshot.
    stamp = _sql_json_extract("s.model_config", "$.prompt_refresh_epoch")
    # As in orphan recovery, inherited delegate markers are handoffs, not new workers.
    continuation = _PUBLISHED_CONTINUATION_SQL.replace("parent.id = ?", "parent.id = s.id")
    sql = f"""
        WITH profile AS (
            SELECT COALESCE(MAX(CAST(value AS INTEGER)), 0) AS epoch FROM state_meta WHERE key = ?
        ), prompts AS (
            SELECT MAX(profile.epoch, COALESCE(CAST(target.value AS INTEGER), 0)) AS requested,
                   {stamp} AS stamp, s.ended_at
            FROM sessions AS s CROSS JOIN profile
            LEFT JOIN state_meta AS target ON target.key = ? || s.id
            LEFT JOIN system_prompts AS sp ON sp.hash = s.system_prompt_hash
            WHERE COALESCE(sp.prompt, s.system_prompt, '') <> ''
              AND (s.end_reason IS NOT ? OR NOT EXISTS ({continuation}))
        ), classified AS (
            SELECT CASE
                WHEN requested = 0 THEN 'not_requested'
                WHEN typeof(stamp) = 'integer' AND stamp >= requested THEN 'applied'
                WHEN ended_at IS NULL THEN 'pending_open'
                ELSE 'pending_ended'
            END AS status
            FROM prompts
        )
        SELECT (SELECT epoch FROM profile),
               COUNT(*) FILTER (WHERE status = 'not_requested'),
               COUNT(*) FILTER (WHERE status = 'pending_open'),
               COUNT(*) FILTER (WHERE status = 'pending_ended'),
               COUNT(*) FILTER (WHERE status = 'applied')
        FROM classified
        """
    # An interrupted compression with no continuation still resumes on the parent.
    read = _chain_sql_reader(sql, holder._read_one)
    row = read((PROFILE_KEY, SESSION_KEY_PREFIX, END_REASON_COMPRESSION))
    assert row is not None  # COUNT without GROUP BY returns one row even for an empty profile.
    return PromptRefreshSummary(*row)


def count_sessions_with_stored_prompt(holder: StoreHolder) -> int:
    """Sessions whose next turn would replay a stored prompt (the ones a refresh rebuilds)."""
    row = holder._read_one(
        "SELECT COUNT(*) FROM sessions WHERE system_prompt_hash IS NOT NULL OR system_prompt IS NOT NULL"
    )
    return int(row[0]) if row else 0
