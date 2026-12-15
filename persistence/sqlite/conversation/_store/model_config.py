"""Conversation model-config values at the compression tip."""


from __future__ import annotations
import json
from typing import Any, Callable, Optional
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite.conversation._store.compression import _compression_tip_on


def update_conversation_model_config_value(db, session_id: str, key: str,
                                           update: Callable[[Any], Any]) -> Optional[str]:
    """Read a conversation-wide ``key`` at *session_id*'s compression tip and write ``update(value)``
    back, in one write transaction: a concurrent writer of the key cannot be overwritten with a stale
    copy, and a rotation cannot publish between finding the tip and writing it (the child would keep
    the old copy). ``update`` may run more than once (lock retry) and must be pure; returning None
    removes the key. Returns the id written, None when the row does not exist."""
    from persistence.sqlite.conversation._store.sessions import _parse_model_config

    def _do(conn) -> Optional[str]:
        tip = _compression_tip_on(db, conn, session_id)
        row = conn.execute("SELECT model_config FROM sessions WHERE id = ?", (tip,)).fetchone()
        if row is None:
            return None
        config = _parse_model_config(row[0])
        if (value := update(config.get(key))) is None:
            config.pop(key, None)
        else:
            config[key] = value
        conn.execute("UPDATE sessions SET model_config = ? WHERE id = ?", (json.dumps(config), tip))
        return tip
    return db._execute_write(_do)


def session_ids_with_model_config_key(db, key: str) -> list[str]:
    """Ids of the sessions whose model_config carries ``key``, newest first."""
    with db._read_ctx() as conn:
        rows = conn.execute(
            f"SELECT id FROM sessions WHERE {_sql_json_extract('model_config', '$.' + key)} IS NOT NULL "
            "ORDER BY started_at DESC").fetchall()
    return [row["id"] for row in rows]


def recent_model_config_key_rows(db, key: str, limit: int, order_field: str) -> list[dict[str, Any]]:
    """The newest *limit* LIVE sessions whose model_config carries ``key``, with what a marker-backed
    listing reads of each (start, end, activity, read watermark, archived, model_config, order_at).

    "Live" excludes a compressed root: its continuation child holds the conversation and the rotation
    copies the key forward, so the root would otherwise be listed as a second, stale copy of the same
    item. The partial index ``idx_sessions_model_config_key_live`` makes this a walk over the keyed
    rows only, and the row fields make it the listing's ONE read (no per-row follow-ups). Newest is
    the keyed object's own *order_field* (``started_at`` when it has none), ties by id descending, so
    a cursor over the result is total.
    """
    from persistence.sqlite.conversation._store.sessions import _parse_model_config
    from persistence.sqlite.conversation._store.sql_common import _sql_session_last_active
    if limit <= 0:
        return []
    order_at = f"COALESCE({_sql_json_extract('model_config', f'$.{key}.{order_field}')}, started_at, 0)"
    with db._read_ctx() as conn:
        rows = conn.execute(
            f"SELECT id, started_at, ended_at, last_read_at, archived, model_config, "
            f"{_sql_session_last_active('sessions')} AS last_active, {order_at} AS order_at FROM sessions "
            f"WHERE {_sql_json_extract('model_config', '$.' + key)} IS NOT NULL "
            "AND COALESCE(end_reason, '') != 'compression' "
            "ORDER BY order_at DESC, id DESC LIMIT ?", (int(limit),)).fetchall()
    return [{'session_id': row['id'], 'started_at': float(row['started_at'] or 0),
             'order_at': float(row['order_at'] or 0),
             'ended_at': row['ended_at'], 'last_read_at': row['last_read_at'],
             'last_active': float(row['last_active'] or row['started_at'] or 0),
             'archived': bool(row['archived']), 'model_config': _parse_model_config(row['model_config'])}
            for row in rows]
