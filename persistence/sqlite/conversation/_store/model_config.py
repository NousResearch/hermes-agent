"""Conversation model-config values at the compression tip."""


from __future__ import annotations
import json
import time
from typing import Any, Callable, Optional
from persistence.conversation.sessions import READ_STATE_KEY, READ_STATE_MARKER, ReadWrite
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite.conversation._store.compression import _compression_tip_on
from persistence.sqlite.conversation._store.sql_common import _in_one_read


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


def write_read_state(db, session_id: str, read: bool, expected_revision: Optional[int] = None):
    """``SessionStore.write_read`` in one write transaction: the revision compare, the lineage's
    ``last_read_at`` watermark and the marked tip's revision bump commit together or not at all, so no
    other writer (a second process included) can land between the compare and the write."""
    return db._execute_write(lambda conn: write_read_state_in_transaction(db, conn, session_id, read, expected_revision))


def write_read_state_in_transaction(db, conn, session_id: str, read: bool, expected_revision: Optional[int] = None):
    """The read-state write inside the caller's transaction (the sidebar's ``session.mutate`` runs it in
    its receipted write). Returns ``(ReadWrite, affected ids)``, or None when the row does not exist."""
    from persistence.sqlite.conversation._store.sessions import _parse_model_config, _set_lineage_column_in_transaction
    tip = _compression_tip_on(db, conn, session_id)
    row = conn.execute("SELECT model_config FROM sessions WHERE id = ?", (tip,)).fetchone()
    if row is None:
        return None
    config = _parse_model_config(row[0])
    state = config.get(READ_STATE_KEY)
    current = int(state.get("revision") or 0) if isinstance(state, dict) else 0
    if expected_revision is not None and expected_revision != current:
        return ReadWrite(applied=False, revision=current), []
    now = time.time()
    affected = _set_lineage_column_in_transaction(db, conn, "last_read_at", session_id, now if read else 0.0)
    if not isinstance(config.get(READ_STATE_MARKER), dict):
        return ReadWrite(applied=True, revision=current), affected
    config[READ_STATE_KEY] = {"revision": current + 1, "at": now}
    conn.execute("UPDATE sessions SET model_config = ? WHERE id = ?", (json.dumps(config), tip))
    return ReadWrite(applied=True, revision=current + 1), affected


def session_ids_with_model_config_key(db, key: str) -> list[str]:
    """Ids of the sessions whose model_config carries ``key``, newest first."""
    with db._read_ctx() as conn:
        rows = conn.execute(
            f"SELECT id FROM sessions WHERE {_sql_json_extract('model_config', '$.' + key)} IS NOT NULL "
            "ORDER BY started_at DESC").fetchall()
    return [row["id"] for row in rows]


def marker_order_sql(marker: str, order_field: str) -> str:
    """The listing order of a marked row; ``idx_sessions_inbox_delivery`` indexes exactly this expression
    (for the Inbox marker), so it must stay the same expression for SQLite to walk that index."""
    return f"COALESCE({_sql_json_extract('model_config', f'$.{marker}.{order_field}')}, started_at, 0)"


def _marker_state_sql(query) -> dict[str, str]:
    """Each derived column of a marked row, as SQL over ``sessions`` (the one definition of the state)."""
    from persistence.sqlite.conversation._store.sql_common import _sql_session_last_active
    continued = f"COALESCE({_sql_json_extract('model_config', '$.' + query.continued_key)}, 0) != 0"
    reviewed = f"COALESCE({_sql_json_extract('model_config', f'$.{query.review_key}.reviewed')}, 0) != 0"
    last_active = f"COALESCE({_sql_session_last_active('sessions')}, started_at, 0)"
    running = f"(ended_at IS NULL AND NOT ({continued}))"
    return {
        # A continued result is the user's chat: its own turns never re-badge it, only a 0 watermark.
        "unread": f"(CASE WHEN {continued} THEN COALESCE(last_read_at = 0, 0) "
                  f"ELSE COALESCE(last_read_at IS NOT NULL AND {last_active} > last_read_at, 0) END)",
        "running": running,
        "needs_review": f"(NOT {running} AND NOT ({reviewed}))",
    }


def _marker_live_sql(query) -> str:
    safe = "(CASE WHEN json_valid(model_config) THEN model_config ELSE json_object() END)"
    return (f"{_sql_json_extract('model_config', '$.' + query.marker)} IS NOT NULL "
            "AND COALESCE(end_reason, '') != 'compression' "
            f"AND json_type({safe}, '$.{query.marker}') = 'object'")


def marker_page_sql(query) -> tuple[str, tuple[Any, ...]]:
    """The page statement of a ``MarkerListingQuery`` and its parameters: a walk of
    ``idx_sessions_inbox_delivery`` from the cursor, filtered on the way, stopping at ``LIMIT``."""
    state = _marker_state_sql(query)
    order_at = marker_order_sql(query.marker, query.order_field)
    where, params = [_marker_live_sql(query)], []
    if query.before is not None:
        where.append(f"({order_at}, id) < (?, ?)")
        params += [float(query.before[0]), str(query.before[1])]
    if query.filter != "all":
        where.append(state[query.filter])
    if query.session_id is not None:
        where.append("id = ?")
        params.append(query.session_id)
    return (f"SELECT id, archived, model_config, {order_at} AS order_at, {state['unread']} AS unread, "
            f"{state['running']} AS running, {state['needs_review']} AS needs_review FROM sessions "
            f"WHERE {' AND '.join(where)} ORDER BY {order_at} DESC, id DESC LIMIT ?",
            (*params, max(0, int(query.limit))))


def marker_listing(db, query) -> dict[str, Any]:
    """A ``MarkerListingQuery`` page plus counts over every live marked row, in one read transaction.

    "Live" excludes a compressed root: its continuation child holds the conversation and the rotation
    copies the marker forward, so the root would otherwise be listed as a second, stale copy of the same
    item. The page is ``marker_page_sql`` and the counts one aggregate over the same partial index, so
    no caller materialises the kept rows.
    """
    from dataclasses import replace
    from persistence.sqlite.conversation._store.sessions import _parse_model_config
    state = _marker_state_sql(query)

    def read(conn):
        # One read transaction on whichever connection serves it (a pooled reader, or the writer
        # connection under its lock): the tip, page and counts see one generation, with no retry.
        narrowed = query
        if query.session_id is not None:
            # An id listed before its run compressed names the live tip's item (the write paths resolve
            # it the same way); one row needs no counts over every kept result.
            narrowed = replace(query, session_id=_compression_tip_on(db, conn, query.session_id))
        rows = conn.execute(*marker_page_sql(narrowed)).fetchall()
        counts = (0, 0, 0) if query.session_id is not None else conn.execute(
            f"SELECT COUNT(*), TOTAL({state['unread']}), TOTAL({state['needs_review']}) FROM sessions "
            f"WHERE {_marker_live_sql(query)}").fetchone()
        return rows, counts

    rows, counts = _in_one_read(db, read)
    return {"rows": [{"session_id": row["id"], "order_at": float(row["order_at"] or 0),
                      "unread": bool(row["unread"]), "running": bool(row["running"]),
                      "needs_review": bool(row["needs_review"]), "archived": bool(row["archived"]),
                      "model_config": _parse_model_config(row["model_config"])} for row in rows],
            "total": int(counts[0]), "unread": int(counts[1]), "needs_review": int(counts[2])}
