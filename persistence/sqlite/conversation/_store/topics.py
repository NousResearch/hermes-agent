"""Session topic persistence: the opt-in topic segmentation model.

A topic is a row in ``session_topics`` whose ``session_id`` is the compression-lineage
root of the conversation (not necessarily the row that currently receives messages);
``messages.topic_id`` labels each transcript row with the topic it belongs to. The label
is internal replay metadata — never provider payload — so prompt caching is untouched.

Re-expressed from the former ``hermes_state_topics.py`` mixin as module functions with
``holder: StoreHolder`` first (the ``_store/`` convention).
"""

from __future__ import annotations
import re
import time
from typing import Any, Optional

from persistence.sqlite.conversation._store.compression import _session_turn_lease_key_on_conn
from persistence.sqlite.conversation._store.sql_common import _placeholders


def _normalized_topic_title(value: Any) -> str:
    """Database comparison key for model/CLI supplied topic titles."""
    text = " ".join(str(value or "").strip().lower().split())
    return "-".join(re.findall(r"[a-z0-9]+", text))[:96]


def _topic_conversation_id_on_conn(holder, conn, session_id: str) -> str:
    """Compression-lineage root used by topics and the session turn lease."""
    return _session_turn_lease_key_on_conn(holder, conn, session_id)


def _topic_lineage_ids_on_conn(holder, conn, session_id: str) -> list[str]:
    """Current compression lineage, newest to oldest, on one connection."""
    from persistence.sqlite.conversation._store.messages import _is_explicit_fork_child_row

    result: list[str] = []
    current = session_id
    seen: set[str] = set()
    while current and current not in seen:
        seen.add(current)
        result.append(current)
        row = conn.execute(
            "SELECT id, parent_session_id, source, model_config, end_reason "
            "FROM sessions WHERE id = ?", (current,),
        ).fetchone()
        if row is None:
            break
        current_row = dict(row)
        parent_id = current_row.get("parent_session_id")
        if not parent_id or _is_explicit_fork_child_row(holder, current_row, include_reset=True):
            break
        parent = conn.execute(
            "SELECT end_reason FROM sessions WHERE id = ?", (parent_id,),
        ).fetchone()
        if parent is None or parent["end_reason"] != "compression":
            break
        current = str(parent_id)
    return result


def _topics_for_conversation_on_conn(conn, conversation_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """SELECT t.id, t.title, t.normalized_title, t.summary, t.state,
                  t.created_at, t.last_active_at,
                  (SELECT COUNT(*) FROM messages m
                   WHERE m.topic_id = t.id AND m.active = 1) AS message_count
           FROM session_topics t WHERE t.session_id = ?
           ORDER BY t.last_active_at DESC, t.id DESC""",
        (conversation_id,),
    ).fetchall()
    return [dict(row) for row in rows]


def get_topics(holder, session_id: str) -> list[dict[str, Any]]:
    """Topics for a session's compression lineage, most recently active first."""
    if not session_id:
        return []
    with holder._read_ctx() as conn:
        conversation_id = _topic_conversation_id_on_conn(holder, conn, session_id)
        return _topics_for_conversation_on_conn(conn, conversation_id)


def get_active_topic(holder, session_id: str) -> Optional[dict[str, Any]]:
    return next((topic for topic in get_topics(holder, session_id) if topic["state"] == "active"), None)


def ensure_session_topic(holder, session_id: str, title: str) -> dict[str, Any]:
    """Return/create one active topic and adopt unlabelled legacy rows atomically."""
    clean_title = " ".join(str(title or "session").strip().split())[:64] or "session"
    normalized = _normalized_topic_title(clean_title) or "session"
    now = time.time()

    def _do(conn):
        conversation_id = _topic_conversation_id_on_conn(holder, conn, session_id)
        topics = _topics_for_conversation_on_conn(conn, conversation_id)
        active = next((topic for topic in topics if topic["state"] == "active"), None)
        if active is None and topics:
            active = topics[0]
            conn.execute(
                "UPDATE session_topics SET state = 'active', last_active_at = ? WHERE id = ?",
                (now, active["id"]),
            )
            active = {**active, "state": "active", "last_active_at": now}
        if active is None:
            topic_id = conn.execute(
                """INSERT INTO session_topics
                   (session_id, title, normalized_title, summary, state, created_at, last_active_at)
                   VALUES (?, ?, ?, NULL, 'active', ?, ?)""",
                (conversation_id, clean_title, normalized, now, now),
            ).lastrowid
            active = {
                "id": topic_id, "title": clean_title, "normalized_title": normalized,
                "summary": None, "state": "active", "created_at": now,
                "last_active_at": now, "message_count": 0,
            }
        lineage_ids = _topic_lineage_ids_on_conn(holder, conn, session_id)
        if lineage_ids:
            conn.execute(
                f"UPDATE messages SET topic_id = ? WHERE topic_id IS NULL "
                f"AND session_id IN ({_placeholders(lineage_ids)})",
                (active["id"], *lineage_ids),
            )
        return active

    return holder._execute_write(_do)


def create_topic(holder, session_id: str, title: str, summary: Optional[str] = None) -> int:
    """Archive the prior active topic and create a new active topic atomically."""
    selected = activate_topic_for_messages(
        holder, session_id, title=title, summary=summary, message_ids=[]
    )
    return int(selected["id"])


def set_active_topic(holder, session_id: str, topic_id: int) -> bool:
    """Activate an existing topic; an invalid id leaves the prior topic unchanged."""
    try:
        activate_topic_for_messages(holder, session_id, topic_id=topic_id, message_ids=[])
        return True
    except (LookupError, ValueError):
        return False


def activate_topic_for_messages(
    holder, session_id: str, *, topic_id: Optional[int] = None,
    title: Optional[str] = None, summary: Optional[str] = None,
    message_ids: Optional[list[int]] = None,
    turn_lease_holder: Optional[str] = None,
) -> dict[str, Any]:
    """Activate/create a topic and retag exact current-turn rows in one transaction."""
    from persistence.sqlite.conversation._store.messages import _check_transcript_write_guards

    clean_title = " ".join(str(title or "").strip().split())[:64]
    normalized = _normalized_topic_title(clean_title)
    ids = list(dict.fromkeys(
        int(row_id) for row_id in (message_ids or [])
        if isinstance(row_id, int) and not isinstance(row_id, bool) and row_id > 0
    ))
    now = time.time()

    def _do(conn):
        _check_transcript_write_guards(
            holder, conn, session_id, None, turn_lease_holder=turn_lease_holder
        )
        conversation_id = _topic_conversation_id_on_conn(holder, conn, session_id)
        target = None
        if topic_id is not None:
            target = conn.execute(
                "SELECT * FROM session_topics WHERE id = ? AND session_id = ?",
                (int(topic_id), conversation_id),
            ).fetchone()
            if target is None:
                raise LookupError(f"Topic {topic_id} does not belong to session {session_id}")
        else:
            if not clean_title or not normalized:
                raise ValueError("topic title must not be empty")
            target = conn.execute(
                """SELECT * FROM session_topics
                   WHERE session_id = ? AND normalized_title = ?
                   ORDER BY last_active_at DESC, id DESC LIMIT 1""",
                (conversation_id, normalized),
            ).fetchone()
            if target is None:
                new_id = conn.execute(
                    """INSERT INTO session_topics
                       (session_id, title, normalized_title, summary, state, created_at, last_active_at)
                       VALUES (?, ?, ?, ?, 'warm', ?, ?)""",
                    (conversation_id, clean_title, normalized, summary, now, now),
                ).lastrowid
                target = conn.execute(
                    "SELECT * FROM session_topics WHERE id = ?", (new_id,),
                ).fetchone()
        target_id = int(target["id"])
        conn.execute(
            "UPDATE session_topics SET state = 'warm' "
            "WHERE session_id = ? AND state = 'active' AND id != ?",
            (conversation_id, target_id),
        )
        conn.execute(
            "UPDATE session_topics SET state = 'active', last_active_at = ? WHERE id = ?",
            (now, target_id),
        )
        if ids:
            rows = conn.execute(
                f"SELECT id, session_id FROM messages WHERE id IN ({_placeholders(ids)})",
                ids,
            ).fetchall()
            if len(rows) != len(ids) or any(
                _topic_conversation_id_on_conn(holder, conn, row["session_id"]) != conversation_id
                for row in rows
            ):
                raise LookupError("message ids do not all belong to this conversation")
            conn.execute(
                f"UPDATE messages SET topic_id = ? WHERE id IN ({_placeholders(ids)})",
                (target_id, *ids),
            )
        updated = conn.execute(
            """SELECT t.id, t.title, t.normalized_title, t.summary, t.state,
                      t.created_at, t.last_active_at,
                      (SELECT COUNT(*) FROM messages m
                       WHERE m.topic_id = t.id AND m.active = 1) AS message_count
               FROM session_topics t WHERE t.id = ?""",
            (target_id,),
        ).fetchone()
        return dict(updated)

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


def retract_topic_turn_messages(
    holder, session_id: str, message_ids, *, turn_lease_holder: Optional[str] = None,
) -> int:
    """Delete exactly the given transcript rows by SQLite row id (no orphan sweep).

    The quarantine path removes a failed topic turn's rows so the next turn does not
    replay them; the ids are the exact durable rows the turn wrote, so the delete is
    unambiguous and never widens to other topics' rows. Runs under the same fenced-write
    guard as every transcript mutation.
    """
    from persistence.sqlite.conversation._store.messages import _check_transcript_write_guards
    from persistence.sqlite.conversation._store.messages_sql import _tool_calls_len

    ids = list(dict.fromkeys(message_ids))
    if not ids or any(type(row_id) is not int or row_id <= 0 for row_id in ids):
        raise ValueError("expected positive current-turn row ids")

    def _do(conn):
        _check_transcript_write_guards(
            holder, conn, session_id, None, turn_lease_holder=turn_lease_holder,
            reject_active_turn_lease=not bool(turn_lease_holder),
            reject_active_compression_lock=True,
        )
        rows = conn.execute(
            f"SELECT id, tool_calls FROM messages WHERE session_id = ? "
            f"AND id IN ({_placeholders(ids)})",
            (session_id, *ids),
        ).fetchall()
        if len(rows) != len(ids):
            raise LookupError("current-turn message ids are not all in this session")
        tool_calls = sum(_tool_calls_len(row["tool_calls"], scalar=1) for row in rows)
        conn.execute(
            f"DELETE FROM messages WHERE session_id = ? AND id IN ({_placeholders(ids)})",
            (session_id, *ids),
        )
        conn.execute(
            "UPDATE sessions SET message_count = MAX(0, message_count - ?), "
            "tool_call_count = MAX(0, tool_call_count - ?) WHERE id = ?",
            (len(ids), tool_calls, session_id),
        )
        return len(ids)

    return holder._execute_write(_do, patience_s=holder._TRANSCRIPT_WRITE_PATIENCE_S)


def rehome_or_delete_session_topics(conn, owner_ids) -> None:
    """Keep compression-lineage topics reachable when owner rows are deleted."""
    doomed = [sid for sid in dict.fromkeys(owner_ids) if sid]
    if not doomed:
        return
    doomed_ph = _placeholders(doomed)
    for owner_id in doomed:
        replacement = conn.execute(
            f"""SELECT m.session_id, MAX(m.id) AS newest
                FROM messages m
                JOIN session_topics t ON t.id = m.topic_id
                JOIN sessions s ON s.id = m.session_id
                WHERE t.session_id = ? AND m.session_id NOT IN ({doomed_ph})
                GROUP BY m.session_id ORDER BY newest DESC LIMIT 1""",
            (owner_id, *doomed),
        ).fetchone()
        if replacement is not None:
            conn.execute(
                "UPDATE session_topics SET session_id = ? WHERE session_id = ?",
                (replacement["session_id"], owner_id),
            )
        else:
            conn.execute("DELETE FROM session_topics WHERE session_id = ?", (owner_id,))
