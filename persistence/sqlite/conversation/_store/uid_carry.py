"""Carried compaction copies take their message's durable timestamp, by ``message_uid`` (#155151)."""

from __future__ import annotations

from typing import Any

from session_rules.turns import message_uid_or_none
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.rules import coerce_epoch
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders


def _carry_uid_timestamps(holder: StoreHolder, conn, parent_session_id: str, messages: list[dict[str, Any]], *,
                             exclude_ids: Any = ()) -> None:
    """Give each carried row without a timestamp its message's durable timestamp, so the copy keeps the
    original's display identity (see _display_dedupe_key). A message is its ``message_uid``: the donor is the
    earliest stored row of *parent_session_id* with the SAME uid, never a row matched by content (eight equal
    replies are eight messages, #155151). *exclude_ids* (unseen concurrent appends, cloned instead) never
    donate. A dict without a uid, or whose uid has no stored row, keeps its caller-supplied/now_ts value.
    Only active rows about to be archived or superseded can donate. Never borrow from an undo row.
    """
    wanted = {uid for msg in messages if (uid := message_uid_or_none(msg))
              and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None}
    excluded = set(exclude_ids)
    donors = {}
    for chunk in _id_chunks(sorted(wanted)):
        for row in conn.execute(
                f"SELECT id, message_uid, timestamp FROM messages WHERE session_id = ? AND active = 1 "
                f"AND message_uid IN ({_placeholders(chunk)}) ORDER BY id", (parent_session_id, *chunk)):
            if row["id"] not in excluded:
                donors.setdefault(row["message_uid"], row["timestamp"])
    for msg in messages:
        uid = message_uid_or_none(msg)
        if uid in donors and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None:
            msg["timestamp"] = donors[uid]


def recover_legacy_carry_uids(conn, session_id: str, messages: list[dict[str, Any]], watermark: Any) -> None:
    """Upgrade pre-UID compaction input that only preserved exact durable epochs.

    An old caller can still name a unique original by its physical id or its exact
    epoch. Only within the held window, before the writer mints new ids. Never
    guess between same-tick turns, compare bodies, or change an explicit UID.
    """
    seen = {uid for msg in messages if (uid := message_uid_or_none(msg))}
    for msg in messages:
        if message_uid_or_none(msg) or msg.get("_compressed_summary"):
            continue
        row_id, stamp = msg.get("_row_id"), msg.get("timestamp")
        if row_id is None and stamp is None:
            continue
        predicate, value = ("id", row_id) if row_id is not None else ("timestamp", stamp)
        rows = conn.execute(
            f"SELECT id, message_uid, role FROM messages WHERE session_id = ? AND active = 1 AND {predicate} = ? LIMIT 2",
            (session_id, value)).fetchall()
        if len(rows) != 1 or rows[0]["role"] != msg.get("role"):
            continue
        rid, uid = rows[0]["id"], rows[0]["message_uid"]
        if uid and uid not in seen and (watermark is None or rid <= watermark):
            msg["message_uid"] = uid
            seen.add(uid)


def _new_occurrence_slot(conn, row_id: int) -> None:
    """A fresh append is not a carried generation, even on the same clock tick as an identical row.

    The historical insert trigger may have borrowed another occurrence's display slot. Reclaim the
    new row's own position; the uid projection still resolves any archived predecessor on reads.
    """
    conn.execute("UPDATE messages SET display_order = id WHERE id = ? AND display_order != id", (row_id,))


def _carry_parent_timestamps(holder: StoreHolder, conn, parent_session_id: str, messages: list[dict[str, Any]]) -> None:
    """Adopt the durable parent row's timestamp onto carried handoff rows so the re-inserted child row keeps
    the original's display identity (see _display_dedupe_key). Idempotent; never overwrites a timestamp the
    dict already carries; rows with no match keep their caller-supplied/now_ts value.

    Content identity = _display_dedupe_key's content key minus the timestamp (role, encoded content,
    tool_call_id, encoded tool_calls, tool_name). Donors are the parent's ACTIVE rows, consumed first-match-wins in id
    order so two identical-content turns cannot both grab the same parent row. Best-effort: on any error
    the insert falls back to today's behavior (publish-time stamp) and never breaks publish.
    """
    from persistence.sqlite.conversation._store.messages import _encode_content, _parse_tool_calls, _scrub_surrogates
    import json

    # Rotation is a separate lineage contract (#59661). Keep its pre-uid handoff compatibility
    # for callers supplying no identifiers. Never use it for an in-place carry or an identified row.
    _carry_uid_timestamps(holder, conn, parent_session_id, messages)
    try:
        candidates = [i for i, msg in enumerate(messages)
            if not message_uid_or_none(msg) and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None]
        if not candidates:
            return
        donors: dict[tuple[Any, ...], list[Any]] = {}
        for row in conn.execute(
                "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name FROM messages "
                "WHERE session_id = ? AND active = 1 ORDER BY id", (parent_session_id,)).fetchall():
            donors.setdefault((row["role"], row["content"], row["tool_call_id"], row["tool_calls"],
                row["tool_name"]), []).append(row["timestamp"])
        for i in candidates:
            msg = messages[i]
            tool_calls = _parse_tool_calls(msg.get("tool_calls"))
            key = (msg.get("role", "unknown"), _encode_content(msg.get("content")),
                msg.get("tool_call_id"), json.dumps(tool_calls) if tool_calls else None,
                _scrub_surrogates(msg.get("tool_name")))
            queue = donors.get(key)
            if queue:
                msg["timestamp"] = queue.pop(0)
    except Exception:  # health: allow BLE001 -- a failed carry keeps the publish-time stamps
        return  # Best-effort: a failed carry falls back to the publish-time stamp, never breaks publish.
