"""Carried compaction copies take their message's durable timestamp, by ``message_uid`` (#155151)."""

from __future__ import annotations

from typing import Any

from session_rules.turns import message_uid_or_none
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.rules import coerce_epoch
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders


def _carry_uid_timestamps(holder: StoreHolder, conn, parent_session_id: str, messages: list[dict[str, Any]], *,
                          exclude_ids: Any = (), replacements: dict[int, int] | None = None) -> set[int]:
    """Give each carried row without a timestamp its message's durable timestamp, so the copy keeps the
    original's display identity (see _display_dedupe_key). A message is its ``message_uid``: the donor is the
    earliest stored row of *parent_session_id* with the SAME uid, never a row matched by content (eight equal
    replies are eight messages, #155151). *exclude_ids* (unseen concurrent appends, cloned instead) never
    donate. A dict without a uid, or whose uid has no stored row, keeps its caller-supplied/now_ts value.
    Only active rows about to be archived or superseded can donate. Never borrow from an undo row.
    """
    wanted = {uid for msg in messages if (uid := message_uid_or_none(msg))}
    replacements = replacements or {}
    consumed = set()
    excluded = set(exclude_ids)
    donors = {}
    for chunk in _id_chunks(sorted(wanted)):
        for row in conn.execute(
                f"SELECT id, message_uid, timestamp FROM messages WHERE session_id = ? AND active = 1 "
                f"AND message_uid IN ({_placeholders(chunk)}) ORDER BY id", (parent_session_id, *chunk)):
            if row["id"] not in excluded:
                donors.setdefault(row["message_uid"], {})[row["id"]] = row["timestamp"]
    # Reserve named occurrences first, even if the caller supplied their timestamps.
    # A stale row id cannot name a different donor. Anonymous carries consume the
    # remaining same-UID donors in physical order, once each.
    for msg in sorted(messages, key=lambda item: item.get("_row_id") is None):
        available = donors.get(message_uid_or_none(msg))
        if not available:
            continue
        rid = msg.get("_row_id")
        donor = replacements.get(rid, rid) if rid is not None else next(iter(available))
        if donor not in available:
            continue
        consumed.add(donor)
        stamp = available.pop(donor)
        if stamp is not None and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None:
            msg["timestamp"] = stamp
    return consumed


def recover_legacy_carry_uids(holder, conn, session_id: str, messages: list[dict[str, Any]], watermark: Any) -> None:
    """Only a durable row id can recover a missing UID. A timestamp is never a name."""
    from persistence.sqlite.conversation._store.coverage import _same_payload, _same_version

    seen = {uid for msg in messages if (uid := message_uid_or_none(msg))}
    for msg in messages:
        rid = msg.get("_row_id")
        if type(rid) is not int or message_uid_or_none(msg) or msg.get("_compressed_summary"):
            continue
        if watermark is not None and rid > watermark:
            continue
        row = conn.execute("SELECT * FROM messages WHERE session_id = ? AND active = 1 AND id = ?",
                           (session_id, rid)).fetchone()
        if row and (uid := row["message_uid"]) and uid not in seen and _same_payload(row, msg):
            if _same_version(holder, row, dict(msg, message_uid=uid)):
                msg["message_uid"] = uid
                seen.add(uid)


def legacy_display_copies(holder, conn, sid, messages, watermark, covered):
    """Pre-UID clients can replay a verbatim display copy, including an old user
    handoff wrapped around an identical prompt. Preserve the display cursor only:
    never give the new row the old UID, clock, or authority to claim a raced row.
    """
    from persistence.sqlite.conversation._store.messages import _serialized_message_row
    from persistence.sqlite.conversation._store.reasoning import row_as_written

    targets = snapshot_display_links(conn, sid)
    links = []
    claimed = set()
    for msg in messages:
        if message_uid_or_none(msg) or msg.get("_row_id") is not None or msg.get("_compressed_summary"):
            continue
        stamp = coerce_epoch(msg.get("timestamp"), field="message timestamp")
        if stamp is None or msg.get("role") not in ("user", "assistant"):
            continue
        data = _serialized_message_row(holder, sid, msg, stamp)
        rows = conn.execute(
            "SELECT * FROM messages WHERE session_id = ? AND display_identity = ? AND timestamp = ? "
            "AND display_kind IS ? AND active = 1 AND _compressed_summary = 0 LIMIT 2",
            (sid, data["display_identity"], stamp, data["display_kind"])).fetchall()
        if len(rows) != 1:
            continue
        row = rows[0]
        rid = row["id"]
        if rid in claimed or (watermark is not None and rid > watermark) or (covered is not None and rid not in covered):
            continue
        # display_identity includes the exact stored prompt (minus a user handoff),
        # role, tool fields and timestamp. Require equal replay sidecars as well.
        if row["role"] != "user" and row["content"] != data["content"]:
            continue
        # Read the row as this build writes it: a legacy row holds an equal reasoning pair twice (#125273).
        written = row_as_written(row)
        if any(written[k] != value for k, value in data.items() if k not in ("message_uid", "content")):
            continue
        # A prior UID-preserving carry can leave the link pointing to an
        # archived sibling. Move the whole proven chain, never a live sibling.
        if uid := row["message_uid"]:
            siblings = conn.execute("SELECT id, active FROM messages WHERE session_id = ? AND message_uid = ? "
                                    "AND (active = 1 OR compacted = 1)", (sid, uid)).fetchall()
            if sum(active for _, active in siblings) != 1:
                continue
            origins = targets.setdefault(rid, (uid, []))[1]
            for earlier, active in siblings:
                if not active:
                    origins.extend(targets.pop(earlier, (None, []))[1])
                    origins.append(earlier)
        claimed.add(rid)
        links.append((rid, msg))
    return targets, links


def snapshot_display_links(conn, sid):
    """Remember proven forward links before SQLite's visibility/delete triggers
    reset shared slots. The target's UID survives a rewind of its physical row;
    the source may still lack a UID or have received a different one at backfill.
    """
    # Before the first archive, a single session/active probe avoids scanning the live conversation.
    if conn.execute("SELECT 1 FROM messages WHERE session_id = ? AND active = 0 LIMIT 1", (sid,)).fetchone() is None:
        return {}
    targets = {}
    # The display index contains only visible rows, so its inactive entries are exactly the archives.
    # Test the forward link there: reading compacted from each source row walks past the message body.
    for origin, target, uid in conn.execute(
            "SELECT a.id, t.id, t.message_uid FROM messages a INDEXED BY idx_messages_display_page "
            "JOIN messages t ON t.id = a.display_order AND t.session_id = a.session_id "
            "WHERE a.session_id = ? AND a.active = 0 AND (a.active = 1 OR a.compacted = 1) "
            "AND a.display_order > a.id AND (t.active = 1 OR t.compacted = 1)", (sid,)):
        targets.setdefault(target, (uid, []))[1].append(origin)
    return targets


def link_legacy_display_copies(conn, sid, legacy):
    """Retarget each archive to its surviving representative. An explicit copy
    wins; otherwise retain the old target while visible, then follow its UID to
    a unique live successor. Never guess between multiple live occurrences.
    """
    targets, copies = legacy
    for rid, msg in copies:
        new = msg["_row_id"]
        _, origins = targets.pop(rid, (None, []))
        archived = conn.execute("SELECT compacted FROM messages WHERE id = ?", (rid,)).fetchone()[0]
        if archived:
            origins.append(rid)
        if origins:
            targets[new] = (None, origins)
        else:
            conn.execute("UPDATE messages SET display_order = ? WHERE id = ?", (rid, new))
    for target, (uid, origins) in targets.items():
        if not conn.execute("SELECT 1 FROM messages WHERE id = ? AND session_id = ? "
                            "AND (active = 1 OR compacted = 1)", (target, sid)).fetchone():
            if not uid:
                continue
            rows = conn.execute("SELECT id FROM messages WHERE session_id = ? AND active = 1 "
                                "AND message_uid = ? LIMIT 2", (sid, uid)).fetchall()
            if len(rows) != 1:
                continue
            target = rows[0][0]
        conn.executemany("UPDATE messages SET display_order = ? WHERE id = ? AND display_order IS NOT ?",
                         [(target, rid, target) for rid in [*origins, target]])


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
    consumed = _carry_uid_timestamps(holder, conn, parent_session_id, messages)
    try:
        candidates = [i for i, msg in enumerate(messages)
            if not message_uid_or_none(msg) and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None]
        if not candidates:
            return
        donors: dict[tuple[Any, ...], list[Any]] = {}
        for row in conn.execute(
                "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name FROM messages "
                "WHERE session_id = ? AND active = 1 ORDER BY id", (parent_session_id,)).fetchall():
            if row["id"] in consumed:
                continue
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
