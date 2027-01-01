"""Display reads paint a carried message once, as its archived original."""


from __future__ import annotations
import json
from typing import Any, Iterable
from session_rules.turns import (
    ABSORBED_MESSAGE_UIDS, _STEER_MARKER_LEAD, MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND, message_uid_or_none,
)
from persistence.sqlite._schema_ddl import _sql_json_extract


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")


def carried_text(conn, session_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Look up the durable originals before compaction archives them or rotates the session.

    A restore strips outer whitespace for the model. That view must not replace the
    original bytes when a carried message is written back: content keys its display slot.
    Only active rows of this parent can donate, never a rewound or earlier generation.
    The stored row also holds the message's current reactions; :func:`durable_copy` puts them on the copy.
    """
    uids = [uid for msg in messages if msg.get("role") in ("user", "assistant")
            and not msg.get("_compressed_summary") and (uid := message_uid_or_none(msg))]
    if not uids:
        return {}
    rows = conn.execute(
        "SELECT message_uid, role, timestamp, display_kind, content, tool_calls, display_metadata FROM messages "
        "WHERE session_id = ? AND active = 1 AND message_uid IN (SELECT value FROM json_each(?)) "
        "AND _compressed_summary = 0",
        (session_id, json.dumps(uids)))
    return {row["message_uid"]: row for row in rows}


def _clone_message_rows(holder, conn, tail_ids: list[int], *, session_id: str | None = None, archived: bool = False) -> None:
    """Clone all payload columns at a fresh display position, live unless explicitly archived."""
    from persistence.sqlite.conversation._store.messages import _message_column_names
    from persistence.sqlite.conversation._store.sql_common import _placeholders

    retarget = session_id is not None
    # A clone is a newly positioned display generation. Copy its indexed
    # identity, but let the insert trigger assign order from rows that are
    # still display-visible (the source may just have become rewind-only).
    skip = ("id", "active", "compacted", "display_order") + (("session_id",) if retarget else ())
    col_list = ", ".join(c for c in _message_column_names(holder, conn) if c not in skip)
    conn.execute(
        f"INSERT INTO messages ({col_list}, {'session_id, ' if retarget else ''}active, compacted) "
        f"SELECT {col_list}, {'?, ' if retarget else ''}?, ? FROM messages "
        f"WHERE id IN ({_placeholders(tail_ids)}) ORDER BY id",
        ([session_id] if retarget else []) + [int(not archived), int(archived), *tail_ids])


def _model_join(row) -> bool:
    from persistence.sqlite.conversation._store.messages import _decode_display_metadata

    # A standalone model-only reply is itself a source, not a join with archived children.
    return len(_reply_uids(row)) > 1 and bool(
        (_decode_display_metadata(row["display_metadata"]) or {}).get(MODEL_ONLY_DISPLAY_METADATA_KEY))


def _reply_uids(row) -> list[str]:
    from persistence.sqlite.conversation._store.identity import _uid_list

    return [row["message_uid"], *_uid_list(row["absorbed_message_uids"])]


def _archived_replies(conn, session_id: str, join) -> list[int]:
    """Never retire a message by text alone, or guess between multiple copies of a UID.

    Older versions stored a join as the visible reply. That row is a source like any other; only a
    model-only join, shown through its own sources, is not."""
    uids = _reply_uids(join)
    rows = [row for row in conn.execute(
        "SELECT id, message_uid, absorbed_message_uids, content, display_metadata FROM messages "
        "WHERE session_id = ? AND active = 0 AND compacted = 1 AND role = 'assistant' AND tool_calls IS NULL "
        "AND _compressed_summary = 0 "
        "AND message_uid IN (SELECT value FROM json_each(?)) ORDER BY id",
        (session_id, json.dumps(uids))) if not _model_join(row)]
    if len(rows) > 1 and _matches_repaired_replies(join["content"], uids, rows):
        return [row["id"] for row in rows]
    return []


def _show_edit(msg: dict[str, Any]) -> None:
    # A reload carries the old join's flag. It can outlive the edit in a reused live dict.
    metadata = dict(msg.get("display_metadata") or {})
    if metadata.pop(MODEL_ONLY_DISPLAY_METADATA_KEY, False):
        msg["display_metadata"] = metadata or None


def _reply_sources(conn, session_id: str, msg: dict[str, Any], rows: list[Any], uids: list[str],
                   rewind_ids: list[int]) -> list[int]:
    from persistence.sqlite.conversation._store.messages import _decode_content
    from persistence.sqlite.conversation._store.rules import ABSORBED_ROW_IDS

    source = rows[0]
    if msg.get("_row_id") is not None and msg["_row_id"] != source["id"]:
        return []
    if len(rows) == 1 and uids == _reply_uids(source):
        # The caller may still hold the inactive absorbed IDs after stamp_live. The
        # active join now owns the full UID sequence. Verify the originals against
        # its stored text *before* replacing it with a possibly edited version.
        if not _model_join(source):
            if source["display_kind"] is None and _decode_content(source["content"]) == msg.get("content"):
                _show_edit(msg)
            return []
        originals = _archived_replies(conn, session_id, source)
        if originals and _decode_content(source["content"]) != msg.get("content"):
            if isinstance(msg.get("content"), str) and msg["content"].strip() and source["id"] in rewind_ids:
                rewind_ids.extend(originals)
                _show_edit(msg)
            return []
        return originals

    if len(rows) < 2:
        return []
    if absorbed := msg.get(ABSORBED_ROW_IDS):
        # A live dict keeps the IDs an earlier compaction retired. Only the active ones name a source here.
        active = {row["id"] for row in conn.execute(
            "SELECT id FROM messages WHERE session_id = ? AND active = 1 AND id IN (SELECT value FROM json_each(?))",
            (session_id, json.dumps(list(absorbed))))}
        if [i for i in absorbed if i in active] != [row["id"] for row in rows[1:]]:
            return []
    if not _matches_repaired_replies(msg.get("content"), uids, rows):
        return []
    # A later notification may extend a join that was already carried once.
    parts = [_archived_replies(conn, session_id, row) if _model_join(row) else [row["id"]] for row in rows]
    return [i for part in parts for i in part] if all(parts) else []


def prepare_repaired_replies(conn, session_id: str, messages: list[dict[str, Any]], tail_count: int,
                             covered: set[int], rewind_ids: list[int]) -> dict[int, list[int]]:
    """Map each repaired tail dict to the replies to copy at its new position.

    Leaving the originals at their old IDs puts the answers before a carried question.
    The copies are archived display rows, never active model input.
    """
    if tail_count <= 0:
        return {}
    # The CLI and gateway can reload without row IDs. The ordered UIDs still
    # have to resolve to the exact, covered rows of this session.
    candidates = [(msg, [uid, *msg[ABSORBED_MESSAGE_UIDS]]) for msg in messages[-tail_count:]
                  if msg.get("role") == "assistant" and (uid := message_uid_or_none(msg))
                  and msg.get(ABSORBED_MESSAGE_UIDS) and not msg.get("tool_calls")
                  and not msg.get("_compressed_summary")]
    if not candidates:
        return {}
    wanted = {u for _, uids in candidates for u in uids}
    rows = conn.execute(
        "SELECT id, message_uid, absorbed_message_uids, content, display_kind, display_metadata FROM messages "
        "WHERE session_id = ? AND active = 1 AND role = 'assistant' AND tool_calls IS NULL "
        "AND _compressed_summary = 0 AND message_uid IN (SELECT value FROM json_each(?))",
        (session_id, json.dumps(list(wanted))))
    by_uid: dict[str, list[Any]] = {}
    for row in rows:
        by_uid.setdefault(row["message_uid"], []).append(row)
    copies = {}
    for msg, uids in candidates:
        run = [row for u in uids for row in by_uid.get(u, ())]
        if not run or any(row["id"] not in covered for row in run):
            continue
        run.sort(key=lambda row: row["id"])
        originals = _reply_sources(conn, session_id, msg, run, uids, rewind_ids)
        if originals:
            rewind_ids.extend(originals)
            copies[id(msg)] = originals
            # Not ``display_kind="hidden"``: readers of the live rows alone (the terminal's history, a
            # branch boundary) never see the archived originals and still need this reply.
            msg["display_metadata"] = {**(msg.get("display_metadata") or {}), MODEL_ONLY_DISPLAY_METADATA_KEY: True}
    return copies


def _matches_repaired_replies(content: Any, expected: list[str], rows: list[Any]) -> bool:
    from persistence.sqlite.conversation._store.messages import _decode_content

    uids = [uid for row in rows for uid in _reply_uids(row)]
    if not all(uids) or uids != expected or len(uids) != len(set(uids)):
        return False
    parts = [_decode_content(row["content"]) for row in rows]
    return (all(isinstance(part, str) and part.strip() for part in parts)
            and "\n".join(part.strip() for part in parts) == content)


def rewind_repaired_replies(conn, session_id: str, target_id: int) -> None:
    """Retire the displayed originals with a rewound model-only join."""
    joins = conn.execute(
        "SELECT message_uid, absorbed_message_uids, content, display_metadata FROM messages "
        "WHERE session_id = ? AND id >= ? AND active = 1 AND role = 'assistant' "
        "AND absorbed_message_uids IS NOT NULL", (session_id, target_id))
    for join in joins.fetchall():
        if _model_join(join):
            ids = _archived_replies(conn, session_id, join)
            conn.executemany("UPDATE messages SET compacted = 0 WHERE id = ?", [(i,) for i in ids])


def retire_pre_compaction_rows(conn, session_id: str, target_row_id: int) -> None:
    """Hide the archived rows of the turn that is about to be dropped from *target_row_id* on, and of later turns.

    A mid-reply compaction archives the reply's first steps and carries the prompt forward at a higher row id, on
    its own or merged into the summary. Only that prompt says where the turn began, by the lowest id of its uid:
    compaction can also carry an earlier turn's message to a place after it. Without one, nothing is hidden: a
    leftover step is better than a lost turn. Compaction can also carry an earlier message under a new uid, which
    then looks like this turn's own: when one of the rows repeats a message from before the prompt, nothing is
    hidden either. Call before the suffix goes inactive.
    """
    target = conn.execute("SELECT message_uid, absorbed_message_uids, _compressed_summary FROM messages "
                          "WHERE id = ? AND role = 'user'", (target_row_id,)).fetchone()
    if target is None:
        return
    uids = [uid for uid in _reply_uids(target) if uid]
    prompts = [row[0] for row in conn.execute(
        "SELECT MIN(id) FROM messages WHERE session_id = ? AND role = 'user' AND _compressed_summary = 0 "
        "AND message_uid IN (SELECT value FROM json_each(?)) GROUP BY message_uid",
        (session_id, json.dumps(uids)))]
    if not prompts:
        return
    # A row joined from several unanswered prompts goes whole; a summary can name an earlier turn's prompt too.
    began = max(prompts) if target["_compressed_summary"] else min(prompts)
    rows = conn.execute(
        "SELECT id, message_uid IN (SELECT value FROM json_each(?)) OR _compressed_summary = 1 OR NOT ("
        "IFNULL(tool_call_id, '') IN (SELECT tool_call_id FROM messages WHERE session_id = ? AND id < ? "
        "AND tool_call_id != '') OR (IFNULL(content, '') || IFNULL(tool_calls, '') != '' "
        "AND (role, IFNULL(content, ''), IFNULL(tool_calls, '')) IN (SELECT role, IFNULL(content, ''), "
        "IFNULL(tool_calls, '') FROM messages WHERE session_id = ? AND id < ? AND role != 'tool'))) "
        "FROM messages WHERE session_id = ? AND active = 0 AND compacted = 1 "
        "AND NOT EXISTS (SELECT 1 FROM messages kept WHERE kept.session_id = messages.session_id "
        "AND kept.active = 1 AND kept.id < ? AND kept.message_uid = messages.message_uid) "
        # One pass over the chat: a store with history has no index on (session_id, message_uid) (uid_rows).
        "AND message_uid IN (SELECT message_uid FROM messages WHERE session_id = ? AND message_uid != '' "
        "GROUP BY message_uid HAVING MIN(id) >= ?)",
        (json.dumps(uids), session_id, began, session_id, began, session_id, target_row_id, session_id, began)).fetchall()
    if all(own for _id, own in rows):
        conn.executemany("UPDATE messages SET compacted = 0 WHERE id = ?", [(row_id,) for row_id, _own in rows])


def joined_replies(conn, session_id: str) -> dict[int, list[int]]:
    """``{live model-only join: the archived replies the chat shows in its place}``."""
    joins = conn.execute(
        "SELECT id, message_uid, absorbed_message_uids, content, display_metadata FROM messages "
        "WHERE session_id = ? AND active = 1 AND role = 'assistant' AND absorbed_message_uids IS NOT NULL",
        (session_id,)).fetchall()
    return {row["id"]: ids for row in joins if _model_join(row) and (ids := _archived_replies(conn, session_id, row))}


def mark_live_replies(holder, rows: list[dict[str, Any]]) -> None:
    """A reply shown in place of a live join is as live as the join. Flagged archived, the Desktop reads it
    as summarized away and offers no Branch on it."""
    archived = [row for row in rows if row.get("role") == "assistant" and row.get("compacted")
                and not row.get("active") and "absorbed_message_uids" in row]
    for session_id in {row["session_id"] for row in archived}:
        joins = holder._read_retrying_ioerr(lambda conn, sid=session_id: joined_replies(conn, sid))
        live = {reply for ids in joins.values() for reply in ids}
        for row in archived:
            if row["id"] in live:
                row["active"], row["compacted"] = 1, 0


def durable_copy(msg: dict[str, Any], originals: dict[str, Any], timestamp: float) -> dict[str, Any]:
    """Override the insert only, never the live model dict or an actual edit."""
    original = originals.get(msg["message_uid"])
    if original is None or original["role"] != msg.get("role"):
        return msg
    from persistence.sqlite.conversation._store.core import REACTIONS_METADATA_KEY
    from persistence.sqlite.conversation._store.messages import _decode_display_metadata, _reaction_list
    # The live dict's reactions are the ones it was loaded with; the stored row's are current.
    loaded = msg.get("display_metadata") or {}
    if isinstance(loaded, dict):
        metadata = {key: value for key, value in loaded.items() if key != REACTIONS_METADATA_KEY}
        if reactions := _reaction_list(_decode_display_metadata(original["display_metadata"])):
            metadata[REACTIONS_METADATA_KEY] = reactions
        if metadata != loaded:
            msg = {**msg, "display_metadata": metadata or None}
    if (original["timestamp"] == timestamp and original["tool_calls"] is None
            and original["display_kind"] == msg.get("display_kind") != STEER_DISPLAY_KIND
            and not msg.get("_compressed_summary") and not msg.get("tool_calls")
            and isinstance(original["content"], str) and original["content"] != msg.get("content")
            and original["content"].strip() == msg.get("content")):
        return {**msg, "content": original["content"]}
    return msg


def display_copy_order_sql(alias: str) -> str:
    """ORDER BY that puts the row shown for a display slot first among its *alias* rows: the live copy, then
    the newest. A steer row whose content holds the turn's prompt (its words are only in the ``api_content``
    sidecar) comes after every other row: one stored before its sidecar was keyed shares the prompt's slot and
    never stands for it. The marker's lead is ASCII, so it reads the same in a JSON-encoded parts list."""
    return (f"CASE WHEN {alias}.display_kind = '{STEER_DISPLAY_KIND}' "
            f"THEN instr(COALESCE({alias}.content, ''), '{_STEER_MARKER_LEAD}') = 0 ELSE 0 END, "
            f"{alias}.active DESC, {alias}.id DESC")


# SQLite trim() defaults to ASCII space alone. Match the Unicode whitespace
# stripped by str.strip() on restore, including tabs and CRLF.
_SPACE_SQL = ("char(9,10,11,12,13,28,29,30,31,32,133,160,5760,8192,8193,8194,8195,8196,8197,"
              "8198,8199,8200,8201,8202,8232,8233,8239,8287,12288)")


def not_a_later_copy_sql(alias: str, *, users_only: bool = False, indexed: bool = True) -> str:
    """Drop split generations before LIMIT, even when the original is on another page."""
    # Prompt-only timeline queries must not touch tool payload columns.
    plain = "" if users_only else f"AND original.tool_calls IS NULL AND {alias}.tool_calls IS NULL "
    order = "display_order" if indexed else "id"
    roles = "'tool', 'user', 'assistant'" if indexed else "'user', 'assistant'"
    return (f" AND NOT ({alias}.role IN ({roles}) AND {alias}.message_uid IS NOT NULL "
            f"AND {alias}.message_uid != '' AND EXISTS ("
            f"SELECT 1 FROM messages AS original WHERE original.session_id = {alias}.session_id "
            f"AND original.timestamp = {alias}.timestamp AND original.message_uid = {alias}.message_uid "
            f"AND original.role = {alias}.role AND original.active = 0 AND original.compacted = 1 "
            f"AND +original.{order} < {alias}.{order} AND {_ORIGINAL_VISIBLE_SQL} "
            f"AND (original.role = 'tool' OR (original.display_kind IS {alias}.display_kind "
            f"AND original.display_kind IS NOT '{STEER_DISPLAY_KIND}' "
            f"AND original._compressed_summary = 0 AND {alias}._compressed_summary = 0 "
            f"{plain}AND original.content != {alias}.content "
            f"AND trim(original.content, {_SPACE_SQL}) = {alias}.content))))")


def legacy_copy_filter(conn, *, users_only: bool = False) -> str:
    """Pre-slot readers can use physical order, but older schemas have no durable uid."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
    if not {"message_uid", "_compressed_summary", "compacted"} <= columns:
        return ""
    return not_a_later_copy_sql("messages", users_only=users_only, indexed=False)


def _text_copy_ids(db: Any, rows: list[Any]) -> set[int]:
    """Recognize a pre-fix stripped copy in the full lineage, including rotation children."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    originals = {}
    later = set()
    for row in rows:
        if (row["role"] not in ("user", "assistant") or not row["message_uid"]
                or not (row["active"] or row["compacted"]) or row["display_kind"] == STEER_DISPLAY_KIND
                or row["_compressed_summary"] or row["tool_calls"] is not None):
            continue
        text = row["content"]
        if not isinstance(text, str):
            continue
        key = row["message_uid"], row["role"], row["timestamp"], row["display_kind"]
        if (original := originals.get((*key, text))) is not None:
            if not original["active"] or original["session_id"] != row["session_id"]:
                later.add(row["id"])
        elif (stripped := text.strip()) != text and not _is_model_only_row(db, row):
            originals.setdefault((*key, stripped), row)
    return later


def later_copy_ids(db: Any, rows: list[Any], *, display: bool) -> set[int]:
    """Python counterpart of :func:`not_a_later_copy_sql` for lineage reads."""
    if not rows or "compacted" not in rows[0].keys():
        return set()
    skipped = _later_tool_copy_ids(db, rows)
    if display:
        skipped.update(_text_copy_ids(db, rows))
    return skipped


def _later_tool_copy_ids(db: Any, rows: Iterable[Any]) -> set[int]:
    """Python twin of :func:`not_a_later_copy_sql` over display-set *rows*: the ids it skips, across the
    whole compression lineage. A tool result shows once, as its first copy: an archived original stands for
    every later copy, and a live one for a rewritten copy. A rotation carries a kept tool result into the child
    under the original's ``message_uid`` and timestamp, the lean tail rewritten to a stub (#168423), while the
    parent keeps the original live; identical copies need no rule here, they share a display key.
    Empty when the rows carry no slot (``display_order``) or archive flag (``compacted``)."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    tools = [row for row in rows if row["role"] == "tool"]
    candidates = [row for row in tools if row["active"] or row["compacted"]]
    if not candidates or "display_order" not in candidates[0].keys():
        return set()

    def owner(row):
        return row["message_uid"], row["timestamp"]

    first: dict[Any, Any] = {}
    for row in candidates:
        slot = row["display_order"]
        if row["message_uid"] and slot is not None and not _is_model_only_row(db, row):
            original = first.get(owner(row))
            if original is None or slot < original["display_order"]:
                first[owner(row)] = row

    def later_copy(row) -> bool:
        original = first.get(owner(row))
        if original is None or original["display_order"] >= row["display_order"]:
            return False
        return not original["active"] or original["content"] != row["content"]

    return {row["id"] for row in candidates
            if row["message_uid"] and row["display_order"] is not None and later_copy(row)}
