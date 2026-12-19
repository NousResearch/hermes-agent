"""Display reads paint a carried message once, as its archived original."""


from __future__ import annotations
import json
from typing import Any, Iterable
from session_rules.turns import _STEER_MARKER_LEAD, MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND, message_uid_or_none
from persistence.sqlite._schema_ddl import _sql_json_extract


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")


def carried_text(conn, session_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Look up the durable originals before compaction archives them or rotates the session.

    A restore strips outer whitespace for the model. That view must not replace the
    original bytes when a carried message is written back: content keys its display slot.
    Only active rows of this parent can donate, never a rewound or earlier generation.
    """
    uids = [uid for msg in messages if msg.get("role") in ("user", "assistant")
            and isinstance(msg.get("content"), str) and (uid := message_uid_or_none(msg))]
    if not uids:
        return {}
    rows = conn.execute(
        "SELECT message_uid, role, timestamp, display_kind, content FROM messages "
        "WHERE session_id = ? AND active = 1 AND message_uid IN (SELECT value FROM json_each(?)) "
        "AND _compressed_summary = 0 AND tool_calls IS NULL AND content IS NOT NULL",
        (session_id, json.dumps(uids)))
    return {row["message_uid"]: row for row in rows}


def durable_copy(msg: dict[str, Any], originals: dict[str, Any], timestamp: float) -> dict[str, Any]:
    """Override the insert only, never the live model dict or an actual edit."""
    original = originals.get(msg["message_uid"])
    if (original is not None and original["role"] == msg.get("role") and original["timestamp"] == timestamp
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
            f"AND trim(original.content, {_SPACE_SQL}) = {alias}.content))))") + _not_a_restamped_copy_sql(
                alias, plain="" if users_only else f"AND first.tool_calls IS {alias}.tool_calls ", order=order)


def _not_a_restamped_copy_sql(alias: str, *, plain: str, order: str) -> str:
    """SQL twin of :func:`fold_restamped_copy`: a user/assistant row hides behind an earlier display-visible row
    with the same uid AND content when only the timestamp or archival state differ (never two live rows)."""
    return (f" AND NOT ({alias}.role IN ('user', 'assistant') AND {alias}.message_uid IS NOT NULL "
            f"AND {alias}.message_uid != '' AND {alias}._compressed_summary = 0 AND EXISTS ("
            f"SELECT 1 FROM messages AS first "
            f"WHERE first.session_id = {alias}.session_id AND first.message_uid IS NOT NULL "
            f"AND first.message_uid = {alias}.message_uid AND first.role = {alias}.role "
            f"AND first.timestamp IS NOT {alias}.timestamp AND first.content IS {alias}.content "
            f"AND first.display_kind IS {alias}.display_kind AND first._compressed_summary = 0 {plain}"
            f"AND (first.active = 1 OR first.compacted = 1) AND NOT (first.active = 1 AND {alias}.active = 1) "
            f"AND +first.{order} < {alias}.{order} "
            f"AND {_ORIGINAL_VISIBLE_SQL.replace('original.', 'first.')}))")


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


def fold_restamped_copy(row: Any, key: tuple[Any, ...], firsts: dict, earliest: dict) -> tuple[Any, ...]:
    """Read-side heal for a transcript already doubled by a re-stamped compaction copy (#155151).

    A carried copy written with the compaction time instead of its original's lands in its own display
    key. It folds onto the first row with the same ``message_uid`` AND the same content (role, content,
    tool call fields): only the timestamp or the archival state differ. Two live rows never fold, and a
    same-uid row with different content keeps its own key, so a new writer duplicate stays visible.
    Tool rows keep their own rule. Nothing is deleted: this only picks the display key. *earliest*
    records the earliest timestamp of each folded key."""
    uid = row["message_uid"]
    if not uid or row["role"] == "tool" or len(key) != 6:
        return key
    first = firsts.setdefault((uid, *key[:2], *key[3:]), (key, row["active"]))
    folded = first[0] if not (first[1] and row["active"]) else key
    if folded != key:
        stamps = [ts for ts in (earliest.get(folded, folded[2]), key[2]) if ts is not None]
        earliest[folded] = min(stamps) if stamps else None
    return folded


def with_earliest_timestamp(row: Any, key: tuple[Any, ...], earliest: dict) -> Any:
    """*row* as displayed for *key*: a healed fold shows its message's earliest timestamp."""
    ts = earliest.get(key)
    if ts is None or ts == row["timestamp"]:
        return row
    shown = dict(row)
    shown["timestamp"] = ts
    return shown
