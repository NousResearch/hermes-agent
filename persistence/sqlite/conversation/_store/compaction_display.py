"""Display reads paint a compacted tool result once, as its archived original."""


from __future__ import annotations
from typing import Any, Iterable
from session_rules.turns import _STEER_MARKER_LEAD, MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND
from persistence.sqlite._schema_ddl import _sql_json_extract


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")


def display_copy_order_sql(alias: str) -> str:
    """ORDER BY that puts the row shown for a display slot first among its *alias* rows: a copy carrying
    visible content, then the live copy, then the newest. A blank copy (``''``/``'[]'`` after trimming,
    the encoded shapes an empty content takes) never stands for a prose-bearing original sharing its
    slot (#166351). A steer row whose content holds the turn's prompt (its words are only in the ``api_content``
    sidecar) comes after every other row: one stored before its sidecar was keyed shares the prompt's slot and
    never stands for it. The marker's lead is ASCII, so it reads the same in a JSON-encoded parts list."""
    return (f"CASE WHEN {alias}.display_kind = '{STEER_DISPLAY_KIND}' "
            f"THEN instr(COALESCE({alias}.content, ''), '{_STEER_MARKER_LEAD}') = 0 ELSE 0 END, "
            f"CASE WHEN TRIM(COALESCE({alias}.content, '')) IN ('', '[]') THEN 1 ELSE 0 END, "
            f"{alias}.active DESC, {alias}.id DESC")


def not_a_later_tool_copy_sql(alias: str) -> str:
    """Filter that drops *alias* rows that are a later copy of an archived tool result."""
    return (f" AND NOT ({alias}.role = 'tool' AND {alias}.message_uid IS NOT NULL AND EXISTS ("
            f"SELECT 1 FROM messages AS original WHERE original.session_id = {alias}.session_id "
            f"AND original.timestamp = {alias}.timestamp AND original.message_uid = {alias}.message_uid "
            "AND original.role = 'tool' AND original.active = 0 AND original.compacted = 1 "
            f"AND +original.display_order < {alias}.display_order AND {_ORIGINAL_VISIBLE_SQL}))")


def later_tool_copy_ids(db: Any, rows: Iterable[Any]) -> set[int]:
    """Python twin of :func:`not_a_later_tool_copy_sql` over display-set *rows*: the ids it skips, across the
    whole compression lineage. A tool result shows once, as its first copy: an archived original stands for
    every later copy, and a live one for a rewritten copy. A rotation carries a kept tool result into the child
    under the original's ``message_uid`` and timestamp, the lean tail rewritten to a stub (#168423), while the
    parent keeps the original live; identical copies need no rule here, they share a display key.
    Empty when the rows carry no slot (``display_order``) or archive flag (``compacted``)."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    tools = [row for row in rows if row["role"] == "tool"]
    if not tools or "compacted" not in tools[0].keys():
        return set()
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
