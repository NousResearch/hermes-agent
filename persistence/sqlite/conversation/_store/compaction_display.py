"""Display reads paint a compacted tool result once, as its archived original."""


from __future__ import annotations
from typing import Any, Iterable
from session_rules.turns import _STEER_MARKER_LEAD, MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND
from persistence.sqlite._schema_ddl import _sql_json_extract


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")


def display_copy_order_sql(alias: str) -> str:
    """ORDER BY that puts the row shown for a display slot first among its *alias* rows: the live copy, then
    the newest. A steer row whose content holds the turn's prompt (its words are only in the ``api_content``
    sidecar) comes after every other row: one stored before its sidecar was keyed shares the prompt's slot and
    never stands for it. The marker's lead is ASCII, so it reads the same in a JSON-encoded parts list."""
    return (f"CASE WHEN {alias}.display_kind = '{STEER_DISPLAY_KIND}' "
            f"THEN instr(COALESCE({alias}.content, ''), '{_STEER_MARKER_LEAD}') = 0 ELSE 0 END, "
            f"{alias}.active DESC, {alias}.id DESC")


def not_a_later_tool_copy_sql(alias: str) -> str:
    """Filter that drops *alias* rows that are a later copy of an archived tool result."""
    return (f" AND NOT ({alias}.role = 'tool' AND {alias}.message_uid IS NOT NULL AND EXISTS ("
            f"SELECT 1 FROM messages AS original WHERE original.session_id = {alias}.session_id "
            f"AND original.timestamp = {alias}.timestamp AND original.message_uid = {alias}.message_uid "
            "AND original.role = 'tool' AND original.active = 0 AND original.compacted = 1 "
            f"AND +original.display_order < {alias}.display_order AND {_ORIGINAL_VISIBLE_SQL}))")


def later_tool_copy_ids(db: Any, rows: Iterable[Any]) -> set[int]:
    """Python twin of :func:`not_a_later_tool_copy_sql` over display-set *rows*: the ids it skips.
    Empty when the rows carry no slot (``display_order``) or archive flag (``compacted``).

    Over a lineage read it also skips a tool result a rotation carried into a later segment: the closed
    parent keeps its original live (a rotation ends the parent, it does not compact it), while the child's
    copy is often a pruned stub with other content and so another display key. Shown, the stub paints a
    second time, ordered by the child row's id: after the turn's final answer. The SQL twin reads one
    session, where no copy from another segment can occur."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    tools = [row for row in rows if row["role"] == "tool"]
    if not tools or "compacted" not in tools[0].keys():
        return set()
    candidates = [row for row in tools if row["active"] or row["compacted"]]
    if not candidates or "display_order" not in candidates[0].keys():
        return set()

    def owner(row):
        return row["session_id"], row["message_uid"], row["timestamp"]

    first_slot: dict[Any, int] = {}
    for row in candidates:
        slot = row["display_order"]
        if row["message_uid"] and slot is not None and not row["active"] and not _is_model_only_row(db, row):
            first_slot[owner(row)] = min(first_slot.get(owner(row), slot), slot)
    in_session = {row["id"] for row in candidates if row["message_uid"] and row["display_order"] is not None
                  and first_slot.get(owner(row), row["display_order"]) < row["display_order"]}
    return in_session | _carried_tool_copy_ids(db, candidates)


def _carried_tool_copy_ids(db: Any, candidates: list[Any]) -> set[int]:
    """Tool results a rotation carried into a later lineage segment and rewrote there, next to their original.

    A copy is the same call's result (``message_uid`` and ``tool_call_id``) in another session than the first
    displayable row holding them; rows come in id order, so that first row is the earliest segment's. It is
    skipped only when it differs from that original (a pruned stub, a re-stamped timestamp): an identical copy
    already shares the original's display key and folds as before, keeping the row it is shown under."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    originals: dict[tuple[Any, Any], Any] = {}
    for row in candidates:
        if row["message_uid"] and not _is_model_only_row(db, row):
            originals.setdefault((row["message_uid"], row["tool_call_id"]), row)
    carried: set[int] = set()
    for row in candidates:
        original = originals.get((row["message_uid"], row["tool_call_id"])) if row["message_uid"] else None
        if original is not None and original["session_id"] != row["session_id"] and (
                original["content"], original["timestamp"]) != (row["content"], row["timestamp"]):
            carried.add(row["id"])
    return carried
