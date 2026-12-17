"""Display reads paint a compacted tool result, or a redacted replay copy, once, as its archived original."""


from __future__ import annotations
from typing import Any, Iterable
from session_rules.turns import _STEER_MARKER_LEAD, MODEL_ONLY_DISPLAY_METADATA_KEY, STEER_DISPLAY_KIND
from persistence.sqlite._schema_ddl import _sql_json_extract


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")
# ``NewMessage.from_live`` stores it when a row rewritten by a replay redaction (an expired high-risk
# confirmation) is persisted: the durable proof that the row is a copy of the message its ``message_uid`` names.
_REDACTION_REVISION_KEY = "redaction_revision"


def display_copy_order_sql(alias: str) -> str:
    """ORDER BY that puts the row shown for a display slot first among its *alias* rows: the live copy, then
    the newest. A steer row whose content holds the turn's prompt (its words are only in the ``api_content``
    sidecar) comes after every other row: one stored before its sidecar was keyed shares the prompt's slot and
    never stands for it. The marker's lead is ASCII, so it reads the same in a JSON-encoded parts list."""
    return (f"CASE WHEN {alias}.display_kind = '{STEER_DISPLAY_KIND}' "
            f"THEN instr(COALESCE({alias}.content, ''), '{_STEER_MARKER_LEAD}') = 0 ELSE 0 END, "
            f"{alias}.active DESC, {alias}.id DESC")


def not_a_later_tool_copy_sql(alias: str) -> str:
    """Filter that drops *alias* rows that are a later copy of an archived original of the same role: a tool
    result, or a row a replay redaction rewrote (``display_metadata.redaction_revision``)."""
    revision = _sql_json_extract(f"{alias}.display_metadata", "$." + _REDACTION_REVISION_KEY)
    return (f" AND NOT (({alias}.role = 'tool' OR ({alias}.display_metadata IS NOT NULL"
            f" AND COALESCE({revision}, 0) > 0)) AND {alias}.message_uid IS NOT NULL AND EXISTS ("
            f"SELECT 1 FROM messages AS original WHERE original.session_id = {alias}.session_id "
            f"AND original.timestamp = {alias}.timestamp AND original.message_uid = {alias}.message_uid "
            f"AND original.role = {alias}.role AND original.active = 0 AND original.compacted = 1 "
            f"AND +original.display_order < {alias}.display_order AND {_ORIGINAL_VISIBLE_SQL}))")


def _is_redacted_copy(row: Any) -> bool:
    raw = row["display_metadata"]
    if not raw or _REDACTION_REVISION_KEY not in str(raw):  # cheap gate: most rows carry no metadata
        return False
    from persistence.sqlite.conversation._store.messages import _decode_display_metadata
    revision = (_decode_display_metadata(raw) or {}).get(_REDACTION_REVISION_KEY)
    return isinstance(revision, (int, float)) and not isinstance(revision, bool) and revision > 0


def later_tool_copy_ids(db: Any, rows: Iterable[Any]) -> set[int]:
    """Python twin of :func:`not_a_later_tool_copy_sql` over display-set *rows*: the ids it skips, across the
    whole compression lineage. A tool result shows once, as its first copy: an archived original stands for
    every later copy, and a live one for a rewritten copy. A rotation carries a kept tool result into the child
    under the original's ``message_uid`` and timestamp, the lean tail rewritten to a stub (#168423), while the
    parent keeps the original live; identical copies need no rule here, they share a display key.

    A redacted replay copy follows the same rule: an expired confirmation a compaction persisted is a copy of
    the user's turn, so that turn paints once, as written. Only a tool row or a redacted row is ever skipped.
    Empty when the rows carry no slot (``display_order``) or archive flag (``compacted``)."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    rows = rows if isinstance(rows, list) else list(rows)
    if not rows or "compacted" not in rows[0].keys() or "display_order" not in rows[0].keys():
        return set()

    def owner(row):
        return row["message_uid"], row["timestamp"], row["role"]

    shown = [row for row in rows if (row["active"] or row["compacted"]) and row["message_uid"]]
    copies = [row for row in shown if row["role"] == "tool" or _is_redacted_copy(row)]
    if not copies:
        return set()
    owners = {owner(row) for row in copies}
    first: dict[Any, Any] = {}
    for row in shown:
        slot = row["display_order"]
        if slot is not None and owner(row) in owners and not _is_model_only_row(db, row):
            original = first.get(owner(row))
            if original is None or slot < original["display_order"]:
                first[owner(row)] = row

    def later_copy(row) -> bool:
        original = first.get(owner(row))
        if original is None or row["display_order"] is None or original["display_order"] >= row["display_order"]:
            return False
        return not original["active"] or original["content"] != row["content"]

    return {row["id"] for row in copies if later_copy(row)}
