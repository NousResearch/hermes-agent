"""Display-copy rules and timestamp carry helpers for compaction generations.

Tool rows paint once as their archived original (``not_a_later_tool_copy_sql`` / ``later_tool_copy_ids``).
Non-tool rows take the opposite rule: an archived ``(active=0, compacted=1)`` copy is suppressed when a
later display-visible copy of the same ``(session_id, role, message_uid)`` exists, preferring the live
row then the newest (never suppressing an ``active=1`` row and never collapsing two ``active=1`` rows).
"""


from __future__ import annotations
from collections.abc import Collection
import json
from typing import Any, Iterable, Optional
from session_rules.turns import (
    _STEER_MARKER_LEAD,
    COMPRESSED_SUMMARY_METADATA_KEY,
    MODEL_ONLY_DISPLAY_METADATA_KEY,
    STEER_DISPLAY_KIND,
    message_uid_or_none,
    restates_inflight_request,
)
from persistence.sqlite._schema_ddl import _sql_json_extract
from persistence.sqlite.conversation._store.messages_sql import _parse_tool_calls, _scrub_surrogates
from persistence.sqlite.conversation._store.rules import coerce_epoch


_ORIGINAL_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('original.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")
_NEWER_VISIBLE_SQL = (
    f"COALESCE({_sql_json_extract('newer.display_metadata', '$.' + MODEL_ONLY_DISPLAY_METADATA_KEY)}, 0) = 0")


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
            f"AND original.message_uid = {alias}.message_uid AND original.tool_call_id IS {alias}.tool_call_id "
            "AND original.role = 'tool' AND original.active = 0 AND original.compacted = 1 "
            f"AND +original.display_order < {alias}.display_order AND {_ORIGINAL_VISIBLE_SQL}))")


def not_a_superseded_archived_copy_sql(alias: str) -> str:
    """Filter that drops archived non-tool *alias* rows (``active = 0 AND compacted = 1``) when a later
    display-visible copy of the same ``(session_id, role, message_uid)`` exists.

    Opposite of :func:`not_a_later_tool_copy_sql`: prefers ``active DESC, id DESC``, never suppresses an
    ``active = 1`` row, and never collapses two distinct ``active = 1`` rows.
    """
    return (f" AND NOT ({alias}.role != 'tool' AND {alias}.active = 0 AND {alias}.compacted = 1 "
            f"AND {alias}.message_uid IS NOT NULL AND {alias}.message_uid <> '' AND EXISTS ("
            f"SELECT 1 FROM messages AS newer WHERE newer.session_id = {alias}.session_id "
            f"AND newer.message_uid = {alias}.message_uid AND newer.role = {alias}.role "
            "AND (newer.active = 1 OR newer.compacted = 1) "
            f"AND (newer.active = 1 OR newer.id > {alias}.id) "
            f"AND {_NEWER_VISIBLE_SQL}))")


def display_copy_filter_sql(alias: str) -> str:
    """Combined SQL display filter for tool and non-tool compaction copies."""
    return not_a_later_tool_copy_sql(alias) + not_a_superseded_archived_copy_sql(alias)


def later_tool_copy_ids(db: Any, rows: Iterable[Any], *, slot_by_id: Optional[dict[int, int]] = None) -> set[int]:
    """Python twin of :func:`not_a_later_tool_copy_sql` over display-set *rows*: the ids it skips.
    Empty when the rows carry no slot (``display_order`` or *slot_by_id*) or archive flag (``compacted``)."""
    from persistence.sqlite.conversation._store.messages import _is_model_only_row
    tools = [row for row in rows if row["role"] == "tool"]
    if not tools or "compacted" not in tools[0].keys():
        return set()
    candidates = [row for row in tools if row["active"] or row["compacted"]]
    if not candidates:
        return set()
    has_order = "display_order" in candidates[0].keys()
    if not has_order and slot_by_id is None:
        return set()
    has_sid = "session_id" in candidates[0].keys()

    def owner(row):
        return (row["session_id"] if has_sid else ""), row["message_uid"], row["tool_call_id"]

    def row_slot(row):
        if has_order and row["display_order"] is not None:
            return row["display_order"]
        return slot_by_id.get(int(row["id"])) if slot_by_id is not None else None

    first_slot: dict[Any, int] = {}
    for row in candidates:
        slot = row_slot(row)
        if row["message_uid"] and slot is not None and not row["active"] and not _is_model_only_row(db, row):
            first_slot[owner(row)] = min(first_slot.get(owner(row), slot), slot)
    return {
        row["id"] for row in candidates
        if row["message_uid"] and (slot := row_slot(row)) is not None
        and first_slot.get(owner(row), slot) < slot
    }


class NonToolUidFolder:
    """Fold non-tool display copies sharing ``(role, message_uid)`` onto one logical slot.

    Within a segment, an archived ``(active=0, compacted=1)`` row folds with a later display-visible
    copy (preferring the live/newest row), while two distinct ``active=1`` rows in the same segment
    never collapse. Across compression segments in a lineage, an earlier segment's row folds with a
    later segment's copy so content/timestamp drift across rotations never paints twice. Rewound
    ``(0, 0)`` rows and tool rows are never folded.
    """

    def __init__(self) -> None:
        self._seen_keys: set[Any] = set()
        self._archived: dict[tuple[str, str], Any] = {}
        self._prior_segment: dict[tuple[str, str], tuple[Any, Any]] = {}
        self._live_in_segment: dict[tuple[tuple[str, str], Any], Any] = {}

    def _resolve_target(
        self, uid_role: tuple[str, str], seg_key: tuple[tuple[str, str], Any], *,
        active: bool, session_id: Any, key: Any,
    ) -> Any:
        prior = self._prior_segment.get(uid_role)
        cross_seg = prior is not None and session_id is not None and prior[1] is not None and prior[1] != session_id
        if active:
            if seg_key in self._live_in_segment:
                return key
            if uid_role in self._archived:
                return self._archived[uid_role]
            return prior[0] if cross_seg else key
        if uid_role in self._archived:
            return self._archived[uid_role]
        if seg_key in self._live_in_segment:
            return self._live_in_segment[seg_key]
        return prior[0] if cross_seg else key

    def fold(
        self, *, role: str, uid: Optional[str], active: bool, compacted: bool, session_id: Any, key: Any,
    ) -> Any:
        if role == "tool" or not uid or (not active and not compacted):
            self._seen_keys.add(key)
            return key
        uid_role = (role, uid)
        seg_key = (uid_role, session_id)
        if key not in self._seen_keys:
            key = self._resolve_target(uid_role, seg_key, active=active, session_id=session_id, key=key)
        self._seen_keys.add(key)
        if active:
            self._live_in_segment.setdefault(seg_key, key)
        else:
            self._archived.setdefault(uid_role, key)
        self._prior_segment.setdefault(uid_role, (key, session_id))
        return key

    def fold_row(self, row: Any, key: Any, *, holder: Any = None, session_id: Any = None) -> Any:
        """Fold a SQLite row or dict when ``compacted`` and ``message_uid`` columns are present."""
        keys = row.keys()
        if "compacted" not in keys or "message_uid" not in keys:
            self._seen_keys.add(key)
            return key
        if holder is not None:
            from persistence.sqlite.conversation._store.messages import _is_model_only_row
            if _is_model_only_row(holder, row):
                return key
        sid = session_id if session_id is not None else (row["session_id"] if "session_id" in keys else None)
        return self.fold(
            role=row["role"], uid=row["message_uid"], active=bool(row["active"]),
            compacted=bool(row["compacted"]), session_id=sid, key=key,
        )


def _allows_timestamp_carry(msg: dict[str, Any], decode_metadata: Any) -> bool:
    """True when *msg* may adopt an active parent donor's timestamp (by ``message_uid`` or content).

    Summary carriers and restated in-flight user requests (#121064) are newly stamped at the
    compaction boundary and must never inherit an older donor's timestamp, even across repeated
    compactions emitting identical restated or summary text.
    """
    if msg.get(COMPRESSED_SUMMARY_METADATA_KEY):
        return False
    meta = msg.get("display_metadata")
    check_msg = {**msg, "display_metadata": decode_metadata(meta)} if isinstance(meta, str) else msg
    return not restates_inflight_request(check_msg)


def _take_donor(queue: Optional[list[tuple[int, Any]]], used: set[int]) -> Optional[Any]:
    while queue:
        row_id, ts = queue.pop(0)
        if row_id not in used:
            used.add(row_id)
            return ts
    return None


def _candidate_content_key(msg: dict[str, Any], encode_content: Any) -> tuple[Any, ...]:
    role = msg.get("role", "unknown")
    tool_calls = _parse_tool_calls(msg.get("tool_calls"))
    tool_name = msg.get("tool_name") or (msg.get("name") if role == "tool" else None)
    return (
        role, encode_content(msg.get("content")), msg.get("tool_call_id"),
        json.dumps(tool_calls) if tool_calls else None, _scrub_surrogates(tool_name),
    )


def carry_parent_timestamps_on_conn(
    conn: Any,
    parent_session_id: str,
    messages: list[dict[str, Any]],
    *,
    exclude_ids: Collection[int] = (),
    max_id: Optional[int] = None,
) -> None:
    """Adopt durable active donor timestamps onto timestamp-less handoff rows.

    Matches active donors of *parent_session_id* by ``(role, message_uid)`` first (preferring a donor
    whose content identity also matches; never for ``_compressed_summary`` or restated in-flight user
    requests, #121064), then by content identity. Each donor row is consumed at most once in id order.
    Rows in *exclude_ids* (unseen concurrent appends about to be cloned) or above *max_id* never
    donate, so an independent concurrent message cannot collide with a bare handoff row.
    Best-effort: on any error the insert keeps publish-time stamps.
    """
    from persistence.sqlite.conversation._store.messages import _decode_display_metadata, _encode_content

    try:
        candidates = [
            i for i, msg in enumerate(messages)
            if isinstance(msg, dict) and coerce_epoch(msg.get("timestamp"), field="message timestamp") is None
        ]
        if not candidates:
            return
        excluded = {int(row_id) for row_id in exclude_ids}
        bound_sql = " AND id <= ?" if max_id is not None else ""
        params: tuple[Any, ...] = (parent_session_id, int(max_id)) if max_id is not None else (parent_session_id,)
        by_uid_content: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
        by_uid: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
        by_content: dict[tuple[Any, ...], list[tuple[int, Any]]] = {}
        for row in conn.execute(
            "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name, message_uid "
            f"FROM messages WHERE session_id = ? AND active = 1{bound_sql} ORDER BY id",
            params,
        ).fetchall():
            rid = int(row["id"])
            if rid in excluded:
                continue
            content_key = (row["role"], row["content"], row["tool_call_id"], row["tool_calls"], row["tool_name"])
            donor = (rid, row["timestamp"])
            by_content.setdefault(content_key, []).append(donor)
            if row["message_uid"]:
                by_uid.setdefault((row["role"], row["message_uid"]), []).append(donor)
                by_uid_content.setdefault((row["message_uid"], *content_key), []).append(donor)
        used: set[int] = set()
        remaining: list[tuple[int, tuple[Any, ...]]] = []
        for i in candidates:
            msg = messages[i]
            if not _allows_timestamp_carry(msg, _decode_display_metadata):
                continue
            content_key = _candidate_content_key(msg, _encode_content)
            uid = message_uid_or_none(msg)
            if uid:
                ts = _take_donor(by_uid_content.get((uid, *content_key)), used)
                if ts is None:
                    ts = _take_donor(by_uid.get((content_key[0], uid)), used)
                if ts is not None:
                    msg["timestamp"] = ts
                    continue
            remaining.append((i, content_key))
        for i, content_key in remaining:
            ts = _take_donor(by_content.get(content_key), used)
            if ts is not None:
                messages[i]["timestamp"] = ts
    except Exception:  # health: allow BLE001 -- a failed carry keeps the publish-time stamps
        return
