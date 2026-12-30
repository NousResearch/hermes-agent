"""Assembled log rows as the contract's records: ``TranscriptRow``, ``MessageRecord`` and the replay dict
(``ConversationMessage.as_openai_message`` shape) the legacy store loads."""

from __future__ import annotations

import json
import logging
from typing import Any, Mapping, Optional, Sequence

from persistence import MessageId, SessionId
from persistence.conversation.messages import ConversationMessage, MessageRecord, TranscriptRow
from session_rules.turns import (
    _loaded_view_content, index_tool_call_uids, repair_message_sequence, resolve_tool_call_uid,
)

from ._messages_rows import Row

__all__ = ["conversation", "message_record", "openai_messages", "transcript_row"]

logger = logging.getLogger("hermes_state")


def _json(text: Optional[str], fallback: Any) -> Any:
    if not text:
        return fallback
    try:
        return json.loads(text)
    except ValueError:
        return fallback


def _tool_calls(row: Row) -> Optional[list]:
    return row.take_tool_calls()


def transcript_row(row: Row, *, content: Any = None, truncated: bool = False) -> TranscriptRow:
    """``row`` as the store serves it; ``content`` (with ``truncated``) replaces a previewed body."""
    cells = row.cells
    body = cells["content"] if not truncated else content
    return TranscriptRow(
        id=MessageId(row.id), session_id=SessionId(row.session_id), role=cells["role"], content=body,
        timestamp=float(cells["timestamp"]), visibility=row.visibility, tool_call_id=cells.get("tool_call_id"),
        tool_calls=_tool_calls(row), tool_name=cells.get("tool_name"),
        effect_disposition=cells.get("effect_disposition"), token_count=cells.get("token_count"),
        finish_reason=cells.get("finish_reason"), reasoning=cells.get("reasoning"),
        reasoning_content=cells.get("reasoning_content"), reasoning_details=cells.get("reasoning_details"),
        codex_reasoning_items=cells.get("codex_reasoning_items"),
        codex_message_items=cells.get("codex_message_items"), platform_message_id=cells.get("platform_message_id"),
        observed=bool(cells.get("observed")), compressed_summary=bool(cells.get("_compressed_summary")),
        api_content=cells.get("api_content"), display_kind=cells.get("display_kind"),
        display_metadata=row.display_metadata(), message_uid=cells.get("message_uid"),
        absorbed_message_uids=cells.get("absorbed_message_uids"), tool_call_uids=cells.get("tool_call_uids"),
        tool_call_uid=cells.get("tool_call_uid"), content_truncated=truncated,
        content_bytes=row.content_bytes if truncated else None, content_chars=row.content_chars if truncated else None,
    )


def message_record(row: Row) -> MessageRecord:
    cells = row.cells
    return MessageRecord(
        id=MessageId(row.id), role=cells["role"], content=cells["content"], timestamp=float(cells["timestamp"]),
        tool_calls=tuple(_tool_calls(row) or ()), tool_name=cells.get("tool_name"),
        tool_call_id=cells.get("tool_call_id"), display_kind=cells.get("display_kind"),
        compressed_summary=bool(cells.get("_compressed_summary")), visibility=row.visibility,
        api_content=cells.get("api_content"), display_metadata=row.display_metadata(),
        platform_message_id=cells.get("platform_message_id"), observed=bool(cells.get("observed")),
        effect_disposition=cells.get("effect_disposition"), finish_reason=cells.get("finish_reason"),
        reasoning=cells.get("reasoning"), reasoning_content=cells.get("reasoning_content"),
        reasoning_details=_json(cells.get("reasoning_details"), None),
        codex_reasoning_items=_json(cells.get("codex_reasoning_items"), None),
        codex_message_items=_json(cells.get("codex_message_items"), None), message_uid=cells.get("message_uid"),
    )


def _openai_reasoning(cells: Mapping[str, Any], msg: dict[str, Any]) -> None:
    """An assistant row's finish reason, reasoning and provider items onto its replay dict ``msg``."""
    get = cells.get
    for col in ("finish_reason", "reasoning"):
        value = get(col)
        if value:
            msg[col] = value
    value = get("reasoning_content")
    if value is not None:
        msg["reasoning_content"] = value
    for col in ("reasoning_details", "codex_reasoning_items", "codex_message_items"):
        value = get(col)
        if value:
            msg[col] = _json(value, None)


def _openai(row: Row, *, include_row_id: bool, snapshot: bool, summary_marker: bool) -> dict[str, Any]:
    cells = row.cells
    get = cells.get
    role = cells["role"]
    msg: dict[str, Any] = {"role": role, "content": _loaded_view_content(role, cells["content"]),
                           "_db_persisted": True}
    if snapshot:
        msg["_db_row_snapshot"] = row.snapshot
    if include_row_id:
        msg["_row_id"] = row.id
    value = get("message_uid")
    if value:
        msg["message_uid"] = value
    value = get("tool_call_uids")
    if value:
        call_uids = _json(value, None)
        if isinstance(call_uids, dict) and call_uids:
            msg["_tool_call_uids"] = call_uids
    value = get("tool_call_uid")
    if value:
        msg["_tool_call_uid"] = value
    value = get("absorbed_message_uids")
    if value:
        absorbed = _json(value, None)
        if isinstance(absorbed, list) and absorbed:
            msg["_absorbed_message_uids"] = [u for u in absorbed if isinstance(u, str) and u]
    for col in ("api_content", "display_kind"):
        value = get(col)
        if value:
            msg[col] = value
    meta = row.display_metadata() if (row.reactions or get("display_metadata") is not None) else None
    if meta is not None:
        msg["display_metadata"] = meta
        if meta.get("data_use"):
            msg["data_use"] = list(meta["data_use"])
    if summary_marker and get("_compressed_summary"):
        msg["_compressed_summary"] = True
    for col in ("timestamp", "tool_call_id", "tool_name", "effect_disposition"):
        value = get(col)
        if value:
            msg[col] = value
    calls = row.take_tool_calls()
    if calls:
        msg["tool_calls"] = calls
    value = get("platform_message_id")
    if value:
        msg["message_id"] = value
    if get("observed"):
        msg["observed"] = True
    if role == "assistant":
        _openai_reasoning(cells, msg)
    return msg


def openai_messages(rows: Sequence[Row], *, session_id: str, include_row_ids: bool = False,
                    repair_alternation: bool = False, snapshot: bool = False,
                    summary_markers: bool = False) -> list[dict[str, Any]]:
    """The replay dicts of ``rows`` (in order), a result without a stored uid paired with the call before it; the
    role-alternation repair runs on the list when asked (the stored rows never change)."""
    out: list[dict[str, Any]] = []
    index: dict[str, Any] = {}
    owners: list[tuple[dict[str, Any], bool]] = []      # (assistant, continues a run of tool-calling assistants)
    in_run = False
    for row in rows:
        msg = _openai(row, include_row_id=include_row_ids, snapshot=snapshot, summary_marker=summary_markers)
        if msg["role"] == "assistant":
            if msg.get("tool_calls"):
                owners.append((msg, in_run))
                in_run = True
        elif msg["role"] == "user":
            index.clear()
            owners.clear()
            in_run = False
        else:
            in_run = False
            if msg["role"] == "tool" and "_tool_call_uid" not in msg and msg.get("tool_call_id"):
                for owner, contiguous in owners:
                    index_tool_call_uids(index, owner, extend=contiguous)
                owners.clear()
                uid = resolve_tool_call_uid(index, msg["tool_call_id"], tool_name=msg.get("tool_name"))
                if uid:
                    msg["_tool_call_uid"] = uid
        out.append(msg)
    if repair_alternation and out:
        repaired = repair_message_sequence(None, out, store_read=True)
        if repaired:
            logger.info("Repaired %d message-alternation violation(s) while restoring session %s", repaired,
                        session_id)
    return out


def conversation(messages: Sequence[dict[str, Any]]) -> tuple[ConversationMessage, ...]:
    return tuple(ConversationMessage.from_openai_message(m) for m in messages)
