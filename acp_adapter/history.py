"""Persisted transcript -> the ACP session updates that replay it to an editor."""

from __future__ import annotations

import json
import uuid
from typing import Any

import acp
from acp.schema import AgentMessageChunk, TextContentBlock, UserMessageChunk

from acp_adapter.events import _build_plan_update_from_todo_result
from acp_adapter.tools import MAX_IMAGE_BYTES, add_result_images, build_tool_complete, build_tool_start, coerce_tool_args
from agent.compaction.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, ContextCompressor
from agent.turn_failure_copy import (
    CONTENT_REFUSED_DISPLAY_KIND, CONTENT_REFUSED_METADATA_KEY, CONTENT_REFUSED_NOTICE)
from session_rules.turns import _may_carry_paraphrased_handoff


def _flatten_history_text(value: Any) -> str:
    """Persisted content/reasoning (str, or list of ``{"text"}`` / ``{"type": "text", "content"}``
    parts) -> one stripped string; whitespace-only collapses to ``""`` ("nothing to emit")."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
                elif item.get("type") == "text" and isinstance(item.get("content"), str):
                    parts.append(item["content"])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(part.strip() for part in parts if part and part.strip()).strip()
    return ""


def _history_reasoning_text(message: dict[str, Any]) -> str:
    """First non-empty of ``reasoning_content`` and ``reasoning`` — both live keys, for
    different transports (not old-vs-new)."""
    for key in ("reasoning_content", "reasoning"):
        text = _flatten_history_text(message.get(key))
        if text:
            return text
    return ""


def _history_summary_meta(message: dict[str, Any], text: str) -> dict[str, Any] | None:
    """``_meta`` for a replayed compaction summary, else None.

    Summaries persist as ordinary messages, standalone (either role) or merged into the first
    preserved tail message. Two keys so clients can't hide real content: ``compactionSummary``
    (whole chunk; safe to collapse) vs ``containsCompactionSummary`` (real content + summary).
    Uses the in-process flag, falling back to content classification for DB-reloaded sessions."""
    kind = ContextCompressor.classify_summary_content(text, paraphrased=_may_carry_paraphrased_handoff(message))
    if kind is None and message.get(COMPRESSED_SUMMARY_METADATA_KEY):
        # Flagged but unclassified (prefix drift): the flag only marks summaries -> standalone.
        kind = "standalone"
    if kind == "standalone":
        return {"hermes": {"compactionSummary": True}}
    if kind == "merged":
        return {"hermes": {"containsCompactionSummary": True}}
    return None


# role -> (chunk class, session_update tag) for history replay.
_HISTORY_CHUNK_TYPES = {
    "user": (UserMessageChunk, "user_message_chunk"), "assistant": (AgentMessageChunk, "agent_message_chunk")
}


def _history_tool_call_name_args(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Extract function name/arguments from an OpenAI-style tool_call."""
    function = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
    name = str(function.get("name") or tool_call.get("name") or "unknown_tool")
    raw_args = function.get("arguments") or tool_call.get("arguments") or tool_call.get("args") or {}
    return name, coerce_tool_args(raw_args)


def _history_message_chunk(
    role: str, message: dict[str, Any], message_id: str,
) -> UserMessageChunk | AgentMessageChunk | None:
    text = _flatten_history_text(message.get("content"))
    if not text:
        return None
    cls, session_update = _HISTORY_CHUNK_TYPES[role]
    return cls(
        session_update=session_update, content=TextContentBlock(type="text", text=text),
        field_meta=_history_summary_meta(message, text), message_id=message_id,
    )


def _content_refused_notice(message: dict[str, Any]) -> str | None:
    """The stored refusal notice when *message* is a retained ``content_refused`` display row, else
    ``None``. The row keeps the user's own refused ask VISIBLE but is gone from the MODEL context
    (``active = 0``), so the active-only model history never carries it — only the display projection
    does. Falls back to the shared notice when the row predates a stored one."""
    if message.get("display_kind") != CONTENT_REFUSED_DISPLAY_KIND:
        return None
    meta = message.get("display_metadata")
    if isinstance(meta, str):
        try:
            meta = json.loads(meta)
        except (ValueError, TypeError):
            meta = None
    entry = meta.get(CONTENT_REFUSED_METADATA_KEY) if isinstance(meta, dict) else None
    notice = entry.get("notice") if isinstance(entry, dict) else None
    return notice if isinstance(notice, str) and notice.strip() else CONTENT_REFUSED_NOTICE


def _user_history_updates(message: dict[str, Any]):
    """Replay a persisted user row. A retained ``content_refused`` row keeps the user's ask visible
    (tagged ``hermes.contentRefused`` so a client can grey it) and is followed by the refusal notice
    as an agent message. ``GatewayACPAgent._resume`` passes unarchived rows only, and a refused turn's row
    is archived, so a reopened editor does not get it today. A plain user row replays unchanged."""
    notice = _content_refused_notice(message)
    if notice is not None:
        if (text := _flatten_history_text(message.get("content"))):
            yield UserMessageChunk(
                session_update="user_message_chunk",
                content=TextContentBlock(type="text", text=text),
                field_meta={"hermes": {"contentRefused": True}}, message_id=str(uuid.uuid4()),
            )
        update = acp.update_agent_message_text(notice)
        update.message_id = str(uuid.uuid4())
        yield update
        return
    if (chunk := _history_message_chunk("user", message, str(uuid.uuid4()))) is not None:
        yield chunk


_MAX_REPLAYED_IMAGE_BYTES = MAX_IMAGE_BYTES * 4


def _history_replay_updates(history: list[dict[str, Any]]) -> list[Any]:
    """``_transcript_updates`` with the pictures of its tool results, newest first while the budget lasts."""
    results: list[tuple[Any, str, str | None]] = []
    updates = list(_transcript_updates(history, results))
    budget = _MAX_REPLAYED_IMAGE_BYTES
    for complete in reversed(results):
        budget = add_result_images(*complete, budget=budget)
    return updates


def _transcript_updates(history: list[dict[str, Any]], results: list[tuple[Any, str, str | None]]):
    """Yield ACP session updates that reconstruct a persisted transcript, in order: user/assistant
    text (with compaction ``_meta``), assistant thoughts, and tool-call start/complete pairs
    (``todo`` results also re-emit the plan). Each completed call is noted in *results*.

    Every replayed user/assistant row carries its own ``messageId`` (thought and text of one
    assistant row share it, as the live ``AssistantMessageIdAllocator`` does), so a client never
    merges two adjacent stored messages into one bubble on reload."""
    active_tool_calls: dict[str, tuple[str, dict[str, Any]]] = {}
    for message in history:
        role = str(message.get("role") or "")
        if role == "user":
            yield from _user_history_updates(message)
        elif role == "assistant":
            message_id = str(uuid.uuid4())
            thought = _history_reasoning_text(message)
            if thought:
                update = acp.update_agent_thought_text(thought)
                update.message_id = message_id
                yield update
            if (chunk := _history_message_chunk(role, message, message_id)) is not None:
                yield chunk
            tool_calls = message.get("tool_calls")
            for tool_call in tool_calls if isinstance(tool_calls, list) else ():
                if not isinstance(tool_call, dict):
                    continue
                tool_call_id = str(
                    tool_call.get("id") or tool_call.get("call_id") or tool_call.get("tool_call_id") or ""
                ).strip()
                if not tool_call_id:
                    continue
                tool_name, args = _history_tool_call_name_args(tool_call)
                active_tool_calls[tool_call_id] = (tool_name, args)
                yield build_tool_start(tool_call_id, tool_name, args)
        elif role == "tool":
            tool_call_id = str(message.get("tool_call_id") or "").strip()
            tool_name = str(message.get("tool_name") or "").strip()
            function_args: dict[str, Any] | None = None
            if tool_call_id in active_tool_calls:
                tool_name, function_args = active_tool_calls.pop(tool_call_id)
            if not tool_call_id or not tool_name:
                continue
            result = message.get("content")
            result_text = result if isinstance(result, str) else None
            complete = build_tool_complete(tool_call_id, tool_name, result=result_text, function_args=function_args)
            # The row names the tool that ran; the call may name the ``tool_call`` wrapper.
            results.append((complete, str(message.get("tool_name") or tool_name), result_text))
            yield complete
            if tool_name == "todo":
                plan_update = _build_plan_update_from_todo_result(result_text)
                if plan_update is not None:
                    yield plan_update
