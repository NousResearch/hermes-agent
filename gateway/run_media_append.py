"""Auto-append of producer-tool media to gateway replies (facade: ``gateway/run.py``).

A producer tool's artifact reaches the chat only as a ``MEDIA:<path>`` tag in the final reply. When the
model omits it, ``_collect_auto_append_media_tags`` adds it back from this turn's tool results, and
``_collect_history_media_paths`` lists what earlier turns already delivered so a rescan after
compression never re-sends it (#46627). Both read ``_JSON_MEDIA_TOOL_PATH_FIELDS``, so a JSON-payload
producer added there is appended and deduped alike. The stored answer never gets the tag:
``omitted_media_by_answer`` finds it again for the history projections.
"""

from __future__ import annotations

import json
import re
from typing import Any, Optional

from agent.turn_failure_copy import untyped_failed_turn_display_kind
from gateway.media_repair import tool_name_by_call_id as _tool_name_by_call_id
from session_rules.turns import STEER_DISPLAY_KIND, project_compaction_message_for_display, user_row_provenance

# JSON-payload producers: tool name -> path fields in priority order (``{"success": true, "image": "/abs.png"}``).
# A remote URL in a field fails ``_TOOL_MEDIA_RE`` and still needs the model to restate it.
_JSON_MEDIA_TOOL_PATH_FIELDS: dict[str, tuple[str, ...]] = {
    "image_generate": ("host_image", "image", "agent_visible_image"),
    "video_generate": ("video",),
}

# Tool output may hold literal MEDIA: examples (docs, logs); only deliberate media producers may auto-append.
_AUTO_APPEND_MEDIA_TOOL_NAMES = {"text_to_speech", "text_to_speech_tool", *_JSON_MEDIA_TOOL_PATH_FIELDS}

_ABS_PATH_PREFIX = r'(?:[A-Za-z]:[/\\]|/|~\/)'
_MEDIA_EXTENSION = (r'\.(?:png|jpe?g|gif|webp|'
                    r'mp4|mov|avi|mkv|webm|ogg|opus|mp3|wav|m4a|'
                    r'flac|epub|pdf|zip|rar|7z|docx?|xlsx?|pptx?|'
                    r'txt|csv|apk|ipa)')
# Extension-anchored MEDIA: matcher (mirrors the dispatch site); a bare ``MEDIA:`` in prose never auto-appends.
# Tags in one JSON string are separated by an escaped newline.
_TOOL_MEDIA_RE = re.compile(r'MEDIA:(' + _ABS_PATH_PREFIX + r'(?:(?!\\nMEDIA:)\S)+' + _MEDIA_EXTENSION + ')', re.IGNORECASE)
# A JSON path field is already delimited, so spaces are legal there (a HERMES_HOME under "/Users/Jane Doe").
_JSON_MEDIA_PATH_RE = re.compile(_ABS_PATH_PREFIX + r'.+' + _MEDIA_EXTENSION, re.IGNORECASE)


def _json_payload_media_paths(tool_name: Optional[str], content: str) -> list[str]:
    """Non-empty path fields, in priority order, of a successful JSON-payload producer result."""
    fields = _JSON_MEDIA_TOOL_PATH_FIELDS.get(tool_name or "")
    if not fields:
        return []
    try:
        payload = json.loads(content)
    except ValueError:
        return []
    if not (isinstance(payload, dict) and payload.get("success")):
        return []
    return [path for path in (payload.get(field) for field in fields) if isinstance(path, str) and path]


def _collect_auto_append_media_tags(
    messages: list[dict[str, Any]], history_offset: int = 0,
    history_media_paths: Optional[set] = None) -> tuple[list[str], bool]:
    """Collect real media tags from current-turn producer-tool results only.

    Producer allowlist: docs/logs/search results contain example MEDIA: strings that must never become
    attachments. If mid-run compression shrank the list below the history length the slice is
    untrustworthy, so scan every message (dedup via history_media_paths).

    1. Producer-tool allowlist: only tools that intentionally emit deliverable artifacts (TTS) are eligible.
    (Fixes the original report behind #16721.) 2. Current-turn isolation: only messages produced this turn
    are scanned, so a tool result from an earlier turn (still present in the full message list) cannot leak
    onto a later text-only reply (#34608).
    When that happens the slice boundary is no longer trustworthy, so fall back to scanning every message
    and rely on ``history_media_paths`` for dedup, preserving the compression-safe behaviour of #160. The
    producer-tool allowlist still applies on the fallback path.
    """
    history_media_paths = history_media_paths or set()
    new_messages = (messages[history_offset:]
                    if history_offset and len(messages) >= history_offset else messages)

    tool_name_by_call_id = _tool_name_by_call_id(new_messages)

    media_tags: list[str] = []
    has_voice_directive = False
    for msg in new_messages:
        if msg.get("role") not in ("tool", "function"):
            continue
        call_id = str(msg.get("tool_call_id") or msg.get("call_id") or "")
        tool_name = tool_name_by_call_id.get(call_id)
        if tool_name not in _AUTO_APPEND_MEDIA_TOOL_NAMES:
            continue
        content = str(msg.get("content") or "")
        # JSON-payload producers deliver only a successful result's path field. Their text also echoes the
        # prompt, so a "MEDIA:" there (even on a failed call) can neither hide nor forge an attachment.
        if tool_name in _JSON_MEDIA_TOOL_PATH_FIELDS:
            path = next((path for path in _json_payload_media_paths(tool_name, content)
                         if _JSON_MEDIA_PATH_RE.fullmatch(path) and path not in history_media_paths), "")
            if path:
                media_tags.append(f"MEDIA:{path}")
            continue
        if "MEDIA:" not in content:
            continue
        for match in _TOOL_MEDIA_RE.finditer(content):
            path = match.group(1).strip().rstrip('",}')
            if path and path not in history_media_paths:
                media_tags.append(f"MEDIA:{path}")
        if "[[audio_as_voice]]" in content:
            has_voice_directive = True

    return media_tags, has_voice_directive


def _collect_history_media_paths(agent_history: list[dict[str, Any]]) -> set:
    """Dedup set of media paths already delivered (JSON-payload and assistant-message shapes alike).

    Missing the JSON-payload shape caused #46627; missing the assistant-message shape caused repeated
    delivery when the model echoed a previous MEDIA tag.
    """
    paths: set = set()
    tool_name_by_call_id = _tool_name_by_call_id(agent_history)

    def _add_text_media_paths(content: str) -> None:
        for match in _TOOL_MEDIA_RE.finditer(content):
            path = match.group(1).strip().rstrip('",}')
            if path:
                paths.add(path)
        from gateway.platforms.base import BasePlatformAdapter  # 0.2 s of adapters a TUI process never needs
        # The regex misses quoted/spaced paths extract_media accepts; use the same extractor to dedup.
        media_files, _ = BasePlatformAdapter.extract_media(content)
        paths.update(path for path, _is_voice in media_files)

    for msg in agent_history:
        role = msg.get("role")
        if role not in ("assistant", "tool", "function"):
            continue
        content = str(msg.get("content", "") or "")
        if role != "assistant":
            tool_name = tool_name_by_call_id.get(str(msg.get("tool_call_id") or msg.get("call_id") or ""))
            if tool_name in _JSON_MEDIA_TOOL_PATH_FIELDS:
                # Same structured-only rule as delivery: an echoed prompt path was never sent.
                paths.update(_json_payload_media_paths(tool_name, content)[:1])
                continue
        if "MEDIA:" in content:
            _add_text_media_paths(content)
    return paths


def omitted_media_by_answer(rows: list[Any]) -> dict[int, str]:
    """``MEDIA:`` lines the live reply had and its stored answer lacks, by the answer's index in *rows*.

    Turns are collected one by one: providers reuse call ids, and a clip must not reach another turn's answer.
    """
    if not any(_calls_media_producer(row) for row in rows):
        return {}
    omitted: dict[int, str] = {}
    delivered: set = set()
    turn: list[dict[str, Any]] = []
    answer: Optional[int] = None

    def close_turn() -> None:
        if answer is not None and "MEDIA:" not in _display_text(rows[answer]):
            tags, _ = _collect_auto_append_media_tags(turn, history_media_paths=delivered)
            if tags:
                omitted[answer] = "\n" + "\n".join(dict.fromkeys(tags))
        delivered.update(_collect_history_media_paths(turn))

    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        role = row.get("role")
        if role == "user" and (answer is not None or not _continues_turn(row)):
            close_turn()
            turn, answer = [], None
        elif role in ("tool", "function") or row.get("tool_calls"):
            answer = None
        elif role == "assistant" and _is_visible_answer(row):
            answer = index
        turn.append(row)
    close_turn()
    return omitted


def _calls_media_producer(row: Any) -> bool:
    return (isinstance(row, dict) and bool(row.get("tool_calls"))
            and not _AUTO_APPEND_MEDIA_TOOL_NAMES.isdisjoint(_tool_name_by_call_id([row]).values()))


def _continues_turn(row: dict[str, Any]) -> bool:
    """A steer or a loop re-prompt; what follows a compaction summary may belong to a later turn."""
    if kind := row.get("display_kind"):
        return kind == STEER_DISPLAY_KIND
    provenance = user_row_provenance(row)
    return provenance.is_synthetic and not provenance.is_summary


def _is_visible_answer(row: dict[str, Any]) -> bool:
    return bool(_display_text(row).strip() and not row.get("display_kind")
                and not untyped_failed_turn_display_kind("assistant", row.get("content"))
                and project_compaction_message_for_display(row) is not None)


def _display_text(row: dict[str, Any]) -> str:
    text = row.get("display_content", row.get("content"))
    return text if isinstance(text, str) else ""
