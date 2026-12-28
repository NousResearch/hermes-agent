"""Auto-append of producer-tool media to gateway replies (facade: ``gateway/run.py``).

A producer tool's artifact reaches the chat only as a ``MEDIA:<path>`` tag in the final reply. When the
model omits it, ``_collect_auto_append_media_tags`` adds it back from this turn's tool results, and
``_collect_history_media_paths`` lists what earlier turns already delivered so a rescan after
compression never re-sends it (#46627). Both read ``_JSON_MEDIA_TOOL_PATH_FIELDS``, so a JSON-payload
producer added there is appended and deduped alike.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, Optional

from gateway.media_repair import tool_name_by_call_id as _tool_name_by_call_id
from gateway.platforms.base import BasePlatformAdapter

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
_TOOL_MEDIA_RE = re.compile(r'MEDIA:(' + _ABS_PATH_PREFIX + r'\S+' + _MEDIA_EXTENSION + ')', re.IGNORECASE)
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
    return set(_history_media_times(agent_history))


def unchanged_history_media_paths(agent_history: list[dict[str, Any]], attached_version: Callable[[str], Optional[int]]) -> set:
    """The paths delivered before the current turn whose file is still the one that was sent: not written since that
    message, or since a reply that attached it by its plain path (``attached_version``: its ``file_version`` then)."""
    return {path for path, sent_at in _history_media_times(_before_current_turn(agent_history)).items()
            if not isinstance(sent_at, (int, float)) or (version := file_version(path)) is None
            or version <= sent_at * 1e9 or version == attached_version(path)}


def _before_current_turn(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drops the current turn (from the last user message on): rows persist as produced, so a text_to_speech
    media_tag would otherwise dedup away its own attachment. Without a user row (unusual store shape) at least
    the trailing reply goes."""
    for role in ("user", "assistant"):
        last = next((i for i in range(len(history) - 1, -1, -1) if history[i].get("role") == role), None)
        if last is not None:
            return history[:last] if role == "user" else history[:last] + history[last + 1:]
    return history


def file_version(path: str) -> Optional[int]:
    """When the file was last written (ns), or None when it cannot be read."""
    try:
        return os.stat(os.path.expanduser(path)).st_mtime_ns
    except (OSError, ValueError):
        return None


def _history_media_times(agent_history: list[dict[str, Any]]) -> dict[str, Any]:
    """Each delivered media path with the timestamp of the last message that delivered it (None when unrecorded)."""
    paths: dict[str, Any] = {}
    tool_name_by_call_id = _tool_name_by_call_id(agent_history)

    def _add_text_media_paths(content: str, sent_at: Any) -> None:
        for match in _TOOL_MEDIA_RE.finditer(content):
            path = match.group(1).strip().rstrip('",}')
            if path:
                paths[path] = sent_at
        # The regex misses quoted/spaced paths extract_media accepts; use the same extractor to dedup.
        media_files, _ = BasePlatformAdapter.extract_media(content)
        paths.update((path, sent_at) for path, _is_voice in media_files)

    for msg in agent_history:
        role = msg.get("role")
        if role not in ("assistant", "tool", "function"):
            continue
        content = str(msg.get("content", "") or "")
        if role != "assistant":
            tool_name = tool_name_by_call_id.get(str(msg.get("tool_call_id") or msg.get("call_id") or ""))
            if tool_name in _JSON_MEDIA_TOOL_PATH_FIELDS:
                # Same structured-only rule as delivery: an echoed prompt path was never sent.
                paths.update((path, msg.get("timestamp")) for path in _json_payload_media_paths(tool_name, content)[:1])
                continue
        if "MEDIA:" in content:
            _add_text_media_paths(content, msg.get("timestamp"))
    return paths
