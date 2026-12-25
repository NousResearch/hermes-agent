"""Closed transcript row-kind classifier for ``agent/compaction/``.

Delegates to the existing authoritative predicates in ``session_rules.turns`` and
``agent.compaction.conversation_compression_scaffolding`` so compaction callers parse each row's
semantic kind once into a closed ``RowKind`` enum instead of re-checking role/metadata/content
combinations ad hoc.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from agent.compaction.conversation_compression_scaffolding import (
    _message_text,
    is_user_role_scaffolding,
)
from session_rules import turns as _turns


class RowKind(StrEnum):
    """Semantic kind of a single chat transcript row from compaction's perspective."""

    SYSTEM = "system"
    CONTEXT_SUMMARY = "context_summary"
    SYNTHETIC_USER = "synthetic_user"
    BLANK_USER = "blank_user"
    USER_REAL = "user_real"
    ASSISTANT_VISIBLE = "assistant_visible"
    ASSISTANT_TOOL_CALL = "assistant_tool_call"
    ASSISTANT_EMPTY = "assistant_empty"
    TOOL_RESULT = "tool_result"
    OTHER = "other"


def _has_visible_text(content: Any) -> bool:
    if isinstance(content, str):
        return bool(content.strip())
    if isinstance(content, list):
        return any(
            isinstance(part, dict)
            and isinstance(text := (part.get("text") or part.get("content")), str)
            and text.strip()
            for part in content
        )
    return False


def is_real_user_message(message: Any) -> bool:
    """Distinguish genuine inbound human intent from user-role runtime scaffolding.

    Rejects metadata-flagged scaffolding, blank user echoes, and synthetic compression user turns
    (e.g. a compaction summary flipped to ``role="user"`` for provider alternation).
    """
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    if is_user_role_scaffolding(message) or not _message_text(message).strip():
        return False
    return not _turns.is_synthetic_compression_user_turn(message)


def classify_row(message: Any) -> RowKind:
    """Classify a transcript row into a closed ``RowKind``."""
    if not isinstance(message, dict):
        return RowKind.OTHER
    if _turns._is_context_summary_message(message):
        return RowKind.CONTEXT_SUMMARY

    role = message.get("role")
    if role == "system":
        return RowKind.SYSTEM
    if role == "tool":
        return RowKind.TOOL_RESULT
    if role == "user":
        if _turns._is_blank_user_turn(message):
            return RowKind.BLANK_USER
        if is_user_role_scaffolding(message) or _turns.is_synthetic_compression_user_turn(message):
            return RowKind.SYNTHETIC_USER
        return RowKind.USER_REAL if _message_text(message).strip() else RowKind.BLANK_USER
    if role == "assistant":
        if _has_visible_text(message.get("content")):
            return RowKind.ASSISTANT_VISIBLE
        if message.get("tool_calls"):
            return RowKind.ASSISTANT_TOOL_CALL
        return RowKind.ASSISTANT_EMPTY
    return RowKind.OTHER
