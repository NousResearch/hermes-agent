"""Closed transcript row-kind classifier for ``agent/compaction/``.

Delegates to the existing authoritative predicates in ``session_rules.turns`` and
``agent.compaction._scaffolding`` so compaction callers parse each row's
semantic kind once into a closed ``RowKind`` enum instead of re-checking role/metadata/content
combinations ad hoc.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Optional

from agent.agent_runtime_helpers import strip_think_blocks
from agent.compaction._scaffolding import _message_text, is_user_role_scaffolding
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


_THINKING_PART_TYPES = frozenset({"thinking", "reasoning", "redacted_thinking"})


def _has_visible_text(content: Any) -> bool:
    """Delegate visible-text extraction to ``session_rules.turns.flatten_message_text`` +
    ``strip_think_blocks`` so string lists (``["hello"]``) count as visible while ``thinking`` /
    ``reasoning`` parts and ``<think>...</think>``-only text do not."""
    if not content:
        return False
    if isinstance(content, list):
        content = [
            p for p in content
            if not (isinstance(p, dict) and str(p.get("type") or "").strip().lower() in _THINKING_PART_TYPES)
        ]
        if not content:
            return False
    text = _turns.flatten_message_text(content)
    if not text or not text.strip():
        return False
    return bool(strip_think_blocks(None, text).strip())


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


def is_summary_carrier(message: Any) -> bool:
    """True when *message* carries a compaction summary (single authoritative owner in ``agent/compaction/``)."""
    return isinstance(message, dict) and bool(_turns._is_context_summary_message(message))


def request_behind_summary(message: Any) -> Optional[dict[str, Any]]:
    """The human's row, without the summary a compaction put in front of it (summary, end marker, request); else None.

    With nothing kept ahead of it, the summary shares one user row with the first kept request. A summary put BEHIND
    a row's old text does not count: that text is history."""
    if not is_summary_carrier(message) or _turns.classify_summary_content(message.get("content")) == "merged":
        return None
    row = _turns._strip_context_summary_handoff_message(message)
    return row if is_real_user_message(row) else None


def classify_row(message: Any) -> RowKind:
    """Classify a transcript row into a closed ``RowKind``."""
    if not isinstance(message, dict):
        return RowKind.OTHER
    if is_summary_carrier(message):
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
        return RowKind.USER_REAL
    if role == "assistant":
        if _has_visible_text(message.get("content")):
            return RowKind.ASSISTANT_VISIBLE
        if message.get("tool_calls"):
            return RowKind.ASSISTANT_TOOL_CALL
        return RowKind.ASSISTANT_EMPTY
    return RowKind.OTHER
