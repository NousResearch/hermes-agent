"""A claimed turn's own durable completion record (#164405, #166028).

When the turn's final, non-interrupted assistant reply is persisted, the same transaction records
``(admission id, generation) -> reply uid``. That record, and nothing inferred from the transcript, is
what proves the turn finished: owner settlement of a lost turn settles it ``completed`` only when its
record names a stored reply, and crash-left reply recovery delivers only a reply that has one. A
compaction that copies an earlier answer past the claim, or an interrupted streamed fragment, never
writes one.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

#: ``state_meta`` keys: the execution's record, and the reverse index by reply uid.
COMPLETION_PREFIX = "turn-completion:"
COMPLETION_UID_PREFIX = "turn-completion-uid:"


@dataclass(frozen=True, slots=True)
class TurnCompletion:
    """The claimed execution a batch belongs to: its head admission and generation."""

    admission_id: str
    generation: int


def completion_key(admission_id: str, generation: int) -> str:
    return f"{COMPLETION_PREFIX}{admission_id}:{generation}"


def completion_uid_key(message_uid: str) -> str:
    return f"{COMPLETION_UID_PREFIX}{message_uid}"


def is_interrupted_row(row: Mapping[str, Any]) -> bool:
    """A reply the agent cut short (``handle_api_interrupt``): never a completion, never delivered."""
    metadata = row.get("display_metadata")
    if isinstance(metadata, str):
        import json
        try:
            metadata = json.loads(metadata)
        except ValueError:
            metadata = None
    return row.get("finish_reason") == "interrupted" or (isinstance(metadata, Mapping) and metadata.get("interrupted") is True)


def is_final_reply(row: Mapping[str, Any]) -> bool:
    """The turn's final answer: an assistant row with text, no tool calls, not a failed-turn boundary,
    not interrupted."""
    from session_rules.turns import FAILED_TURN_DISPLAY_KIND
    content = row.get("content")
    return (row.get("role") == "assistant" and not row.get("tool_calls") and isinstance(content, str)
            and bool(content.strip()) and row.get("display_kind") != FAILED_TURN_DISPLAY_KIND
            and not is_interrupted_row(row))
