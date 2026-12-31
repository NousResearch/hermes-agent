"""Warm fork seed: the request-time half of delegation sharing (session tree fork, Decision 2).

A warm fork child starts from the parent's own transcript prefix instead of a cold brief. This module reads that
prefix through the store's read verbs, restricts it to the fork boundary with the same attachment rule the store
verb ``fork_from_turn`` applies, converts the rows to fresh API-shaped message dicts (keeping ``api_content``, the
LLM-visible sidecar ``substitute_api_content`` reads at API-build time) and closes a prefix that ends on a raw
``tool`` row through ``close_forked_prefix``, the one call site of the interrupted-turn primitive for a fork.
Nothing here writes the store. The ``delegate_task`` wiring is CP4b.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from agent.message_sanitization import close_forked_prefix
from persistence.conversation.messages import TranscriptRead, TranscriptView

# The message-dict keys the request path reads: every key the store loader restores on a replay dict
# (``_restore_optional_columns``) minus the storage-only ones (the persisted marker, the row snapshot, ``_row_id``,
# the identity/uid columns, ``message_id``, ``_compressed_summary``), which name the parent's own rows.
_SEED_KEYS = ("role", "content", "timestamp", "tool_calls", "tool_call_id", "tool_name", "api_content",
              "display_kind", "display_metadata", "finish_reason", "reasoning", "reasoning_content",
              "reasoning_details", "codex_reasoning_items", "codex_message_items", "effect_disposition", "observed")


def _message_dict(row: Any) -> dict[str, Any]:
    """One transcript row as a fresh API-shaped message dict; absent keys are left out, values deep-copied."""
    out: dict[str, Any] = {}
    for key in _SEED_KEYS:
        value = getattr(row, key, None)
        if value is None or (key == "observed" and not value):   # the loader restores `observed` only when it is set
            continue
        out[key] = json.loads(json.dumps(value))
    return out


def _restrict(rows: list, after_turn: Optional[int], through_row_id: Optional[Any]) -> list:
    """The parent's rows up to the boundary, with the store verb's attachment rule: an ``after_turn`` boundary ends
    on that completed turn's last row; a ``through_row_id`` assistant boundary carries its directly following tool
    rows; no boundary means the parent's current tail."""
    if after_turn is not None and through_row_id is not None:
        raise ValueError("after_turn and through_row_id are exclusive: name one boundary")
    if after_turn is not None:
        if after_turn < 1:
            raise ValueError("after_turn counts completed turns from 1")
        starts = [index for index, row in enumerate(rows) if row.role == "user"]
        if after_turn > len(starts):
            raise ValueError(f"after_turn={after_turn} is not a completed turn: the parent has {len(starts)} user turns")
        cut = starts[after_turn] if after_turn < len(starts) else len(rows)
        if not any(row.role == "assistant" for row in rows[starts[after_turn - 1]:cut]):
            raise ValueError(f"after_turn={after_turn} is not a completed turn: no assistant row in it")
        return rows[:cut]
    if through_row_id is not None:
        index = next((i for i, row in enumerate(rows) if row.id == through_row_id), None)
        if index is None or rows[index].role != "assistant":
            raise ValueError("through_row_id must name an assistant row of the parent")
        end = index + 1
        while end < len(rows) and rows[end].role == "tool":
            end += 1
        return rows[:end]
    return rows


def read_fork_seed(parent_agent: Any, after_turn: Optional[int] = None, through_row_id: Optional[Any] = None) -> list[dict[str, Any]]:
    """The parent's ACTIVE rows up to the boundary as fresh API-shaped message dicts; writes nothing.

    The rows come through ``persistence.messages.read_transcript(parent_id, TranscriptRead(view=ACTIVE))`` on
    ``parent_agent.persistence`` / ``parent_agent.session_id``: the rows the store verb copies and the parent's own
    replay sends, never rewound ones. A prefix ending on a raw ``tool`` row (the parent's unfinished tail) goes
    through ``close_forked_prefix`` so the seed never ends on an unanswered tool call; a tail of an assistant row
    with unanswered ``tool_calls`` is copied verbatim (the store-read repair pass projects the orphan notice at
    request time).
    """
    persistence = getattr(parent_agent, "persistence", None)
    parent_id = getattr(parent_agent, "session_id", None)
    if persistence is None or parent_id is None:
        raise ValueError("parent_agent exposes neither a persistence handle nor a session id")
    rows = list(persistence.messages.read_transcript(parent_id, TranscriptRead(view=TranscriptView.ACTIVE)))
    prefix = _restrict(rows, after_turn, through_row_id)
    seed = [_message_dict(row) for row in prefix]
    if seed and seed[-1].get("role") == "tool":
        close_forked_prefix(seed)
    return seed


def compose_warm_request(seed: list[dict[str, Any]], goal: str) -> list[dict[str, Any]]:
    """The warm child's first request: the seed rows, each a fresh copy, then the goal as the child's user row."""
    return [dict(row) for row in seed] + [{"role": "user", "content": goal}]


def _wire_bytes(tools: Any) -> str:
    """The tool definitions as a request serializes them: wire order kept, nothing sorted."""
    return json.dumps(list(tools or []), separators=(",", ":"), default=str)


def warm_fork_gate(child_system_prompt: Any, child_tools: Any, parent_system_prompt: Any, parent_tools: Any) -> bool:
    """True only when the child's system prompt bytes AND its tool definitions equal the parent's on the wire.

    The seed is the parent's transcript: it is only a faithful prefix for a child that reasons under the same
    instructions with the same tools, and a provider's cache key covers the serialized tools. The comparison is
    therefore the JSON serialization of the two tool lists in wire order, never sorted names: the same names in
    another order, or with one description changed, is a different request. Empty prompts or empty tool lists never
    pass.
    """
    def prompt_bytes(prompt: Any) -> bytes:
        return prompt if isinstance(prompt, bytes) else str(prompt or "").encode()

    child_text, parent_text = prompt_bytes(child_system_prompt), prompt_bytes(parent_system_prompt)
    return bool(child_text) and bool(list(child_tools or [])) and child_text == parent_text and \
        _wire_bytes(child_tools) == _wire_bytes(parent_tools)
