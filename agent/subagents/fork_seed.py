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

# The message-dict keys the request path reads: every key the store loader restores on a replay dict
# (``_restore_optional_columns``) minus the storage-only ones (the persisted marker, the row snapshot, ``_row_id``,
# the identity/uid columns, ``message_id``, ``_compressed_summary``), which name the parent's own rows.
def _restrict(rows: list, after_turn: Optional[int], through_row_id: Optional[Any]) -> list:
    """The parent's replay dicts (each carrying ``_row_id``) up to the boundary, with the store verb's attachment rule.

    ``after_turn`` counts completed turns from 1 (a turn starts at a ``user`` dict); the last counted turn ends at its
    last dict, so rows of an unfinished tail that belong to no completed turn (a trailing ``tool`` result) are not
    taken. ``through_row_id`` names an assistant dict and carries the ``tool`` dicts that directly follow it. No
    boundary means the parent's current tail."""
    if after_turn is not None and through_row_id is not None:
        raise ValueError("after_turn and through_row_id are exclusive: name one boundary")
    if after_turn is not None:
        if after_turn < 1:
            raise ValueError("after_turn counts completed turns from 1")
        starts = [index for index, row in enumerate(rows) if row.get("role") == "user"]
        if after_turn > len(starts):
            raise ValueError(f"after_turn={after_turn} is not a completed turn: the parent has {len(starts)} user turns")
        if after_turn < len(starts):
            cut = starts[after_turn]
        else:
            cut = len(rows)
            while cut > starts[-1] and rows[cut - 1].get("role") == "tool":   # an unfinished tail's tool results
                cut -= 1
        kept = rows[starts[after_turn - 1]:cut]
        if not any(row.get("role") == "assistant" for row in kept):
            raise ValueError(f"after_turn={after_turn} is not a completed turn: no assistant row in it")
        return rows[:cut]
    if through_row_id is not None:
        # The boundary resolves against the PHYSICAL rows: the replay merges consecutive assistant rows, so a dict
        # owns a group of row ids; only the group's LAST row is a valid boundary (that dict plus its tool rows).
        index = next((i for i, row in enumerate(rows) if through_row_id in (row.get("_row_ids") or ())), None)
        if index is None:
            raise ValueError("through_row_id must name an assistant row of the parent")
        group = tuple(rows[index].get("_row_ids") or (rows[index].get("_row_id"),))   # the group's physical rows
        if rows[index].get("role") != "assistant" or through_row_id != group[-1]:
            raise ValueError(f"through_row_id={through_row_id} lies inside a merged assistant group (rows {', '.join(map(str, group))}); "
                             f"name the group's last row ({group[-1]}) or use after_turn")
        end = index + 1
        while end < len(rows) and rows[end].get("role") == "tool":
            end += 1
        return rows[:end]
    return rows


def _require_merged_group_answered(prefix: list, after_turn: Optional[int], through_row_id: Optional[Any]) -> None:
    """The replay merges consecutive assistant rows into one dict (a reply and the tool call that followed it). A
    boundary that keeps such a dict without the ``tool`` rows answering its calls would hand the child a fabricated
    unanswered call: that boundary is a typed refusal, never a silent strip."""
    if not prefix:
        return
    last = prefix[-1]
    calls = [call.get("id") for call in (last.get("tool_calls") or []) if isinstance(call, dict)]
    if not calls:
        return
    # The last kept dict has no tool row after it inside the prefix, so any call it carries is unanswered: the
    # boundary split a merged assistant group (an earlier turn's result never satisfies a later call).
    raise ValueError(f"the boundary ({'after_turn=' + str(after_turn) if after_turn is not None else 'through_row_id=' + str(through_row_id)}) "
                     f"splits an assistant row (row {_row_id_of(last)}): its tool call has no result on the kept side")


def _row_id_of(row: Any) -> Any:
    return row.get("_row_id") if isinstance(row, dict) else getattr(row, "row_id", None)


def read_fork_seed(parent_agent: Any, after_turn: Optional[int] = None, through_row_id: Optional[Any] = None) -> list[dict[str, Any]]:
    """The parent's replay rows up to the boundary as fresh API-shaped message dicts; writes nothing.

    The rows come through the canonical replay conversion, the Protocol verb
    ``messages.read_resume_conversations(parent_id).model`` (the loader the CLI resume path reaches), each record
    emitted as ``as_openai_message()``: the wire form the parent's own resumed replay sends, with the sidecars
    decoded (``reasoning_content``, ``reasoning_details``, ``codex_reasoning_items``, ``codex_message_items``), no
    ``session_meta`` row, and consecutive assistant rows merged into one dict the way the replay sends them. The
    prefix is restricted by ``_row_id`` with the store verb's attachment rule; a boundary that splits a merged
    assistant group is refused (``_require_merged_group_answered``). The parent-row keys (``_row_id``,
    ``message_uid``, ``_tool_call_uids``, ``_tool_call_uid``) are dropped and the born-durable marker stays. A prefix
    ending on a raw ``tool`` row (a stored tool result with no closing assistant row) goes through
    ``close_forked_prefix``; the conversion's own orphan-recovery row for an unanswered call (no row id) is
    already the closure the parent's replay sends.
    """
    persistence = getattr(parent_agent, "persistence", None)
    parent_id = getattr(parent_agent, "session_id", None)
    if persistence is None or parent_id is None:
        raise ValueError("parent_agent exposes neither a persistence handle nor a session id")
    rows = [dict(record.as_openai_message(), _row_id=record.row_id,
                 _row_ids=(record.row_id, *(record.absorbed_row_ids or ())))   # the group's physical rows
            for record in persistence.messages.read_resume_conversations(parent_id).model]
    prefix = _restrict(rows, after_turn, through_row_id)
    _require_merged_group_answered(prefix, after_turn, through_row_id)
    seed = []
    for row in prefix:                                     # fresh dicts; the parent-row keys dropped, the marker kept
        fresh = json.loads(json.dumps(row, default=str))
        for key in ("_row_id", "_row_ids", "message_uid", "_tool_call_uids", "_tool_call_uid"):
            fresh.pop(key, None)
        seed.append(fresh)
    if prefix and prefix[-1].get("role") == "tool" and _row_id_of(prefix[-1]) is not None:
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
