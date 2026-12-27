"""Pure compaction cut-planning primitives (rows → boundaries, no I/O).

Owns the deterministic transcript boundary and anchor scans used by ``ContextCompressor``:

- ``CutWindow``: immutable ``[head_end, tail_start)`` slice over ``n_messages`` rows.
- ``align_boundary_forward``: push a compress-start index past orphan tool results.
- ``align_boundary_backward``: pull a compress-end index back so an ``assistant(tool_calls)``
  plus its following ``tool`` rows are never split across the cut.
- ``walk_tail_budget``: walk newest-first accumulating per-row token prices until ``ceiling``
  while honouring ``min_tail``.
- ``real_user_indices_desc`` / ``find_last_user_idx`` / ``find_last_assistant_idx``: locate
  protected tail anchors without mutating or inspecting external state.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from session_rules import turns as _turns

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class CutWindow:
    """Half-open compressible middle ``[head_end, tail_start)`` inside a transcript."""

    head_end: int
    tail_start: int
    n_messages: int

    @property
    def middle_range(self) -> range:
        start = max(0, min(self.head_end, self.n_messages))
        end = max(start, min(self.tail_start, self.n_messages))
        return range(start, end)

    @property
    def middle_count(self) -> int:
        return len(self.middle_range)

    @property
    def is_empty(self) -> bool:
        return self.middle_count == 0


def align_boundary_forward(messages: Sequence[dict[str, Any]], idx: int) -> int:
    """Push a compress-start boundary forward past any orphan tool results."""
    n = len(messages)
    while idx < n and messages[idx].get("role") == "tool":
        idx += 1
    return idx


def align_boundary_backward(messages: Sequence[dict[str, Any]], idx: int) -> int:
    """Pull a compress-end boundary back so a tool group is not split (orphaned tail results would be dropped)."""
    n = len(messages)
    if idx <= 0 or idx >= n:
        return idx
    check = next((i for i in range(idx - 1, -1, -1) if messages[i].get("role") != "tool"), -1)
    # Landed on the parent assistant: move before it so the group is summarised together.
    if check >= 0 and messages[check].get("role") == "assistant" and messages[check].get("tool_calls"):
        return check
    return idx


def walk_tail_budget(
    messages: Sequence[dict[str, Any]],
    head_end: int,
    ceiling: int,
    min_tail: int,
    *,
    cut_at_break: bool,
    price: Callable[[int], int],
) -> tuple[int, int]:
    """Accumulate message tokens newest-first until ``ceiling`` (once ``min_tail`` rows are kept).

    Returns ``(cut_idx, accumulated)`` where ``cut_idx`` is the first protected index. On the
    budget break the cut stays at the last accepted row, or moves onto the breaking row when
    ``cut_at_break`` is True.
    """
    n = len(messages)
    accumulated = 0
    cut = n
    for i in range(n - 1, head_end - 1, -1):
        msg_tokens = price(i)
        if accumulated + msg_tokens > ceiling and (n - i) >= min_tail:
            return (i if cut_at_break else cut), accumulated
        accumulated += msg_tokens
        cut = i
    return cut, accumulated


def is_real_user_turn(message: dict[str, Any]) -> bool:
    """Actionable user turn that is not synthetic scaffolding."""
    return _turns._is_real_user_turn(message)


def real_user_indices_desc(messages: Sequence[dict[str, Any]], head_end: int) -> list[int]:
    """Newest-first indices of actionable, non-synthetic user turns at or after *head_end*."""
    return [
        i for i in range(len(messages) - 1, head_end - 1, -1)
        if is_real_user_turn(messages[i])
    ]


def find_last_user_idx(messages: Sequence[dict[str, Any]], head_end: int) -> int:
    """Return the latest actionable user turn at or after *head_end*, or -1."""
    return next(
        (i for i in range(len(messages) - 1, head_end - 1, -1) if is_real_user_turn(messages[i])),
        -1,
    )


def find_last_assistant_idx(
    messages: Sequence[dict[str, Any]],
    head_end: int,
    *,
    is_summary: Callable[[dict[str, Any]], bool] | None = None,
) -> int:
    """Last text-bearing non-summary assistant reply at/after *head_end* (else last non-summary assistant), or -1.

    *is_summary* defaults to :func:`agent.compaction.row_kinds.is_summary_carrier`, imported on call: this module
    loads under ``agent.replay_cleanup``, where a process updated in place still holds its older
    ``session_rules.turns`` and the row classifier's imports would not resolve.
    """
    if is_summary is None:
        from agent.compaction.row_kinds import is_summary_carrier as is_summary
    last_any = -1
    for i in range(len(messages) - 1, head_end - 1, -1):
        msg = messages[i]
        if msg.get("role") != "assistant" or is_summary(msg):
            continue
        if last_any < 0:
            last_any = i
        content = msg.get("content")
        if (isinstance(content, str) and content.strip()) or (isinstance(content, list) and any(
            isinstance(p, dict) and isinstance(t := (p.get("text") or p.get("content")), str) and t.strip()
            for p in content
        )):
            return i
    return last_any


def sanitize_tool_pairs(
    messages: list[dict[str, Any]], *, quiet_mode: bool = False,
) -> list[dict[str, Any]]:
    """Remove orphaned tool results and strip orphaned tool_calls after compaction.

    Stubs would be dropped by ``repair_message_sequence`` when ``call_id != id``. Trailing in-flight
    assistant calls (with only trailing tool results after them) are preserved verbatim.
    """
    from agent.agent_runtime_helpers import _classify_tool_call_orphans
    from session_rules.turns import tool_call_id_variants

    _, result_call_ids, orphaned_result_msgs, missing_tool_calls = _classify_tool_call_orphans(messages)
    orphaned_results = {id(m) for m in orphaned_result_msgs}
    if orphaned_results:
        messages = [m for m in messages if id(m) not in orphaned_results]
        if not quiet_mode:
            logger.info("Compression sanitizer: removed %d orphaned tool result(s)", len(orphaned_results))
    if not missing_tool_calls:
        return messages
    idx = next((i for i in range(len(messages) - 1, -1, -1) if messages[i].get("role") != "tool"), -1)
    trailing_inflight = messages[idx] if idx >= 0 and messages[idx].get("role") == "assistant" else None
    stripped_count = 0
    for msg in messages:
        tcs = msg.get("tool_calls")
        if msg.get("role") != "assistant" or msg is trailing_inflight or not tcs:
            continue
        kept = [tc for tc in tcs if set(tool_call_id_variants(tc)) & result_call_ids]
        if len(kept) == len(tcs):
            continue
        stripped_count += len(tcs) - len(kept)
        if kept:
            msg["tool_calls"] = kept
        else:
            msg.pop("tool_calls", None)
            content = msg.get("content")
            if not content or (isinstance(content, str) and not content.strip()):
                msg["content"] = "(tool call removed)"
    if stripped_count and not quiet_mode:
        logger.info("Compression sanitizer: stripped %d orphaned tool_call(s) from assistant messages", stripped_count)
    return messages
