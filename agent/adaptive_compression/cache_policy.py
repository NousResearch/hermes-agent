"""Cache-aware compaction helpers (pure functions, no I/O).

A local server's prefix cache can only reuse the longest prefix of the new prompt that is byte-identical
to what it processed before, and hybrid/recurrent models (Ollama MLX ``RecurrentCache``, sliding-window
``RotatingKVCache``) can only be restored at stored snapshot offsets (every ``cache_snapshot_interval``
tokens during prefill). A compaction rewrites everything after the protected head, so the head is the
only part that can survive. Keeping a slightly larger, snapshot-aligned head byte-identical lets the
first request after compaction restore from a snapshot instead of re-prefilling from token zero.

:func:`stable_prefix_message_count` picks that head: the longest run of leading messages whose estimated
size stays within the aligned token target, capped to a fraction of the conversation so the compaction
still reclaims space, never ending between an assistant tool call and its tool results, and never
reaching into an earlier compaction summary (re-protecting summaries would fossilize them, #11996).
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

# The stable head never takes more than this share of the conversation's estimated tokens.
MAX_STABLE_PREFIX_FRACTION = 0.25


def aligned_prefix_tokens(target_tokens: int, snapshot_interval: int) -> int:
    """``target_tokens`` rounded down to the backend's snapshot grid (unchanged when interval <= 1)."""
    if target_tokens <= 0:
        return 0
    if snapshot_interval <= 1:
        return target_tokens
    return (target_tokens // snapshot_interval) * snapshot_interval


def _clean_cut(messages: Sequence[dict[str, Any]], count: int) -> int:
    """Move a head boundary back so it never separates tool calls from their tool results."""
    while count > 0:
        last = messages[count - 1]
        following = messages[count] if count < len(messages) else None
        if last.get("role") == "assistant" and last.get("tool_calls"):
            count -= 1  # the results of these calls would land in the summarized middle
            continue
        if following is not None and following.get("role") == "tool":
            count -= 1  # boundary inside a run of tool results
            continue
        break
    return count


def stable_prefix_message_count(
    messages: Sequence[dict[str, Any]], target_tokens: int, snapshot_interval: int,
    estimate: Callable[[list[dict[str, Any]]], int], *, max_fraction: float = MAX_STABLE_PREFIX_FRACTION,
    stop_at: Callable[[dict[str, Any]], bool] = lambda _m: False,
) -> int:
    """Number of leading messages to keep byte-identical (0 = no extra protection)."""
    target = aligned_prefix_tokens(int(target_tokens or 0), int(snapshot_interval or 0))
    if target <= 0 or not messages:
        return 0
    total = max(int(estimate(list(messages)) or 0), 1)
    budget = min(target, int(total * max_fraction))
    used, count = 0, 0
    for message in messages:
        if stop_at(message):
            break
        size = int(estimate([dict(message)]) or 0)
        if used + size > budget:
            break
        used += size
        count += 1
    return _clean_cut(messages, count)
