"""Zero-gain compaction refusal: reject a summary that reclaims no tokens."""

from __future__ import annotations

from typing import Any, Optional

from agent.model_metadata import estimate_messages_tokens_rough


def summary_no_gain_reason(
    messages: list[dict[str, Any]],
    canonical_messages: list[dict[str, Any]],
    compress_start: int,
    compress_end: int,
    summary: str,
    pruned_count: int,
) -> Optional[str]:
    """Return a refusal reason when the planned summary reclaims nothing.

    Returns None when the rewrite makes progress, or when Phase 1 pruning already
    reclaimed tokens: a commit that carries pruning is progress even if the
    summary itself is the size of the window it replaced.
    """
    if pruned_count:
        return None
    after = (
        estimate_messages_tokens_rough(messages[:compress_start])
        + estimate_messages_tokens_rough([{"role": "user", "content": summary}])
        + estimate_messages_tokens_rough(messages[compress_end:])
    )
    before = estimate_messages_tokens_rough(canonical_messages)
    if after >= before:
        return f"summary would leave {after} of {before} tokens"
    return None
