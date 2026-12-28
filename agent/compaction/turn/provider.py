"""Route capabilities for automatic compression. No probing or provider defaults."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable


@dataclass(frozen=True)
class PrefixAdapter:
    """Only ``compact`` may perform I/O. It never receives the live tail."""

    build: Callable[[list, bool], dict]  # (rows, trigger) -> final SDK kwargs
    compact: Callable[[list, dict], list | None]  # (prefix, kwargs) -> checkpointed prefix
    verifies: Callable[[list, dict], bool]  # (replacement, replay body) -> new checkpoint used
    discard: Callable[[list], list]  # pure rollback on a plaintext copy, no client or agent captured
    opaque_reserve: int = 0
    wire_reserve: Callable[[dict], int] | None = None


@dataclass(frozen=True)
class ProviderCompaction:
    # A positive threshold and verifier opt into the ordinary inline attempt.
    threshold: int = 0
    accepts: Callable[[dict], bool] | None = None
    prefix: Callable[[Any, str], PrefixAdapter | None] | None = None


def replay_cost(agent, rows, system):
    """Price a provider's verified projection on fresh and restored transcripts."""
    from agent.compaction.turn.grace import wire_tokens
    from agent.prompt_cache_lifecycle.miss import sent_body

    factory = capabilities(agent).prefix
    adapter = factory(agent, system) if factory else None
    if adapter is None:
        return None
    body = sent_body(adapter.build(rows, False))
    if adapter.verifies(rows, body):
        return wire_tokens(body) or None
    return None


def mark_checkpoint(compressor, *, pending=False):
    compressor._last_compression_made_progress = True
    compressor._last_compress_aborted = False
    compressor._last_compress_refused_would_grow = False
    compressor._last_summary_fallback_used = False
    compressor._last_feasibility_skip = False
    compressor._last_summary_error = None
    if not pending:  # the automatic path arms its usage latch at commit
        compressor.note_native_compaction_checkpoint()


def capabilities(agent: Any) -> ProviderCompaction:
    from agent.transports.base import ProviderTransport

    resolve = getattr(agent, "_get_transport", None)
    transport = resolve() if callable(resolve) else None
    if isinstance(transport, ProviderTransport) and transport.api_mode == agent.api_mode:
        policy = transport.automatic_compaction(agent)
        if isinstance(policy, ProviderCompaction):
            return policy
    return ProviderCompaction()
