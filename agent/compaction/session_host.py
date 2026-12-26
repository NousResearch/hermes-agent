"""Resolve the ``CompactionSession`` that decides for an agent's context engine.

Every ``ContextEngine`` owns its session (``ContextEngine.compaction_session``): the default
``ContextCompressor`` builds it from its ``CompactionPolicy`` and adopts its durable latches; a plugin
engine's window is rebuilt from its ``context_length`` and ``threshold_tokens`` (``engine_policy``).
Owning it on the engine ties it to the engine's lifetime (a swapped engine starts clean) and leaves
the agent with no extra state. ``AIAgent.compaction_session`` resolves through
``agent_compaction_session``.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import CompactionSession
from agent.context_engine.contract import ContextEngine


def engine_policy(engine: Any) -> CompactionPolicy:
    """``CompactionPolicy`` for an engine without one: its window, and its trigger when it set one."""
    policy = CompactionPolicy.from_config(None, int(engine.context_length or 0))
    threshold = int(engine.threshold_tokens or 0)
    return replace(policy, threshold=threshold) if threshold > 0 else policy


def agent_compaction_session(agent: Any) -> CompactionSession:
    """The session that decides for ``agent.context_compressor``, synced to its current window.

    An engine outside the ``ContextEngine`` contract has nowhere to keep latches, so it gets a
    one-shot session over its declared window (enough for stateless window clamping)."""
    engine = agent.context_compressor
    if isinstance(engine, ContextEngine):
        return engine.compaction_session
    return CompactionSession(engine_policy(engine))


def reset_engine_compaction_session(engine: Any) -> None:
    """Session boundary: clear the engine's ``compaction_session`` (no-op outside the contract)."""
    if isinstance(engine, ContextEngine):
        engine.reset_compaction_session()
