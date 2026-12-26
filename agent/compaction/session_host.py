"""The ``CompactionSession`` that decides for an agent's context engine.

The default ``ContextCompressor`` owns one (``ContextCompressor.compaction_session``): its window
follows the compressor's ``policy`` and its latches are adopted from the compressor's durable
fields on every read. A plugin ``ContextEngine`` has no ``CompactionPolicy`` of its own, so the
agent keeps a session whose window is rebuilt from the engine's ``context_length`` and
``threshold_tokens``. ``AIAgent.compaction_session`` resolves through ``agent_compaction_session``.

Not exported from ``agent.compaction``: importing this module loads the default compressor.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from agent.compaction.policy import CompactionPolicy
from agent.compaction.session import CompactionSession
from agent.context_compressor import ContextCompressor


def engine_policy(engine: Any) -> CompactionPolicy:
    """``CompactionPolicy`` for an engine without one: its window, and its trigger when it set one."""
    policy = CompactionPolicy.from_config(None, int(engine.context_length or 0))
    threshold = int(engine.threshold_tokens or 0)
    return replace(policy, threshold=threshold) if threshold > 0 else policy


def agent_compaction_session(agent: Any) -> CompactionSession:
    """The session that decides for ``agent.context_compressor``, synced to its current window."""
    engine = agent.context_compressor
    if isinstance(engine, ContextCompressor):
        return engine.compaction_session
    session = agent._engine_compaction_session
    if session is None:
        session = agent._engine_compaction_session = CompactionSession(engine_policy(engine))
    else:
        session.rebase(engine_policy(engine))
    return session


def reset_agent_compaction_session(agent: Any) -> None:
    """Session boundary for a plugin engine's session (the default compressor resets its own)."""
    session = agent._engine_compaction_session
    if session is not None:
        session.reset()
