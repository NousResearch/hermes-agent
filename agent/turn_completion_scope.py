"""The claimed admission a running turn belongs to, so the flush that persists its final reply can
record the turn's completion in the same transaction (#164405, #166028).

The gateway sets it around a claimed execution (``gateway/session_ingress.py``); the context reaches
the agent's thread the same way the turn's latency trace does. Only the turn's own top-level agent
records it: a subagent or side agent flushes its own sessions and never completes its parent's turn.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator

from persistence.conversation.turn_completion import TurnCompletion

_CLAIMED: ContextVar[TurnCompletion | None] = ContextVar("claimed_turn_completion", default=None)


@contextmanager
def claimed_turn(admission_id: str, generation: int) -> Iterator[None]:
    token = _CLAIMED.set(TurnCompletion(str(admission_id), int(generation))
                         if type(generation) is int else None)
    try:
        yield
    finally:
        _CLAIMED.reset(token)


def completion_for(agent: Any) -> TurnCompletion | None:
    if getattr(agent, "_delegate_depth", 0) or getattr(agent, "_turn_origin", None):
        return None
    return _CLAIMED.get()
