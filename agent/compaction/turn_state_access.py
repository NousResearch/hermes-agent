"""``turn_state_of``: the one accessor for a host's ``CompactionTurnState``.

A leaf of its own, not a name on ``agent.compaction.turn_state``: a process that started before ``hermes update``
holds the older ``turn_state`` module in ``sys.modules`` (agent construction loads it), and a module it imports
lazily afterwards (``turn.admission``, on the first reply) would ask that cached copy for a name it never had.
A module that did not exist at boot is never cached, so this one always loads from disk. It imports nothing from
the package at module level; ``CompactionTurnState`` is resolved at call time, and every copy of that class has the
fields the turn decision reads.

Importing this module loads only the standard library.
"""

from __future__ import annotations

from typing import Any, Optional, Protocol, runtime_checkable

__all__ = ["TurnStateHolder", "turn_state_of"]


@runtime_checkable
class TurnStateHolder(Protocol):
    """A host that keeps its ``CompactionTurnState`` on ``compaction_state`` (``AIAgent``; None until first use)."""

    compaction_state: Optional[Any]


def turn_state_of(host: Any) -> Any:
    """``host``'s ``CompactionTurnState``, created on first use and kept on ``host.compaction_state``: the single
    owner of that bookkeeping, for an ``AIAgent`` and for a bare test or gateway host alike."""
    from agent.compaction.turn_state import CompactionTurnState

    state = host.compaction_state if isinstance(host, TurnStateHolder) else None
    if not isinstance(state, CompactionTurnState):
        state = CompactionTurnState()
        host.compaction_state = state
    return state
