"""Engine contracts for observing turns and compaction."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.context_engine import (
        MEMORY_CONTEXT_MAX_CHARS,
        CompactionEnded,
        CompactionProgressText,
        CompactionStarted,
        ContextEngine,
        ContextOwner,
        EngineHost,
        MessageView,
        OwnerRole,
        SnapshotValue,
        TurnSnapshot,
        sanitize_memory_context,
    )

__all__ = [
    "MEMORY_CONTEXT_MAX_CHARS",
    "CompactionEnded",
    "CompactionProgressText",
    "CompactionStarted",
    "ContextEngine",
    "ContextOwner",
    "EngineHost",
    "MessageView",
    "OwnerRole",
    "SnapshotValue",
    "TurnSnapshot",
    "sanitize_memory_context",
]


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(name)
    from agent import context_engine

    return getattr(context_engine, name)
