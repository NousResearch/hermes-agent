"""Session history and recall for memory providers."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.memory_provider import (
        MemoryMessage,
        MemoryProvider,
        MemoryStore,
        RecallStatus,
        is_trivial_prompt,
        spawn_context_thread,
    )

__all__ = [
    "MemoryMessage",
    "MemoryProvider",
    "MemoryStore",
    "RecallStatus",
    "is_trivial_prompt",
    "spawn_context_thread",
]


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(name)
    from agent import memory_provider

    return getattr(memory_provider, name)
