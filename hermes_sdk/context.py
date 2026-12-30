"""Engine contracts and helpers for observing turns and compaction."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agent.compaction.context_accounting import current_image_token_cost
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
    from agent.model_metadata import estimate_messages_tokens_rough
    from session_rules.turns import split_user_originated_turn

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
    "current_image_token_cost",
    "estimate_messages_tokens_rough",
    "sanitize_memory_context",
    "split_user_originated_turn",
]

_HELPER_MODULES = {
    "current_image_token_cost": "agent.compaction.context_accounting",
    "estimate_messages_tokens_rough": "agent.model_metadata",
    "split_user_originated_turn": "session_rules.turns",
}


def __getattr__(name: str) -> object:
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(_HELPER_MODULES.get(name, "agent.context_engine")), name)
