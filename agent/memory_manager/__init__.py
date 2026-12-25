"""Memory manager: fans the agent's memory hooks out to registered providers (published plugin API).

The builtin provider is always allowed; only ONE external plugin provider may be registered at a time
(tool-schema bloat, conflicting backends).

* ``manager`` — :class:`MemoryManager`: provider registration, every fan-out hook, the background
  writer and the process-wide admission gate for external calls.
* ``prefetch`` — running one provider's prefetch (timeout, admission) and recording why it injected
  what it did this turn (``RecallOutcome``).

The other names below moved to ``agent.memory_context``, ``agent.memory_manager_tools`` and
``session_rules.turns`` long ago; plugins still import them from here (``hermes_cli/data/plugin_api.json``
publishes this module; pinned catalog plugins use ``sanitize_context`` and ``build_memory_context_block``).
"""

from agent.memory_context import StreamingContextScrubber, build_memory_context_block, provider_visible_messages
from agent.memory_manager.manager import MemoryManager
from agent.memory_manager_tools import (inject_memory_provider_tools, memory_provider_tools_enabled,
                                        memory_provider_tools_exposed, normalize_tool_schema)
from session_rules.turns import sanitize_context

__all__ = [
    "MemoryManager",
    "StreamingContextScrubber",
    "build_memory_context_block",
    "inject_memory_provider_tools",
    "memory_provider_tools_enabled",
    "memory_provider_tools_exposed",
    "normalize_tool_schema",
    "provider_visible_messages",
    "sanitize_context",
]
