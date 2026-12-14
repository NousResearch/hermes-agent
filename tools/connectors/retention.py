"""What the bound profile keeps from a hosted connector after it is disconnected.

Disconnecting stops future reads; nothing Hermes already stored is removed. This module answers, for
one profile, where earlier reads may still live and what Hermes can say about each place:

- conversations: counted exactly from the transcript store (assistant tool calls naming the app);
- built-in memory (MEMORY.md / USER.md, kept whether or not it is on): entries carry no source, so
  whether any came from the app is unknown (the caller always lists it);
- the active external memory provider: it stores on its own side and Hermes has no delete for it,
  so its share is unknown;
- enabled companion plugins that observe conversation content through hooks: each may keep its
  own copy, unknown to Hermes. Bundled plugins (Hermes's own code) and messaging-platform
  adapters are left out: an adapter registers these hooks whether or not it is set up, and what
  its platform keeps is the chat itself, already counted above.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from agent.memory_provider import is_core_memory_provider
from hermes_cli.config import load_config
from hermes_cli.plugins import discover_plugins, get_plugin_manager
from persistence_assembly import open_persistence_reader, profile_scope, store_exists
from tools.connectors.gateway.names import CONNECTOR_NAME_PREFIX

__all__ = ["CONTENT_HOOKS", "ConnectorRetention", "connector_retention"]

# Hooks whose callbacks receive conversation content: tool results, the turn's messages or the
# finished session. A plugin registering one of them can keep what a connector returned.
CONTENT_HOOKS = frozenset({
    "post_tool_call", "transform_tool_result", "pre_llm_call", "post_llm_call", "on_session_end",
})


@dataclass(frozen=True)
class ConnectorRetention:
    # None when this profile has no transcript store yet.
    conversations: Optional[int]
    memory_provider: Optional[str]
    plugins: tuple[str, ...]


def _conversations(connector: str) -> Optional[int]:
    scope = profile_scope()
    if not store_exists(scope):
        return None
    with open_persistence_reader(scope.profile_dir) as store:
        return store.usage_analytics.sessions_calling_tools(name_prefix=f"{CONNECTOR_NAME_PREFIX}{connector}__")


def _memory_provider() -> Optional[str]:
    memory = load_config().get("memory")
    provider = str((memory if isinstance(memory, dict) else {}).get("provider") or "").strip()
    return None if is_core_memory_provider(provider) else provider


def _observing_plugins() -> tuple[str, ...]:
    discover_plugins()
    return tuple(manifest.name for manifest in get_plugin_manager().enabled_manifests_with_hooks(CONTENT_HOOKS)
                 if manifest.source != "bundled" and manifest.kind != "platform")


def connector_retention(connector: str) -> ConnectorRetention:
    """The retention map of *connector* for the profile bound by the caller."""
    return ConnectorRetention(
        conversations=_conversations(connector),
        memory_provider=_memory_provider(),
        plugins=_observing_plugins(),
    )
