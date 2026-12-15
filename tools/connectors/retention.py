"""What the bound profile keeps from a hosted connector after it is disconnected.

Disconnecting stops future reads; nothing Hermes already stored is removed. This module answers, for
one profile, where earlier reads may still live and what Hermes can say about each place:

- conversations: counted exactly from the transcript store: chats whose assistant called one of the
  app's tools, directly or through the deferred ``tool_call`` bridge (a schema lookup or a name quoted
  in another tool's arguments is not a call), one per conversation across compression continuations;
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

import json
from dataclasses import dataclass
from typing import Any, Optional

from agent.memory_provider import is_core_memory_provider
from hermes_cli.config import load_config
from hermes_cli.plugins import discover_plugins, get_plugin_manager
from persistence_assembly import open_persistence_reader, profile_scope, store_exists
from tools.connectors.gateway.names import CONNECTOR_NAME_PREFIX
from tools.deferral import TOOL_CALL_NAME, normalize_tool_call_entries

__all__ = ["CONTENT_HOOKS", "ConnectorRetention", "connector_retention"]

# Hooks whose callbacks receive conversation content: tool results, the turn's messages, the API
# request and response (a failed request's payload too), or the finished session. A plugin registering one can keep what a connector returned.
CONTENT_HOOKS = frozenset({
    "post_tool_call", "transform_tool_result", "pre_llm_call", "post_llm_call", "on_session_end",
    "pre_api_request", "post_api_request", "api_request_error",
})


@dataclass(frozen=True)
class ConnectorRetention:
    # None when this profile has no transcript store yet.
    conversations: Optional[int]
    memory_provider: Optional[str]
    plugins: tuple[str, ...]


def _arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw, strict=False)
        except json.JSONDecodeError:
            return {}
    return raw if isinstance(raw, dict) else {}


def _called_names(tool_calls: str) -> list[str]:
    """Tool names an assistant row invoked: each call's own name, and for a ``tool_call`` bridge call the
    names of its entries. Arguments of any other call (``tool_describe``, ``terminal``) are not calls."""
    try:
        calls = json.loads(tool_calls)
    except json.JSONDecodeError:
        return []
    names: list[str] = []
    for call in calls if isinstance(calls, list) else []:
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict):
            continue
        name = str(function.get("name") or "")
        if name == TOOL_CALL_NAME:
            entries, _ = normalize_tool_call_entries(_arguments(function.get("arguments")))
            names.extend(str(entry.get("name") or "") for entry in entries)
        else:
            names.append(name)
    return names


def _conversations(connector: str) -> Optional[int]:
    scope = profile_scope()
    if not store_exists(scope):
        return None
    prefix = f"{CONNECTOR_NAME_PREFIX}{connector}__"
    with open_persistence_reader(scope.profile_dir) as store:
        sessions = {str(row["session_id"])
                    for row in store.usage_analytics.tool_call_payloads_containing(fragment=prefix)
                    if any(name.startswith(prefix) for name in _called_names(str(row["tool_calls"])))}
        # A compressed chat continues under new session ids; count it once, by its lineage root. Every id one
        # walk returns shares that walk's root, so each chain is walked once, not once per matching segment.
        roots: dict[str, str] = {}
        for sid in sessions:
            if sid not in roots:
                chain = store.lineage.lineage(sid) or (sid,)
                roots.update(dict.fromkeys(map(str, chain), str(chain[0])))
        return len({roots[sid] for sid in sessions})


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
