"""Memory-provider tool-schema plumbing: the gate that decides whether external memory-provider
tools are exposed on an agent's tool surface, and the injection of their schemas."""

from __future__ import annotations

import logging
import weakref
from typing import Any, Optional

from tools.registry import registry

logger = logging.getLogger(__name__)


def normalize_tool_schema(schema: Any) -> Optional[dict[str, Any]]:
    """Return a bare function-tool dict with a resolvable top-level ``name``, else None.

    Providers should return ``{"name", "description", "parameters"}`` but some return the
    wrapped OpenAI form; wrapping that twice yields a nameless ``function`` and strict
    providers (DeepSeek) reject the ENTIRE request, so both shapes are normalized here.
    """
    if not isinstance(schema, dict):
        return None
    if schema.get("type") == "function" and isinstance(schema.get("function"), dict):
        schema = schema["function"]
    name = schema.get("name", "")
    return schema if name and isinstance(name, str) else None


def memory_provider_tools_enabled(enabled_toolsets: Optional[list[str]], disabled_toolsets: Optional[list[str]] = None,
                                  *, memory_tool_present: bool = False) -> bool:
    """Return whether external memory-provider tools should be exposed."""
    if disabled_toolsets and {"memory", "all", "*"}.intersection(disabled_toolsets):
        return False
    if memory_tool_present or enabled_toolsets is None:
        return True
    if not enabled_toolsets:
        return False
    if "memory" in enabled_toolsets:
        return True
    try:
        from tools.toolsets import resolve_toolset

        return any("memory" in resolve_toolset(name) for name in enabled_toolsets)
    except Exception:
        logger.debug("Failed to resolve enabled toolsets for memory-provider tools", exc_info=True)
        return False


def _tool_name(tool: Any) -> Any:
    return tool.get("function", {}).get("name") if isinstance(tool, dict) else None


def memory_provider_tools_exposed(agent: Any) -> bool:
    """Whether external memory-provider tools are exposed on ``agent``.

    Same gate as ``inject_memory_provider_tools`` so a provider's ``system_prompt_block()``
    never advertises tools absent from the tool surface.
    """
    tools = getattr(agent, "tools", None)
    present = isinstance(tools, (list, tuple)) and any(_tool_name(t) == "memory" for t in tools)
    enabled, disabled = getattr(agent, "enabled_toolsets", None), getattr(agent, "disabled_toolsets", None)
    return memory_provider_tools_enabled(enabled, disabled, memory_tool_present=present)


# id(provider) -> (weak reference to that very instance, its plugin's name, the tool names that plugin's
# ``register(ctx)`` put in the registry for it). Keyed by identity, never by the provider's __hash__/__eq__.
_self_registered: dict[int, tuple[weakref.ref, str, set[str]]] = {}


def record_self_registered_tools(provider: Any, plugin: str, tool_names: set[str]) -> None:
    """Remember that ``plugin``'s ``register(ctx)`` registered ``tool_names`` (a set the collector keeps
    filling) for the ``provider`` instance. The registry keeps one entry per name, so the next instance
    of the same plugin replaces it; this record is what still proves the earlier instance registered the
    tool too. An instance without weak-reference support goes unrecorded and is judged by the entry alone."""
    pid = id(provider)
    try:
        ref = weakref.ref(provider, lambda dead, pid=pid: _forget_self_registration(pid, dead))
    except TypeError:
        return
    _self_registered[pid] = (ref, plugin, tool_names)


def _forget_self_registration(pid: int, dead: weakref.ref) -> None:
    if _self_registered.get(pid, (None,))[0] is dead:
        del _self_registered[pid]


def _self_registered_by(provider: Any, plugin: str, tool_name: str) -> bool:
    record = _self_registered.get(id(provider))
    return record is not None and record[0]() is provider and record[1] == plugin and tool_name in record[2]


def _entry_owned_by_memory_manager(entry: Any, memory_manager: Any) -> bool:
    """True when a registry entry is ``memory_manager``'s own: registered by one of its active providers,
    or by another instance of the same plugin over a registration of this tool that the plugin made for
    one of them (the last instance to load holds the entry; that must not take the tool from the others)."""
    try:
        collector = entry.handler._collector
        owner = collector.provider
    except AttributeError:
        return False
    try:
        providers = memory_manager.providers or ()
    except AttributeError:
        return False
    if owner is not None and any(p is owner for p in providers):
        return True
    plugin = getattr(collector, "name", None)
    return isinstance(plugin, str) and any(_self_registered_by(p, plugin, entry.name) for p in providers)


def registry_reservation_sets(
    enabled_toolsets: Optional[list[str]],
    disabled_toolsets: Optional[list[str]],
) -> tuple[set[str], set[str], bool]:
    """Compute ``(selected_names, disabled_names, all_disabled)`` for registry collision checks.

    A registry tool reserves its name on an agent when it is selected for this agent (including
    deferred tools) or explicitly disabled in ``disabled_toolsets``, not when it exists only in
    an unselected toolset.
    """
    from tools.toolsets import _apply_toolset_selection, _select_tool_names

    selected = _select_tool_names(enabled_toolsets, disabled_toolsets, quiet_mode=True)
    disabled_names: set[str] = set()
    all_disabled = False
    if disabled_toolsets:
        all_disabled = bool({"all", "*"}.intersection(disabled_toolsets))
        _apply_toolset_selection(disabled_names, disabled_toolsets, quiet_mode=True, disable=False)
    return selected, disabled_names, all_disabled


def memory_tool_name_reserved_by_registry(
    name: str,
    memory_manager: Any,
    *,
    selected_names: set[str],
    disabled_names: set[str],
    all_disabled: bool,
) -> bool:
    """Return True when a live registry entry reserves ``name`` against memory-provider claiming."""
    entry = registry.get_entry(name)
    if entry is None:
        return False
    if _entry_owned_by_memory_manager(entry, memory_manager):
        return False
    return all_disabled or name in selected_names or name in disabled_names


def inject_memory_provider_tools(agent: Any) -> int:
    """Append external memory-provider tool schemas to an agent tool surface; return count added."""
    claimed: set[str] = set()
    agent._memory_provider_tool_names = claimed
    memory_manager = getattr(agent, "_memory_manager", None)
    tools = getattr(agent, "tools", None)
    if not memory_manager or tools is None:
        return 0

    if not memory_provider_tools_exposed(agent):
        # Say so once: a silent 0 leaves the provider looking "half on" with no clue which
        # config key (platform_toolsets / disabled_toolsets) gated it.
        # See #81014.
        _providers = [p for p in getattr(memory_manager, "providers", None) or []
                      if getattr(p, "name", "") != "builtin"]
        if _providers:
            logger.info(
                "Memory provider(s) %s configured but the 'memory' toolset is "
                "gated off for this session (platform_toolsets / "
                "agent.disabled_toolsets) — provider tools and system-prompt "
                "block are both withheld.",
                [getattr(p, "name", type(p).__name__) for p in _providers],
            )
        return 0

    get_schemas = getattr(memory_manager, "get_all_tool_schemas", None)
    if not callable(get_schemas):
        return 0

    if getattr(agent, "valid_tool_names", None) is None:
        agent.valid_tool_names = set()
    existing_tool_names = {_tool_name(tool) for tool in tools if isinstance(tool, dict)}
    selected_names, disabled_names, all_disabled = registry_reservation_sets(
        getattr(agent, "enabled_toolsets", None),
        getattr(agent, "disabled_toolsets", None),
    )
    added = 0
    for raw_schema in get_schemas():
        schema = normalize_tool_schema(raw_schema)
        if schema is None:
            logger.warning(
                "Memory provider returned a tool schema with no resolvable "
                "name; skipping to avoid poisoning the request (%r)", raw_schema,
            )
        elif schema["name"] in existing_tool_names or memory_tool_name_reserved_by_registry(
            schema["name"],
            memory_manager,
            selected_names=selected_names,
            disabled_names=disabled_names,
            all_disabled=all_disabled,
        ):
            logger.debug(
                "Memory provider tool %r collides with an existing or reserved registry tool; skipping",
                schema["name"],
            )
        else:
            tools.append({"type": "function", "function": schema})
            agent.valid_tool_names.add(schema["name"])
            existing_tool_names.add(schema["name"])
            claimed.add(schema["name"])
            added += 1
    return added
