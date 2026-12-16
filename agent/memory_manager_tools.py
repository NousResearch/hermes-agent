"""Memory-provider tool-schema plumbing: the gate that decides whether external memory-provider
tools are exposed on an agent's tool surface, the injection of their schemas, and the
schema routing/collection and tool-call dispatch helpers ``agent.memory_manager.MemoryManager`` uses."""

from __future__ import annotations

import logging
from typing import Any, Collection, Optional

from tools.registry import tool_error

logger = logging.getLogger(__name__)
# MemoryManager's registration/dispatch lines keep logging under its own logger name.
_manager_logger = logging.getLogger("agent.memory_manager")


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


def attach_memory_manager(agent: Any) -> int:
    """Finish wiring ``agent._memory_manager`` (fresh or caller-supplied): bind the session store its meeting tags
    live in (WORK-043) before the first turn, then append its provider tools; return the tool count added."""
    bind = getattr(getattr(agent, "_memory_manager", None), "bind_session_store", None)
    if callable(bind):  # a caller-supplied manager may predate the hook
        bind(getattr(agent, "persistence", None) or getattr(agent, "_session_db", None))
    return inject_memory_provider_tools(agent)


def inject_memory_provider_tools(agent: Any) -> int:
    """Append external memory-provider tool schemas to an agent tool surface; return count added."""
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
    added = 0
    for raw_schema in get_schemas():
        schema = normalize_tool_schema(raw_schema)
        if schema is None:
            logger.warning(
                "Memory provider returned a tool schema with no resolvable "
                "name; skipping to avoid poisoning the request (%r)", raw_schema,
            )
        elif schema["name"] not in existing_tool_names:
            tools.append({"type": "function", "function": schema})
            agent.valid_tool_names.add(schema["name"])
            existing_tool_names.add(schema["name"])
            added += 1
    return added


def route_provider_tools(provider: Any, schemas: list[Any], tool_to_provider: dict[str, Any]) -> None:
    """Add ``provider``'s named tools to the ``tool_to_provider`` routing table.

    Core tool names are reserved: built-ins always win at agent init, so a shadowing provider
    tool (``clarify``, ``delegate_task``, ...) would linger in the table and hijack dispatch.
    Reject it here, at the door, matching the built-ins-always-win invariant used by the
    TTS/browser/search provider registries. See #40466.
    """
    from tools.toolsets import _HERMES_CORE_TOOLS

    for raw_schema in schemas:
        schema = normalize_tool_schema(raw_schema)
        if schema is None:
            continue
        tool_name = schema["name"]
        if tool_name in _HERMES_CORE_TOOLS:
            _manager_logger.warning(
                "Memory provider '%s' tool '%s' shadows a reserved core "
                "tool name; registration ignored. Core tools always win — "
                "rename the provider's tool to something unique.", provider.name, tool_name,
            )
        elif tool_name in tool_to_provider:
            _manager_logger.warning(
                "Memory tool name conflict: '%s' already registered by %s, "
                "ignoring from %s", tool_name, tool_to_provider[tool_name].name, provider.name,
            )
        else:
            tool_to_provider[tool_name] = provider


def collect_provider_tool_schemas(provider: Any, schemas: list[dict[str, Any]], seen: set[str],
                                  reserved: Collection[str]) -> None:
    """Append ``provider``'s named, non-reserved, not-yet-``seen`` tool schemas to ``schemas``."""
    for raw_schema in provider.get_tool_schemas():
        schema = normalize_tool_schema(raw_schema)
        if schema is None:
            _manager_logger.warning(
                "Memory provider '%s' returned a tool schema with "
                "no resolvable name; skipping (%r)", provider.name, raw_schema,
            )
        elif schema["name"] not in reserved and schema["name"] not in seen:
            schemas.append(schema)
            seen.add(schema["name"])


def dispatch_provider_tool_call(provider: Any, tool_name: str, args: Any, kwargs: dict[str, Any],
                                accepted: Optional[frozenset[str]]) -> str:
    """Run ``provider.handle_tool_call`` and record the call; a raise becomes a ``tool_error`` result.

    ``accepted`` is the keyword set the provider's ``handle_tool_call`` declares (None = any): a provider
    written against ``handle_tool_call(tool_name, args)`` gets only what it declares.
    """
    from hermes_cli.observability.shared_metrics_loop import record_provider_memory_call

    if accepted is not None:
        kwargs = {k: v for k, v in kwargs.items() if k in accepted}

    try:
        result = provider.handle_tool_call(tool_name, args, **kwargs)
    except Exception as e:  # health: allow BLE001 -- third-party provider boundary: any raise becomes a tool_error result
        _manager_logger.error("Memory provider '%s' handle_tool_call(%s) failed: %s", provider.name, tool_name, e)
        record_provider_memory_call(provider.name, tool_name, args, raised=True)
        return tool_error(f"Memory tool '{tool_name}' failed: {e}")
    record_provider_memory_call(provider.name, tool_name, args, result)
    return result
