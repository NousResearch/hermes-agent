"""Tool-search bridge helpers split out of :mod:`agent.tool_executor`."""

from __future__ import annotations

import json
from typing import Optional

from agent.inline_tool_executors import is_context_engine_tool


def _tool_search_scoped_names(agent) -> frozenset:
    """Deferrable tool names the session may invoke via ``tool_call``; the unwrap bypasses
    the bridge's scope check in ``tools.calls.handle_function_call``, so restricted sessions
    validate against this set. Read through the ``get_tool_definitions`` memo on every call
    and never copied onto the agent: the memo expires with the check_fn verdicts it was
    filtered on, a per-agent copy keyed on registry generation would not, and a recovered
    MCP server's tools would stay uncallable for the agent's lifetime."""
    try:
        from tools import schemas as tool_schemas
        from tools import deferral as _ts
    except Exception:
        return frozenset()
    try:
        return _ts.scoped_deferrable_names(tool_schemas.get_tool_definitions(
            enabled_toolsets=getattr(agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True,
        ) or [])
    except Exception:
        return frozenset()


def _canonical_tool_name(function_name: str) -> str:
    """Map legacy tool-name aliases BEFORE agent-loop dispatch."""
    from tools.calls import _LEGACY_TOOL_ALIASES as _lta

    return mapped if isinstance(mapped := _lta.get(function_name), str) else function_name


def _context_engine_bridge_call(agent, function_args: dict) -> Optional[tuple[str, dict]]:
    """``(name, args)`` when a ``tool_call`` names a tool THIS agent's context engine serves, else None.
    Only the agent's own engine tool list counts, so a subagent or fork without the engine is unaffected."""
    from tools import deferral as _ts
    entries, err = _ts.normalize_tool_call_entries(function_args)
    if err or len(entries) != 1 or not is_context_engine_tool(agent, entries[0]["name"]):
        return None
    return entries[0]["name"], entries[0]["arguments"]


def _unwrap_tool_search_call(agent, function_name: str, function_args: dict,
                             *, flatten_probe: bool = False) -> tuple[str, dict, Optional[str]]:
    """Peel the ``tool_call`` bridge so downstream hooks (checkpointing, guardrails, plugin
    hooks, activity feed) see the underlying tool; ``tool_call.function`` stays untouched for
    the transcript and tool_call_id pairing.

    The unwrap bypasses handle_function_call's scope check, so session toolset scope is
    enforced HERE. Returns ``(name, args, scope_block)``; ``scope_block`` is the block
    message when the underlying tool is out of scope or its args fail the deferred-schema
    probe (``flatten_probe`` collapses the probe's JSON payload to one plain string for
    callers that wrap the message in ``{"error": ...}``).
    """
    scope_block: Optional[str] = None
    try:
        from tools import deferral as _ts
        if function_name != _ts.TOOL_CALL_NAME:
            return function_name, function_args, None
        engine_call = _context_engine_bridge_call(agent, function_args)
        if engine_call is not None:
            # Same route as a direct call: the sequential dispatch sends it to engine.handle_tool_call
            # under hooks/middleware that see the engine tool's own name.
            return engine_call[0], engine_call[1], None
        underlying, underlying_args, err = _ts.resolve_underlying_call(function_args)
        # Connector batches keep the wrapper: scope/probe/hooks run per entry in the batch dispatcher.
        if err or not underlying or underlying == _ts.CONNECTOR_BATCH_SENTINEL:
            return function_name, function_args, None
        if underlying not in _tool_search_scoped_names(agent):
            if underlying.startswith("mcp__"):
                from tools.mcp.manager import lookup_parked_mcp_tool  # health: allow PLC0415 -- keep MCP runtime lazy on non-MCP calls
                if lookup_parked_mcp_tool(underlying) is not None:
                    return function_name, function_args, None
            # Session-gated GUI tools name their missing surface (#120413); anything else keeps the generic block.
            return function_name, function_args, _ts.scope_block_reason(underlying)
        # Validate before unwrapping: the generic bridge hides the concrete
        # parameter schema from provider-native tool-call validation.
        scope_block = _ts.validate_deferred_call_args(underlying, underlying_args)
        if scope_block is None:
            return underlying, underlying_args, None
        if flatten_probe:
            probe = json.loads(scope_block)
            scope_block = (
                f"{probe.get('error', '')} Parameters schema: "
                f"{json.dumps(probe.get('parameters', {}), ensure_ascii=False)}. "
                f"{probe.get('hint', '')}"
            ).strip()
    except Exception:
        pass
    return function_name, function_args, scope_block
