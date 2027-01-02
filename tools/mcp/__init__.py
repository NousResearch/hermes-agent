"""MCP client package.

Lazy PEP 562 facade: importing ``tools.mcp`` loads nothing eagerly so the ``mcp`` SDK stays off CLI startup.

Modules:
- ``models``: frozen domain specs (ServerSpec, TransportIdentity, ViewPolicy, ToolFilterPolicy), typed ``MCPRuntimeStore``, and scope helpers.
- ``manager``: per-profile ``MCPManager`` keyed by canonical ``HERMES_HOME`` plus discovery, status, probe, and registration.
- ``runtime`` / ``policy``: background event loop, process-tree reaping, reconcile, shutdown, trust & retry safety, costs.
- ``connection`` / ``transport`` / ``handlers``: ``MCPServerTask``, lazy SDK v2 loader, stdio/HTTP/SSE bring-up, OSV check, tool registration & invocation.
- ``structured_output``: tolerant ``outputSchema`` revalidation, so a result failing its own schema still serves its content.
- ``files``: MCP file transfer extension, local paths in, saved paths out; the bytes skip the model.
- ``input_rounds``: re-sends a call the server answered with a question or a file request.
- ``schema`` / ``errors`` / ``elicitation`` / ``events`` / ``auth/``: schema/content codecs, error taxonomy & liveness, form elicitation & sampling, webhooks, OAuth 2.1.
"""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, str] = {
    "MCPRuntimeStore": "tools.mcp.models",
    "ServerSpec": "tools.mcp.models",
    "ToolFilterMode": "tools.mcp.models",
    "ToolFilterPolicy": "tools.mcp.models",
    "TransportIdentity": "tools.mcp.models",
    "ViewPolicy": "tools.mcp.models",
    "current_registry_scope": "tools.mcp.models",
    "drop_legacy_disabled_for_key": "tools.mcp.models",
    "exact_mcp_identifier": "tools.mcp.models",
    "get_runtime_store": "tools.mcp.models",
    "mcp_field": "tools.mcp.models",
    "mcp_server_enabled": "tools.mcp.models",
    "rekey_unscoped_connections": "tools.mcp.models",
    "write_mcp_server_enabled": "tools.mcp.models",
    "MCPManager": "tools.mcp.manager",
    "discover_mcp_tools": "tools.mcp.manager",
    "get_mcp_manager": "tools.mcp.manager",
    "get_mcp_status": "tools.mcp.manager",
    "get_registered_mcp_server_names": "tools.mcp.manager",
    "has_registered_mcp_tools": "tools.mcp.manager",
    "is_mcp_tool_parallel_safe": "tools.mcp.manager",
    "mcp_server_reconnecting": "tools.mcp.manager",
    "mcp_servers_awaiting_connect": "tools.mcp.manager",
    "mcp_servers_not_connected": "tools.mcp.manager",
    "probe_mcp_server_tools": "tools.mcp.manager",
    "register_mcp_servers": "tools.mcp.manager",
    "retry_mcp_connections_now": "tools.mcp.manager",
    "shutdown_all_managers": "tools.mcp.manager",
    "capture_connected_servers": "tools.mcp.runtime",
    "connected_mcp_server_names": "tools.mcp.runtime",
    "filter_mcp_tools_for_servers": "tools.mcp.runtime",
    "get_live_mcp_server_if_idle": "tools.mcp.runtime",
    "live_mcp_server_names_in_scope": "tools.mcp.runtime",
    "owned_mcp_server_names": "tools.mcp.runtime",
    "reconcile_mcp_servers_with_config": "tools.mcp.runtime",
    "reconnect_mcp_server": "tools.mcp.runtime",
    "refresh_live_mcp_server_tools": "tools.mcp.runtime",
    "shutdown_mcp_servers": "tools.mcp.runtime",
    "visible_mcp_server_names": "tools.mcp.runtime",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(target)
    return getattr(mod, name)
