"""MCP client package.

Lazy PEP 562 facade: importing ``tools.mcp`` loads nothing eagerly so the ``mcp`` SDK stays off CLI startup.

Modules:
- ``models``: frozen domain specs (ServerSpec, TransportIdentity, ViewPolicy, TimeoutPolicy, CallOutcome).
- ``manager``: per-profile ``MCPManager`` keyed by canonical ``HERMES_HOME``.
- ``state`` / ``runtime`` / ``policy``: scope keys, background loop, process-tree reaping, reconcile, trust & retry safety.
- ``auth/``: OAuth 2.1 token storage, callback server, provider customizations, coordinator, device flow, and dashboard flow.
- ``client`` / ``connection`` / ``transport`` / ``config`` / ``discovery`` / ``registration`` / ``handlers``.
- ``schema`` / ``content`` / ``errors`` / ``costs`` / ``liveness`` / ``events`` / ``sampling`` / ``elicitation_form`` / ``osv_check``.
"""

from __future__ import annotations

import importlib

_EXPORTS: dict[str, str] = {
    "CallOutcome": "tools.mcp.models",
    "CallOutcomeKind": "tools.mcp.models",
    "ServerLifecyclePhase": "tools.mcp.models",
    "ServerSpec": "tools.mcp.models",
    "TimeoutPolicy": "tools.mcp.models",
    "ToolFilterMode": "tools.mcp.models",
    "ToolFilterPolicy": "tools.mcp.models",
    "TransportIdentity": "tools.mcp.models",
    "ViewPolicy": "tools.mcp.models",
    "MCPManager": "tools.mcp.manager",
    "get_mcp_manager": "tools.mcp.manager",
    "shutdown_all_managers": "tools.mcp.manager",
    "current_registry_scope": "tools.mcp.state",
    "drop_legacy_disabled_for_key": "tools.mcp.state",
    "exact_mcp_identifier": "tools.mcp.state",
    "mcp_field": "tools.mcp.state",
    "mcp_server_enabled": "tools.mcp.state",
    "rekey_unscoped_connections": "tools.mcp.state",
    "write_mcp_server_enabled": "tools.mcp.state",
    "capture_connected_servers": "tools.mcp.runtime",
    "connected_mcp_server_names": "tools.mcp.runtime",
    "discovery_pass_lease_seconds": "tools.mcp.runtime",
    "filter_mcp_tools_for_servers": "tools.mcp.runtime",
    "live_mcp_server_names_in_scope": "tools.mcp.runtime",
    "get_live_mcp_server_if_idle": "tools.mcp.runtime",
    "reconcile_mcp_servers_with_config": "tools.mcp.runtime",
    "reconnect_mcp_server": "tools.mcp.runtime",
    "refresh_live_mcp_server_tools": "tools.mcp.runtime",
    "shutdown_mcp_servers": "tools.mcp.runtime",
    "visible_mcp_server_names": "tools.mcp.runtime",
    "discover_mcp_tools": "tools.mcp.discovery",
    "get_mcp_status": "tools.mcp.discovery",
    "get_registered_mcp_server_names": "tools.mcp.discovery",
    "has_registered_mcp_tools": "tools.mcp.discovery",
    "is_mcp_tool_parallel_safe": "tools.mcp.discovery",
    "mcp_server_reconnecting": "tools.mcp.discovery",
    "mcp_servers_awaiting_connect": "tools.mcp.discovery",
    "mcp_servers_not_connected": "tools.mcp.discovery",
    "probe_mcp_server_tools": "tools.mcp.discovery",
    "register_mcp_servers": "tools.mcp.discovery",
    "retry_mcp_connections_now": "tools.mcp.discovery",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(target)
    return getattr(mod, name)
