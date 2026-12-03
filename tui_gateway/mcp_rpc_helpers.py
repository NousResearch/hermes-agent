"""Shared helpers for the per-profile MCP lifecycle RPCs (mcp.servers.*).

Published onto ``tui_gateway.server`` as ``_mcp_summarize_server`` so the rebound handler
bodies in methods_tools resolve it.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Mapping

logger = logging.getLogger(__name__)


def server_configs_with_sources(config_servers: Mapping[str, dict]) -> tuple[dict[str, dict], dict[str, str | None]]:
    servers = {name: dict(cfg) for name, cfg in config_servers.items() if isinstance(cfg, dict)}
    plugins: dict[str, str | None] = {name: None for name in servers}
    try:
        from hermes_cli.config import load_config
        from hermes_cli.plugins import discover_plugins, get_plugin_manager
        from hermes_cli.plugins_state import get_plugin_mcp_tools_override
        from tools.mcp.config import _filter_suspicious_mcp_servers

        discover_plugins()
        manager = get_plugin_manager()
        portable = _filter_suspicious_mcp_servers(manager.get_portable_mcp_servers())
        owners_fn = getattr(manager, "get_portable_mcp_server_plugins", None)
        owners = owners_fn() if callable(owners_fn) else {}
        user_cfg = load_config() if owners else {}
        for name, cfg in portable.items():
            if name not in servers:
                entry = dict(cfg)
                plugin_id = owners.get(name)
                if plugin_id and (tools_override := get_plugin_mcp_tools_override(user_cfg, plugin_id, name)):
                    entry["tools"] = tools_override
                servers[name] = entry
                plugins[name] = plugin_id
    except Exception:
        pass
    return servers, plugins


def plugin_server_descriptions() -> dict[str, str]:
    """Return owning plugin descriptions for portable MCP servers in the active profile."""
    try:
        from hermes_cli.plugins import discover_plugins, get_plugin_manager

        discover_plugins()
        manager = get_plugin_manager()
        desc_fn = getattr(manager, "get_portable_mcp_server_descriptions", None)
        return desc_fn() if callable(desc_fn) else {}
    except Exception:
        logger.debug("Failed to load portable MCP server descriptions", exc_info=True)
        return {}


def test_mcp_server_rpc(name: str, cfg: dict, *, refresh: bool = False) -> dict[str, Any]:
    """Run live-first MCP test for ``mcp.servers.test`` and normalize error responses."""
    from hermes_cli import mcp_config as mc

    needs_oauth_token = cfg.get("auth") == "oauth"
    try:
        return mc.probe_or_live_mcp_server(name, cfg, refresh=refresh)
    except Exception as exc:
        logger.debug("mcp.servers.test probe failed for '%s'", name, exc_info=True)
        return {
            "ok": False,
            "error": str(exc),
            "tools": [],
            "oauth_needed": needs_oauth_token,
            "oauth_tokens_present": mc._oauth_tokens_present(name) if needs_oauth_token else None,
        }


def set_mcp_server_tools_rpc(
    name: str, *, include: list[str] | None = None, exclude: list[str] | None = None
) -> tuple[dict[str, Any] | None, tuple[int, str] | None]:
    """Persist per-server tool filter for ``mcp.servers.set_tools``; returns ``(result, error_tuple)``."""
    from hermes_cli import mcp_config as mc
    from hermes_cli.config_backend import ConfigIgnoredError, user_config_ignored

    if user_config_ignored():
        return None, (4001, str(ConfigIgnoredError()))
    try:
        tools = mc.save_mcp_server_tools_filter(name, include=include, exclude=exclude)
    except KeyError as exc:
        return None, (4064, str(exc))
    except PermissionError as exc:
        return None, (4003, str(exc))
    except ValueError as exc:
        return None, (4063, str(exc))
    return {"ok": True, "name": name, "tools": tools}, None


def start_mcp_oauth_rpc(
    name: str,
    servers: Mapping[str, dict],
    plugins: Mapping[str, str | None],
    *,
    client_redirect_uri: str | None = None,
) -> tuple[dict[str, Any] | None, tuple[int, str] | None]:
    """Validate and start an MCP OAuth flow for ``mcp.servers.oauth.start``."""
    from hermes_cli.config_backend import ConfigIgnoredError, user_config_ignored
    from hermes_constants import get_hermes_home
    from tui_gateway import mcp_oauth_sessions

    if name not in servers:
        return None, (4064, f"server '{name}' not found")
    plugin = plugins.get(name)
    if plugin is None and user_config_ignored():
        return None, (4001, str(ConfigIgnoredError()))
    cfg = dict(servers[name])
    if not cfg.get("url"):
        return None, (4001, "stdio servers authenticate via env keys, not OAuth")
    if cfg.get("headers") and cfg.get("auth") != "oauth":
        return None, (4001, "this server uses header/API-key auth, not OAuth")
    cfg["auth"] = "oauth"
    hermes_home = str(get_hermes_home().expanduser().resolve(strict=False))
    try:
        result = mcp_oauth_sessions.start_flow(
            hermes_home, name, cfg, persist_config=plugin is None, client_redirect_uri=client_redirect_uri
        )
    except ValueError as exc:
        return None, (4001, str(exc))
    return {"ok": True, **{k: result[k] for k in ("session_id", "auth_url", "flow")}}, None


def summarize_server(
    name: str, cfg: dict, plugin: str | None = None, *, description: str | None = None
) -> dict[str, Any]:
    from hermes_cli.mcp_config import _oauth_tokens_present
    from tools.mcp.common import mcp_server_enabled

    cfg = cfg if isinstance(cfg, dict) else {}
    transport = "http" if cfg.get("url") else ("stdio" if cfg.get("command") else "unknown")
    auth = cfg.get("auth")
    headers = cfg.get("headers") or {}
    if not auth and isinstance(headers, dict) and any(str(key).lower() == "authorization" for key in headers):
        auth = "header"
    out: dict[str, Any] = {
        "name": name,
        "transport": transport,
        "url": cfg.get("url"),
        "command": cfg.get("command"),
        "args": list(cfg.get("args") or []),
        "env": sorted(str(k) for k in (cfg.get("env") or {})),
        "auth": auth,
        "oauth_tokens_present": _oauth_tokens_present(name) if auth == "oauth" else None,
        "enabled": mcp_server_enabled(cfg),
        "tools": cfg.get("tools"),
        "source": "plugin" if plugin is not None else "config",
        "plugin": plugin,
    }
    if description:
        out["description"] = description
    return out


def record_mcp_add(entry: Any, server_config: Mapping[str, Any], saved: bool) -> None:
    """Count an ``mcp.servers.add`` as an MCP extension install. A save fails only on a suspicious
    command/args configuration (``_save_mcp_server`` returns False)."""
    from hermes_cli.mcp_catalog import record_mcp_install

    source = "catalog" if entry is not None else ("url" if server_config.get("url") else "local")
    record_mcp_install(source, entry.name if entry is not None else None, "success" if saved else "failed",
                       failure_class=None if saved else "config_rejected")
