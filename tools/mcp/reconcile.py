from __future__ import annotations

import asyncio
import logging
from typing import Any

from tools.mcp import config as _config
from tools.mcp import lifecycle as _lifecycle
from tools.mcp import registration as _registration
from tools.mcp.common import _core, _resolve_tool_timeout, mcp_server_enabled
from tools.mcp.schema import transport_identity_digest, view_policy_digest
from tools.mcp.scope import _key_name, _key_scope

logger = logging.getLogger("tools.mcp.client")


def _commit_view_policy_update(name: str, key: Any, srv: Any, new_cfg: dict[str, Any], scope: Any) -> bool:
    from tools.registry import registry  # health: allow PLC0415 -- avoid registry<->mcp import cycle

    if getattr(srv, "_tools", None) is None or getattr(srv, "session", None) is None:
        return False
    old_registered = set(getattr(srv, "_registered_tool_names", ()))
    old_timeout = getattr(srv, "tool_timeout", None)
    srv.tool_timeout = _resolve_tool_timeout(new_cfg)
    try:
        new_registered = _registration._register_server_tools(name, srv, new_cfg)
    except Exception:
        if old_timeout is not None:
            srv.tool_timeout = old_timeout
        raise
    dropped = old_registered - set(new_registered)
    with _core._lock:
        shared_scopes = set(_core._server_tool_scopes.get(key, ()))
    shared_elsewhere = bool(shared_scopes - {scope})
    for stale_tool in dropped:
        registry.deregister(stale_tool, scope=scope)
        if not shared_elsewhere:
            _registration._forget_mcp_tool_server(stale_tool)
    srv._registered_tool_names = (
        sorted(old_registered | set(new_registered)) if shared_elsewhere else new_registered
    )
    srv._config = new_cfg
    logger.info("MCP server '%s': hot-applied updated tool/policy config without reconnecting", name)
    return True


def _apply_view_policy_update(name: str, key: Any, srv: Any, new_cfg: dict[str, Any], scope: Any) -> bool:
    from tools.mcp import loop as _loop  # health: allow PLC0415 -- avoid loop<->reconcile cycle

    refresh_lock = getattr(srv, "_refresh_lock", None)
    if refresh_lock is not None and _loop._running_loop() is not None:
        async def _serialized() -> bool:
            async with refresh_lock:
                return _commit_view_policy_update(name, key, srv, new_cfg, scope)

        return bool(_loop._run_on_mcp_loop(_serialized, timeout=15.0))
    return _commit_view_policy_update(name, key, srv, new_cfg, scope)


def reconcile_mcp_servers_with_config() -> dict[str, list[str]]:
    from tools.mcp import discovery as _discovery  # health: allow PLC0415 -- avoid discovery<->reconcile cycle

    with _discovery._owner_secret_scope():
        servers = _config._load_mcp_config()
    wanted = {name for name, cfg in servers.items() if mcp_server_enabled(cfg)}
    scope = _core._mcp_registry_scope()
    with _core._lock:
        owned = [key for key, owner in _core._server_scope_keys.items() if owner == scope]
        live_by_name = {_key_name(key): (key, _core._servers[key]) for key in owned if key in _core._servers}
        connecting = {_key_name(key) for key in owned if key in _core._server_connecting}
        lazy_in_scope = {
            key: cfg for key, cfg in _core._lazy_server_configs.items()
            if _key_scope(key) == scope
        }
    lazy = {
        key for key, saved_cfg in lazy_in_scope.items()
        if (name := _key_name(key)) not in wanted
        or (
            isinstance(saved_cfg, dict)
            and (
                transport_identity_digest(saved_cfg) != transport_identity_digest(servers[name])
                or view_policy_digest(saved_cfg) != view_policy_digest(servers[name])
            )
        )
    }
    live = set(live_by_name)
    stale = sorted(live - wanted)
    changed = sorted(
        name for name in (live & wanted)
        if (live_cfg := getattr(live_by_name[name][1], "_config", None))
        and isinstance(live_cfg, dict)
        and transport_identity_digest(live_cfg) != transport_identity_digest(servers[name])
    )
    policy_changed = sorted(
        name for name in ((live & wanted) - set(changed))
        if (live_cfg := getattr(live_by_name[name][1], "_config", None))
        and isinstance(live_cfg, dict)
        and view_policy_digest(live_cfg) != view_policy_digest(servers[name])
    )
    policy_needs_teardown: list[str] = []
    for name in policy_changed:
        key, srv = live_by_name[name]
        try:
            if not _apply_view_policy_update(name, key, srv, servers[name], scope):
                policy_needs_teardown.append(name)
        except Exception:
            logger.warning("MCP server '%s': hot policy update failed; restarting server", name, exc_info=True)
            policy_needs_teardown.append(name)
    teardown = sorted(set(stale) | set(changed) | set(policy_needs_teardown))
    if teardown:
        logger.info("MCP server(s) %s removed, disabled, or config changed; disconnecting", ", ".join(teardown))
        _lifecycle.shutdown_mcp_servers(scope=scope, names=set(teardown))
    for key in lazy:
        _discovery._forget_lazy_server(key)
    added = _discovery._awaiting_connect(wanted, scope)
    if added:
        _discovery.discover_mcp_tools()
    elif teardown:
        _lifecycle._reregister_orphaned_adopters()
    return {
        "removed": teardown + sorted(_key_name(k) for k in lazy),
        "added": added,
        "pending": sorted(connecting - wanted),
    }


def refresh_live_mcp_server_tools() -> None:
    from tools.mcp import loop as _loop  # health: allow PLC0415 -- avoid loop<->reconcile cycle

    scope = _core._mcp_registry_scope()
    with _core._lock:
        live = [
            srv for key, srv in _core._servers.items()
            if _core._server_scope_keys.get(key) == scope
            and getattr(srv, "session", None) is not None
            and callable(getattr(srv, "_refresh_tools", None))
        ]
    if not live or _loop._running_loop() is None:
        return

    async def _refresh_all() -> None:
        await asyncio.gather(*(srv._refresh_tools() for srv in live), return_exceptions=True)

    try:
        _loop._run_on_mcp_loop(_refresh_all, timeout=30.0)
    except Exception:
        logger.debug("MCP live tool refresh skipped", exc_info=True)
