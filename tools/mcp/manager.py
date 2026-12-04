"""Per-profile MCPManager facade keyed by canonical HERMES_HOME."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

from agent.runtime_scope import bind_profile_scope
from hermes_constants import get_hermes_home, hermes_home_key
from tools.mcp import discovery as _discovery
from tools.mcp import runtime as _runtime
from tools.mcp.state import current_registry_scope

_managers_lock = threading.Lock()
_managers: dict[str, MCPManager] = {}


class MCPManager:
    """Profile-scoped entry point for MCP discovery, status, reconcile, wake, and shutdown."""

    def __init__(self, home: Path) -> None:
        self.home: Path = home.expanduser().resolve(strict=False)
        self.scope_key: str = hermes_home_key(self.home)

    @contextmanager
    def _bound_home(self) -> Iterator[None]:
        if hermes_home_key(get_hermes_home()) == self.scope_key:
            yield
            return
        with bind_profile_scope(self.home):
            yield

    def status(
        self,
        servers: Mapping[str, dict[str, Any]] | None = None,
        *,
        include_runtime: bool = True,
    ) -> list[dict[str, Any]]:
        with self._bound_home():
            return _discovery.get_mcp_status(
                dict(servers) if servers is not None else None,
                include_runtime=include_runtime,
            )

    def connected_names(self) -> set[str]:
        with self._bound_home():
            return _runtime.owned_mcp_server_names(current_registry_scope())

    def discover(self, allowed_names: list[str] | None = None) -> list[str]:
        with self._bound_home():
            return _discovery.discover_mcp_tools(allowed_mcp_names=allowed_names)

    def retry_connections_now(self) -> None:
        with self._bound_home():
            _discovery.retry_mcp_connections_now()

    def reconcile(self) -> dict[str, list[str]]:
        with self._bound_home():
            return _runtime.reconcile_mcp_servers_with_config()

    def wake_disconnected(self, *, timeout: float = 15.0) -> list[str]:
        with self._bound_home():
            return _runtime.wake_disconnected_mcp_servers(timeout=timeout)

    def refresh_tools(self) -> None:
        with self._bound_home():
            _runtime.refresh_live_mcp_server_tools()

    def reconnect(self, server_name: str) -> bool:
        with self._bound_home():
            return _runtime.reconnect_mcp_server(server_name)

    def shutdown(self, *, names: Optional[set[str]] = None, timeout: float = 15.0) -> None:
        with self._bound_home():
            scope = current_registry_scope()
            target_names = names
            if scope is None and target_names is None:
                target_names = _runtime.owned_mcp_server_names(None)
                if not target_names:
                    return
            _runtime.shutdown_mcp_servers(scope=scope, names=target_names, timeout=timeout)


def get_mcp_manager(home: str | Path | None = None) -> MCPManager:
    """Return the cached ``MCPManager`` for ``home`` (defaulting to the active profile home)."""
    resolved = (Path(home) if home is not None else get_hermes_home()).expanduser().resolve(strict=False)
    key = hermes_home_key(resolved)
    with _managers_lock:
        mgr = _managers.get(key)
        if mgr is None:
            mgr = MCPManager(resolved)
            _managers[key] = mgr
        return mgr


def shutdown_all_managers(*, timeout: float = 15.0) -> None:
    """Shut down every active MCP server across all profiles and clear cached managers."""
    _runtime.shutdown_mcp_servers(timeout=timeout)
    with _managers_lock:
        _managers.clear()
