from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
from pathlib import Path
from typing import Any, Iterator

from agent.secret_scope import is_multiplex_active, set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.waiting import wait_until
from tools.mcp import models as mcp_models
from tools.mcp import policy as mcp_policy
from tools.mcp.auth.coordinator import reset_manager_for_tests
from tools.mcp.manager import discover_mcp_tools
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import reconnect_mcp_server, shutdown_mcp_servers
from tools.mcp.transport import reset_osv_cache_for_tests
from tools.registry import registry


@contextmanager
def reset_mcp_state() -> Iterator[None]:
    """Ensure clean MCP runtime and registry state before and after a test."""
    _clear_all()
    try:
        yield
    finally:
        _clear_all()


def _clear_all() -> None:
    try:
        shutdown_mcp_servers()
    except Exception:
        pass
    try:
        reset_manager_for_tests()
    except Exception:
        pass
    try:
        reset_osv_cache_for_tests()
    except Exception:
        pass
    # The per-chat spend ledger is process-global and keyed by (server, session): a test that
    # charges a server outside any session leaves its total for the next test reusing that name.
    with mcp_policy._lock:
        mcp_policy._spent.clear()
        mcp_policy._ask_locks.clear()
        mcp_policy._unscoped_moved_to = None
    store = get_runtime_store()
    with store.lock:
        for attr in (
            "servers",
            "scope_keys",
            "tool_scopes",
            "adopted_identities",
            "connecting",
            "connect_errors",
            "orphaned_adopters",
            "lazy_configs",
            "lazy_fingerprints",
            "lazy_tool_names",
            "connect_retry_after",
            "connect_failures",
            "connect_retry_identity",
            "error_counts",
            "breaker_opened_at",
            "errors_all_application",
            "breaker_application_tool",
            "trust_levels",
            "tool_read_only_hints",
            "cost_policies",
            "parallel_safe",
            "tool_server_names",
        ):
            getattr(store, attr).clear()
    for toolset in list(registry.get_registered_toolset_names()):
        if toolset.startswith("mcp-"):
            for name in list(registry.get_tool_names_for_toolset(toolset)):
                registry.deregister(name)


def run_async(coro):
    return asyncio.run(coro)


def call_mcp_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    raw = registry.dispatch(name, args or {})
    return json.loads(raw)


def get_server_entry(server_name: str) -> tuple[Any, Any]:
    store = get_runtime_store()
    with store.lock:
        return next(
            (k, s) for k, s in store.servers.items() if (k[1] if isinstance(k, tuple) else k) == server_name
        )


@contextmanager
def scoped_home(home: Path) -> Iterator[None]:
    tok = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(tok)


@contextmanager
def multiplex_profiles(enabled: bool = True) -> Iterator[None]:
    prev = is_multiplex_active()
    set_multiplex_active(enabled)
    try:
        yield
    finally:
        set_multiplex_active(prev)


def force_park_http_server(
    server_name: str,
    task_obj: Any,
    tool_name: str | None = None,
    *,
    owner_home: Path | None = None,
) -> None:
    """Force a connected MCP HTTP server into a transient parked state and wait for deregistration."""
    target_tool = tool_name or f"mcp__{server_name}__read_item"
    task_obj._session_proven = False
    task_obj._reconnect_retries = mcp_models._MAX_RECONNECT_RETRIES

    def _trigger() -> None:
        assert reconnect_mcp_server(server_name)
        wait_until(
            lambda: task_obj._was_parked
            and task_obj.session is None
            and registry.get_entry(target_tool) is None,
            timeout=5.0,
            what=f"{server_name} parked and deregistered {target_tool}",
        )

    if owner_home is not None:
        with scoped_home(owner_home):
            _trigger()
    else:
        _trigger()


def connect_shared_http_server(
    tmp_path: Path,
    owner_yaml: str,
    adopter_yaml: str,
    *,
    prefix: str,
    server_name: str = "shared",
    owner_env: str | None = None,
    adopter_env: str | None = None,
) -> tuple[Path, Path, str, Any, Any]:
    """Create owner/adopter profile homes, discover MCP tools in both, and return
    ``(owner_home, adopter_home, adopter_scope, server_key, task_obj)``."""
    owner_home = tmp_path / f"owner_{prefix}"
    adopter_home = tmp_path / f"adopter_{prefix}"
    owner_home.mkdir()
    adopter_home.mkdir()
    (owner_home / "config.yaml").write_text(owner_yaml, encoding="utf-8")
    (adopter_home / "config.yaml").write_text(adopter_yaml, encoding="utf-8")
    if owner_env is not None:
        (owner_home / ".env").write_text(owner_env, encoding="utf-8")
    if adopter_env is not None:
        (adopter_home / ".env").write_text(adopter_env, encoding="utf-8")

    with scoped_home(owner_home):
        discover_mcp_tools()
    with scoped_home(adopter_home):
        discover_mcp_tools()
        adopter_scope = mcp_models._mcp_registry_scope()
        assert adopter_scope is not None

    server_key, task_obj = get_server_entry(server_name)
    return owner_home, adopter_home, adopter_scope, server_key, task_obj
