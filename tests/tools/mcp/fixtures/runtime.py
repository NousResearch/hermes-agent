from __future__ import annotations

import asyncio
from contextlib import contextmanager
from typing import Iterator

from tools.mcp.auth.coordinator import reset_manager_for_tests
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import shutdown_mcp_servers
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
            "error_counts",
            "breaker_opened_at",
            "errors_all_application",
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
