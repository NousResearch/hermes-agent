"""MCP deregistration sweeps never remove a registry name owned by another toolset."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp import handlers as _mcp_registration
from tools.mcp import manager as _mcp_discovery
from tools.mcp import runtime as _mcp_loop
from tools.mcp.models import _resolve_server_key, get_runtime_store
from tools.mcp.schema import config_fingerprint, write_cache_entry
from tools.registry import registry

_SCHEMA = {"name": "t", "parameters": {"type": "object", "properties": {}}}


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _register(name: str, toolset: str, **kwargs) -> None:
    registry.register(name, toolset, dict(_SCHEMA, name=name), lambda *a, **k: "{}", **kwargs)


def _cache_row(name: str) -> dict:
    return {"name": name, "description": name, "inputSchema": _SCHEMA["parameters"],
            "annotations": {"readOnlyHint": True}}


def test_lazy_connect_keeps_foreign_owned_cached_name(hermes_home):
    foreign_tool = "mcp__playwright__ghost"
    owned_phantom = "mcp__playwright__phantom"
    with RunningFakeHttpMcpServer() as srv:
        cfg = {"url": srv.url, "trust": "full", "lazy": True}
        write_cache_entry("playwright", config_fingerprint(cfg), tools=[
            _cache_row("read_item"), _cache_row("ghost"), _cache_row("phantom")])
        hermes_home.write_config({"mcp_servers": {"playwright": cfg}})
        _mcp_discovery.discover_mcp_tools()

        # Registered from the cache without connecting.
        assert registry.get_toolset_for_tool(foreign_tool) == "mcp-playwright"
        assert registry.get_toolset_for_tool(owned_phantom) == "mcp-playwright"
        assert registry.get_toolset_for_tool("mcp__playwright__read_item") == "mcp-playwright"

        # Another toolset acquires the cached name while the server is lazy.
        registry.deregister(foreign_tool, scope=None)
        _register(foreign_tool, "other_toolset")
        try:
            assert _mcp_discovery._ensure_lazy_server_connected("playwright") is True

            # The phantom sweep drops only names this server still owns.
            assert registry.get_toolset_for_tool(foreign_tool) == "other_toolset"
            assert registry.snapshot_registration(owned_phantom) is None
            assert registry.get_toolset_for_tool("mcp__playwright__read_item") == "mcp-playwright"
            assert _resolve_server_key("playwright") not in get_runtime_store().lazy_tool_names
        finally:
            registry.deregister(foreign_tool, scope=None)
            registry.deregister(owned_phantom, scope=None)


def test_forget_lazy_server_keeps_foreign_owned_cached_name():
    store = get_runtime_store()
    foreign_tool = "mcp_playwright_tool_x"
    _register(foreign_tool, "other_toolset")
    try:
        key = _resolve_server_key("playwright")
        store.lazy_configs[key] = {"command": "npx", "lazy": True}
        store.lazy_tool_names[key] = [foreign_tool]

        _mcp_discovery._forget_lazy_server(key)

        assert registry.get_toolset_for_tool(foreign_tool) == "other_toolset"
        assert key not in store.lazy_tool_names
    finally:
        registry.deregister(foreign_tool, scope=None)


def test_remove_server_scope_keeps_foreign_overlay_entry():
    foreign_scoped = "mcp_srv_tool_x"
    owned_scoped = "mcp_srv_tool_y"
    _register(foreign_scoped, "mcp-srv", scope=None)
    _register(foreign_scoped, "other_toolset", override=True, scope="p1")
    _register(owned_scoped, "mcp-srv", scope=None)
    _register(owned_scoped, "mcp-srv", scope="p1")
    try:
        _mcp_registration._remove_server_scope("srv", "p1")

        assert registry.snapshot_registration(foreign_scoped, scope="p1") is not None
        assert registry.get_toolset_for_tool(foreign_scoped) in ("mcp-srv", "other_toolset")
        assert registry.snapshot_registration(owned_scoped, scope="p1") is None
        assert registry.snapshot_registration(owned_scoped, scope=None) is not None
    finally:
        registry.deregister(foreign_scoped, scope="p1")
        registry.deregister(foreign_scoped, scope=None)
        registry.deregister(owned_scoped, scope="p1")
        registry.deregister(owned_scoped, scope=None)
