"""MCP deregistration sweeps never remove a registry name owned by another toolset."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.tools.mcp.fixtures import reset_mcp_state
from tools.mcp import handlers as _mcp_registration
from tools.mcp import manager as _mcp_discovery
from tools.mcp import runtime as _mcp_loop
from tools.mcp.models import _resolve_server_key, get_runtime_store
from tools.registry import registry

_SCHEMA = {"name": "t", "parameters": {"type": "object", "properties": {}}}


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _register(name: str, toolset: str, **kwargs) -> None:
    registry.register(name, toolset, dict(_SCHEMA, name=name), lambda *a, **k: "{}", **kwargs)


def _fake_connect(server_name: str, live_tool_names: list[str]):
    store = get_runtime_store()
    key = _resolve_server_key(server_name)
    connected = SimpleNamespace(session=MagicMock(), _registered_tool_names=live_tool_names)

    def _fake_run(coro_or_factory, timeout=30):
        store.servers[key] = connected
        coro = coro_or_factory() if callable(coro_or_factory) else coro_or_factory
        coro.close()
        return list(live_tool_names)

    return key, _fake_run


def test_lazy_connect_keeps_foreign_owned_cached_name():
    store = get_runtime_store()
    foreign_tool = "mcp_playwright_tool_x"
    owned_phantom = "mcp_playwright_tool_z"
    _register(foreign_tool, "other_toolset")
    _register(owned_phantom, "mcp-playwright")
    try:
        key, fake_run = _fake_connect("playwright", ["mcp_playwright_tool_y"])
        store.lazy_configs[key] = {"command": "npx", "lazy": True}
        store.lazy_fingerprints[key] = "stale-fp"
        store.lazy_tool_names[key] = [
            foreign_tool, owned_phantom, "mcp_playwright_tool_y"]

        with patch.object(_mcp_loop, "_ensure_mcp_loop"), \
             patch.object(_mcp_loop, "_run_on_mcp_loop", side_effect=fake_run):
            assert _mcp_discovery._ensure_lazy_server_connected("playwright") is True

        assert registry.get_toolset_for_tool(foreign_tool) == "other_toolset"
        assert registry.snapshot_registration(owned_phantom) is None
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
