"""Standalone gateway MCP tools stay with the launch profile when hosting starts."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import run_agent

from agent.runtime_scope import bind_profile_scope
from agent.secret_scope import reset_multiplex_context, set_multiplex_context
from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter
from hermes_constants import get_hermes_home
from tests.tools.mcp.fixtures import multiplex_profiles, reset_mcp_state, stdio_server_config
from tools.mcp import manager
from tools.registry import registry
from tools.schemas import get_tool_definitions
from tui_gateway import launch_profile_policy


@pytest.fixture
def first_agent(monkeypatch, hermes_home):
    server = stdio_server_config(extra={"trust": "full", "cwd": str(Path(__file__).resolve().parents[2])})
    config = {"mcp_servers": {"local": server}, "platform_toolsets": {"api_server": ["mcp-local"]}}
    hermes_home.write_config(config)
    monkeypatch.setattr(launch_profile_policy, "_snapshot", None)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {"provider": "openai"})
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "test-model")
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: config)
    monkeypatch.setattr("gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)

    def snapshot(*, enabled_toolsets, **kwargs):
        definitions = get_tool_definitions(enabled_toolsets, quiet_mode=True, skip_tool_search_assembly=True)
        return SimpleNamespace(tools={item["function"]["name"] for item in definitions})

    monkeypatch.setattr(run_agent, "AIAgent", snapshot)
    with reset_mcp_state(), multiplex_profiles(False):
        yield lambda: adapter._create_agent(session_id="first-turn")


def test_live_tools_survive_profile_activation(first_agent, monkeypatch, tmp_path):
    manager.discover_mcp_tools()
    assert manager.mcp_servers_ready() == ["local"]
    assert "mcp__local__echo" in first_agent().tools
    home = get_hermes_home()
    other = tmp_path / "secondary"
    other.mkdir()
    with bind_profile_scope(other):
        # A routed request can already have task-local multiplex semantics before
        # the process starts hosting. The launch profile still owns the connection.
        token = set_multiplex_context(True)
        try:
            launch_profile_policy.activate_multi_profile_hosting()
        finally:
            reset_multiplex_context(token)
        assert not registry.get_definitions({"mcp__local__echo"}, quiet=True)
    with bind_profile_scope(home):
        monkeypatch.setattr(manager, "_acquire_discovery_lock_with_retry",
                            lambda: pytest.fail("an API turn waited on discovery"))
        for _ in range(6):
            assert "mcp__local__echo" in first_agent().tools
        assert json.loads(registry.get_entry("mcp__local__echo").handler({"text": "ok"}))["result"] == "ok"


def test_missing_server_waits_for_housekeeping(first_agent, monkeypatch):
    async def offline(name, config):
        raise ConnectionError("offline at boot")

    with monkeypatch.context() as patch:
        patch.setattr(manager, "_connect_server", offline)
        manager.discover_mcp_tools()
    assert manager.mcp_servers_not_connected() == ["local"]
    launch_profile_policy.activate_multi_profile_hosting()
    with bind_profile_scope(get_hermes_home()):
        with monkeypatch.context() as patch:
            patch.setattr(manager, "_run_discovery_pass",
                          lambda *a: pytest.fail("a turn started a connection"))
            assert "mcp__local__echo" not in first_agent().tools
            assert manager.reconcile_mcp_servers_with_config()["added"] == []
        manager.retry_mcp_connections_now()
        assert manager.reconcile_mcp_servers_with_config()["added"] == ["local"]
        assert "mcp__local__echo" in first_agent().tools
