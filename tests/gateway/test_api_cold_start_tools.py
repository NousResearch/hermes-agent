"""An API turn must prepare scoped MCP tools before constructing its agent."""

from types import SimpleNamespace

import pytest
import run_agent

from gateway.config import PlatformConfig
from gateway.hosted_room_execution_policy import execution_policy_mapping
from gateway.platforms.api_server import APIServerAdapter
from gateway.session_execution import GatewaySessionAgentMixin
from tools.registry import current_session_tool_scope, session_tool_scope


@pytest.mark.parametrize("room", [False, True])
def test_first_agent_has_selected_mcp_tools_in_its_session_scope(monkeypatch, room):
    servers = {"selected": {"command": "unused"}, "unrelated": {"command": "unused"}}
    config = {"platform_toolsets": {"api_server": ["mcp-selected", "mcp-unrelated"]}, "mcp_servers": servers}
    prepared = {}

    def discover(allowed_mcp_names=None):
        prepared[current_session_tool_scope()] = set(allowed_mcp_names)
        return []

    def create(**kwargs):
        # A schema snapshot taken before scoped discovery permanently loses the tools.
        available = prepared.get(current_session_tool_scope(), set())
        assert "selected" in available
        if room:
            assert "unrelated" not in available
            assert kwargs["max_iterations"] == 7
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr("tools.mcp.manager.discover_mcp_tools", discover)
    monkeypatch.setattr("gateway.session_mcp_tools.discover_mcp_tools", discover)
    monkeypatch.setattr(run_agent, "AIAgent", create)
    monkeypatch.setattr("gateway.run._resolve_runtime_agent_kwargs", lambda: {"provider": "openai"})
    monkeypatch.setattr("gateway.run._resolve_gateway_model", lambda: "test-model")
    monkeypatch.setattr("gateway.run._load_gateway_config", lambda: config)
    monkeypatch.setattr("gateway.run.GatewayRunner._load_fallback_model", staticmethod(lambda: None))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    monkeypatch.setattr(adapter, "_ensure_store", lambda: None)
    options = {}
    if room:
        policy_config = {"platform_toolsets": {"api_server": ["bot_room", "mcp-selected"]},
                         "agent": {"max_turns": 7}, "mcp_servers": servers}
        options = {"room_dispatch": {}, "room_execution_policy": execution_policy_mapping(
            target_profile="default", config=policy_config)}
    with session_tool_scope("cold-api-profile"):
        agent = adapter._create_agent(session_id="first-turn", **options)
        assert set(agent.enabled_toolsets) == prepared["cold-api-profile"]
    assert None not in prepared


def test_standalone_discovery_prepares_the_profile_overlay_and_restores_scope(monkeypatch):
    from hermes_constants import get_hermes_home, hermes_home_key
    from gateway.session_mcp_tools import prepare_scoped_mcp_tools

    observed = []
    monkeypatch.setattr("gateway.session_mcp_tools.discover_mcp_tools",
                        lambda **kw: observed.append(current_session_tool_scope()))
    assert current_session_tool_scope() is None
    prepare_scoped_mcp_tools(["selected"])
    assert observed == [hermes_home_key(get_hermes_home())]
    assert current_session_tool_scope() is None


def test_canonical_turn_prepares_tools_before_freezing_its_cache_signature(monkeypatch):
    prepared = {}

    def discover(allowed_mcp_names=None):
        prepared[current_session_tool_scope()] = set(allowed_mcp_names)

    def cache_keys(config):
        assert prepared.get("canonical-profile") == {"selected"}
        return {"tools.registry_generation": 1}

    runner = SimpleNamespace(
        _extract_cache_busting_config=cache_keys,
        _agent_config_signature=lambda *a, **kw: "prepared-generation",
        _idle_compact_after_for_source=lambda *a: 0,
    )
    ctx = SimpleNamespace(user_config={}, enabled_toolsets=["selected"], source=SimpleNamespace(),
                          interim_assistant_messages_enabled=True, session_key="new-chat", session_id="new-id")
    turn = GatewaySessionAgentMixin()
    turn._ctx, turn._runner = ctx, runner
    turn._skip_context_files = lambda _: False
    turn._cached_sid_is_dead = lambda *a: (None, False)
    turn._current_message_count = lambda: 0
    turn._lookup_cached_agent = lambda *a: SimpleNamespace(agent=None, reused=False, evicted=None)
    turn._build_fresh_agent = lambda *a: SimpleNamespace()
    monkeypatch.setattr("gateway.session_execution.turn_device", lambda _: None)
    monkeypatch.setattr("gateway.session_mcp_tools.discover_mcp_tools", discover)
    with session_tool_scope("canonical-profile"):
        agent, reused = turn._resolve_turn_agent(
            {"model": "test-model", "runtime": {}}, "api_server", "", 7, {}, {})
    assert agent is not None and not reused
    assert None not in prepared
