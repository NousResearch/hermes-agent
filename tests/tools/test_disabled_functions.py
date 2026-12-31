"""``tools.disabled_functions``: single tools removed while the rest of their toolset stays (#31375)."""

import json

import pytest

from tools import calls, toolsets


@pytest.fixture
def disable(tmp_path, monkeypatch):
    """Write ``tools.disabled_functions`` into this test's own config.yaml."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def write(*names):
        (tmp_path / "config.yaml").write_text(json.dumps({"tools": {"disabled_functions": list(names)}}), encoding="utf-8")
    return write


def test_a_disabled_tool_leaves_its_toolset_but_its_siblings_stay(disable):
    assert {"web_search", "web_extract"} <= toolsets._select_tool_names(["web"], None, quiet_mode=True)
    disable("web_extract", "todo")
    after = toolsets._select_tool_names(["web", "todo"], None, quiet_mode=True)
    assert "web_search" in after
    assert not {"web_extract", "todo_list"} & after  # the old name ``todo`` means todo_list


def test_an_agent_never_offers_a_disabled_tool(disable):
    """A real agent: tools it handles itself (clarify, delegate_task) are covered like registry tools."""
    def names():
        from run_agent import AIAgent
        return AIAgent(api_key="test-key", base_url="https://openrouter.ai/api/v1", model="test/model",
                       quiet_mode=True, skip_context_files=True, skip_memory=True).valid_tool_names

    disabled = {"clarify", "delegate_task"}
    before = names()
    assert disabled <= before
    disable(*disabled)
    assert names() == before - disabled


def test_a_refused_call_is_reported_to_plugins_as_blocked(disable, monkeypatch):
    """A plugin can call a tool by name; the refused attempt still reaches ``post_tool_call``."""
    from hermes_cli import lifecycle
    seen = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: name == "post_tool_call")
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda name, **event: seen.append((name, event)) or [])
    disable("web_extract")
    result = json.loads(calls.handle_function_call("web_extract", {"urls": ["https://example.com"]}))
    assert "tools.disabled_functions" in result["error"]
    assert [(name, e["tool_name"], e["status"], e["error_type"]) for name, e in seen] == [
        ("post_tool_call", "web_extract", "blocked", "tool_disabled")]


def test_an_edited_list_rebuilds_the_agent_of_an_open_chat(disable):
    """A CLI chat runs on the config frozen at its start; the list is read live, so it must still count."""
    from gateway.run import GatewayRunner
    frozen = {"tools": {"disabled_functions": []}}
    before = GatewayRunner._extract_cache_busting_config(frozen)
    disable("web_extract")
    assert GatewayRunner._extract_cache_busting_config(frozen) != before


def test_a_bot_chat_does_not_add_a_disabled_message_agent_back(disable, monkeypatch):
    from types import SimpleNamespace
    from bots import roster_probe
    from tools import message_agent_tool
    monkeypatch.setattr(roster_probe, "is_bot_mode_managed", lambda *_: True)
    monkeypatch.setattr(message_agent_tool, "_session_title", lambda _agent: roster_probe.BOT_CHAT_TITLE)
    agent = SimpleNamespace(tools=[], valid_tool_names=set())
    assert message_agent_tool.message_agent_authorized(agent)
    disable("message_agent")
    assert not message_agent_tool.ensure_message_agent_tool(agent) and not agent.tools


def test_plugin_dispatch_tool_refuses_a_disabled_tool(disable, tmp_path):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
    target = tmp_path / "out.txt"
    disable("write_file")
    ctx = PluginContext(PluginManifest(name="probe", source="user"), PluginManager())
    result = ctx.dispatch_tool("write_file", {"path": str(target), "content": "hi"})
    assert "tools.disabled_functions" in json.loads(result)["error"] and not target.exists()
