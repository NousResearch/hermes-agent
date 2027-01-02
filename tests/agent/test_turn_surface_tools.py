"""A HUD turn sends ``computer_use`` directly; every other turn of the same chat sends what it always did.

A real agent over a loopback provider: the assertions are on the tools[] each request carried.
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import turn_surface_tools as surface_tools
from agent.prompt_builder import hud_surface_note
from gateway.session_surface import arm_surface_turn, surface_turn_scope
from run_agent import AIAgent
from tests.fakes.fake_llm_provider import FakeLLMServer, Text, ToolCall, write_hermes_home
from tools.registry import discover_builtin_tools, invalidate_check_fn_cache, registry


@pytest.fixture
def desktop_calls(monkeypatch):
    """``computer_use`` as installed: available, with its handler recording instead of driving a screen."""
    discover_builtin_tools()
    entry, calls = registry.get_entry("computer_use"), []
    monkeypatch.setattr(entry, "check_fn", lambda: True)
    monkeypatch.setattr(entry, "handler", lambda args, **_: calls.append(args) or json.dumps({"ok": True}))
    invalidate_check_fn_cache()
    yield calls
    invalidate_check_fn_cache()


def _agent(home, url, toolsets):
    return AIAgent(
        model="fake-model", provider="custom", base_url=url, api_key="sk-fake-e2e", quiet_mode=True,
        skip_context_files=True, skip_memory=True, enabled_toolsets=toolsets, platform="desktop")


def _names(tools):
    return [tool["function"]["name"] for tool in tools]


def test_only_the_submitted_hud_turn_sends_computer_use(tmp_path, monkeypatch, desktop_calls):
    replies = [Text("one"), ToolCall("computer_use", {"action": "list_apps"}), Text("two"),
               *(Text(str(n)) for n in range(6))]
    live = {"surface": "voice-live", "voice_context": "User: this one"}
    with FakeLLMServer(replies) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, server.base_url, ["file", "computer_use", "desktop_ui"])
        own_tools, own_names, history, notes = agent.tools, set(agent.valid_tool_names), None, []
        for surface in ({}, {"surface": "hud"}, {"surface": "hud", "voice_turn": True}, "wake", {},
                        live, live | {"hud_origin": True}, live):
            if surface != "wake":  # a wake that arms nothing must not inherit the HUD turn before it
                with surface_turn_scope(surface):
                    arm_surface_turn(agent)
                notes.append(agent._gateway_turn_context_notes)
            history = agent.run_conversation("what is this?", conversation_history=history)["messages"]
        sent = [request["tools"] for request in server.main_requests()]

    window, hud, hud_after_tool, hud_spoken, wake, window_again, live_app, live_hud, live_app_again = sent
    assert "computer_use" not in _names(window) and "tool_call" in _names(window)
    assert window == wake == window_again == live_app == live_app_again
    assert hud == hud_after_tool == hud_spoken == live_hud
    assert notes[4] == notes[5] == notes[6] != "", "where a live request was spoken changes no words the model reads"
    assert hud[:-1] == window and _names(hud)[-1] == "computer_use"
    assert desktop_calls == [{"action": "list_apps"}]
    called = [call["function"]["name"] for row in history for call in row.get("tool_calls") or ()]
    assert called == ["computer_use"], "a direct call, not one rewritten into tool_call"
    assert agent.tools is own_tools and agent.valid_tool_names == own_names, "the session's own tools never move"
    # The existing note, unchanged but for its last sentence: only the tool still deferred is bridged.
    kit = {"read_window_below", "computer_use", "desktop_preview"}
    before = hud_surface_note({"tool_call"}, kit)
    assert notes[1] == notes[2] == before.replace(
        "Call read_window_below and computer_use through", "Call read_window_below through") != before


@pytest.mark.parametrize("toolsets, config", [
    (["file", "session_search"], ""),  # not enabled for this session
    (["file", "computer_use"], "tools:\n  tool_search:\n    defer: []\n"),  # already direct
])
def test_a_hud_turn_changes_nothing_without_a_deferred_computer_use(
        tmp_path, monkeypatch, desktop_calls, toolsets, config):
    with FakeLLMServer([Text("one"), Text("two")]) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url, extra_config=config)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent, history = _agent(home, server.base_url, toolsets), None
        for surface in ({}, {"surface": "hud"}):
            with surface_turn_scope(surface):
                arm_surface_turn(agent)
            history = agent.run_conversation("hi", conversation_history=history)["messages"]
        window, hud = [request["tools"] for request in server.main_requests()]
    assert hud == window
    assert _names(hud).count("computer_use") == (1 if config else 0)


@pytest.mark.parametrize("surface", [{"surface": "hud"}, {"surface": "voice-live", "hud_origin": True}])
def test_a_hud_turn_keeps_computer_use_direct_through_compaction(tmp_path, monkeypatch, desktop_calls, surface):
    history = [{"role": role, "content": f"{role} {n} " + "words " * 1500} for n in range(12) for role in ("user", "assistant")]
    look = ToolCall("computer_use", {"action": "list_apps"})
    with FakeLLMServer([look, look, Text("done"), Text("app")]) as server:
        server.push_aux(*[Text("## Goal\nSteps.")] * 4)
        home = write_hermes_home(tmp_path / ".hermes", server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent, compactions = _agent(home, server.base_url, ["file", "computer_use"]), []
        agent.context_compressor.prepared_compaction = None  # summarized inside the turn, not ahead of it
        compress = agent._compress_context
        monkeypatch.setattr(agent, "_compress_context", lambda *a, **k: compactions.append(k) or compress(*a, **k))
        # The provider reports a full context after the first call: the turn compacts before its second one.
        server.prompt_tokens_fn = lambda body: 120_000 if len(server.main_requests()) == 1 else 100
        with surface_turn_scope(surface):
            arm_surface_turn(agent)
        history = agent.run_conversation("what is this?", conversation_history=history)["messages"]
        with surface_turn_scope({}):
            arm_surface_turn(agent)
        agent.run_conversation("thanks", conversation_history=history)
        first, after_compaction, last, window = server.main_requests()
    assert compactions and len(after_compaction["messages"]) < len(first["messages"])
    assert first["tools"] == after_compaction["tools"] == last["tools"]
    assert first["tools"][:-1] == window["tools"] and _names(first["tools"])[-1] == "computer_use"
    assert len(desktop_calls) == 2


@pytest.mark.parametrize("host", [SimpleNamespace(), object.__new__(AIAgent)], ids=["not-an-agent", "bare-agent"])
def test_a_host_without_a_hud_turn_gets_its_own_tools_back(host):
    """Turn helpers run on hosts far smaller than a built agent, some with no tool fields at all."""
    surface_tools.mark_hud_turn(host, False)
    surface_tools.bind_turn_tools(host)
    surface_tools.rebind_turn_tools(host)
    assert surface_tools.pending_turn_tool_names(host) == set()
    for own in (None, [], [{"function": {"name": "read_file"}}]):
        assert surface_tools.request_tools(host, own) is own
    for names in (None, set(), {"read_file"}):
        assert surface_tools.request_tool_names(host, names) is names
