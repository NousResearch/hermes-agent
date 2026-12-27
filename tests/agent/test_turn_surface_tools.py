"""A HUD turn sends ``computer_use`` directly; every other turn of the same chat sends what it always did.

A real agent over a loopback provider: the assertions are on the tools[] each request carried.
"""
from __future__ import annotations

import json

import pytest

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
    replies = [Text("one"), ToolCall("computer_use", {"action": "list_apps"}), Text("two"), Text("three"),
               Text("four"), Text("five")]
    with FakeLLMServer(replies) as server:
        home = write_hermes_home(tmp_path / ".hermes", server.base_url)
        monkeypatch.setenv("HERMES_HOME", str(home))
        agent = _agent(home, server.base_url, ["file", "computer_use", "desktop_ui"])
        own_tools, own_names, history, notes = agent.tools, set(agent.valid_tool_names), None, []
        for surface in ({}, {"surface": "hud"}, {"surface": "hud", "voice_turn": True}, "wake", {}):
            if surface != "wake":  # a wake that arms nothing must not inherit the HUD turn before it
                with surface_turn_scope(surface):
                    arm_surface_turn(agent)
                notes.append(agent._gateway_turn_context_notes)
            history = agent.run_conversation("what is this?", conversation_history=history)["messages"]
        sent = [request["tools"] for request in server.main_requests()]

    window, hud, hud_after_tool, hud_spoken, wake, window_again = sent
    assert "computer_use" not in _names(window) and "tool_call" in _names(window)
    assert window == wake == window_again
    assert hud == hud_after_tool == hud_spoken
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
