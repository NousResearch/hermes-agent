"""Turning a plugin on refreshes the open chats' tool lists in place (``refresh_plugin_sessions``)."""

from __future__ import annotations

import json
import threading

import pytest

from agent import tool_snapshot
from hermes_constants import get_hermes_home
from tui_gateway import server


def _write_config(toolsets: list[str], disabled: list[str]) -> None:
    (get_hermes_home() / "config.yaml").write_text(json.dumps({  # JSON is YAML
        "platform_toolsets": {"cli": toolsets}, "agent": {"disabled_toolsets": disabled},
        "tools": {"tool_search": {"enabled": "off"}}}), encoding="utf-8")


@pytest.fixture
def open_chat(monkeypatch):
    """A live TUI chat built the way the gateway builds one, from the profile's saved toolsets."""
    from run_agent import AIAgent

    monkeypatch.setattr(server, "_hermes_home", get_hermes_home())
    _write_config(["file", "terminal", "browser"], [])
    built = vars(server)
    agent = AIAgent(
        model="test-model", api_key="test-key", base_url="https://example.invalid/v1", quiet_mode=True,
        skip_context_files=True, skip_memory=True, skip_background_review=True, save_trajectories=False,
        platform="tui", session_id="plugin-refresh", enabled_toolsets=built["_load_enabled_toolsets"]("tui"),
        disabled_toolsets=built["_load_disabled_toolsets"]())
    monkeypatch.setitem(server._sessions, "plugin-refresh", {
        "agent": agent, "session_key": "plugin-refresh", "history": [], "history_lock": threading.Lock(), "running": False})
    assert {"read_file", "terminal", "browser_exec"} <= agent.valid_tool_names
    yield agent
    agent.close()


def _names(agent) -> list[str]:
    names = tool_snapshot.agent_tool_names(agent)
    assert set(names) == agent.valid_tool_names
    return names


@pytest.mark.parametrize("toolsets, disabled", [(["file", "browser"], []), (["file", "terminal", "browser"], ["terminal"])])
def test_a_toolset_switched_off_does_not_stay_in_an_open_chat(open_chat, toolsets, disabled):
    """``browser_exec`` runs host Python and is offered only beside ``terminal``, so it goes with it."""
    kept = [n for n in _names(open_chat) if n not in ("terminal", "process_manage", "browser_exec")]
    _write_config(toolsets, disabled)

    server.refresh_plugin_sessions(get_hermes_home(), "some-plugin", "")

    names = _names(open_chat)
    assert "terminal" not in names and "browser_exec" not in names
    assert [n for n in names if n in kept] == [n for n in kept if n in names]
    assert "read_file" in names


def test_an_emptied_toolset_list_leaves_no_tools(open_chat):
    _write_config([], [])

    server.refresh_plugin_sessions(get_hermes_home(), "some-plugin", "")

    assert _names(open_chat) == []


@pytest.mark.parametrize("toolsets", [["file", "terminal", "browser"], ["file", "terminal", "browser", "todo"]])
def test_a_tool_that_is_only_unavailable_stays(open_chat, monkeypatch, toolsets):
    """The selection is unchanged or wider and ``read_file``'s check fails: tools already sent keep their slot."""
    from tools.registry import registry

    before = list(open_chat.tools)
    monkeypatch.setattr(registry.get_entry("read_file"), "check_fn", lambda: False)
    tool_snapshot.reprobe_tool_availability()
    _write_config(toolsets, [])

    server.refresh_plugin_sessions(get_hermes_home(), "some-plugin", "")

    assert open_chat.tools[:len(before)] == before
