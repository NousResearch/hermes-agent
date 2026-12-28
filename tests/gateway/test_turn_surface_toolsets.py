"""A chat started in a terminal and continued in the Desktop app gets the Desktop's tools (#174473)."""
import types

import pytest

from gateway.session_policy import build_policy, policy_turn_toolsets
from gateway.session_surface import surface_turn_scope


def _turn_toolsets(monkeypatch, tmp_path, committed, source="tui", **params):
    monkeypatch.setattr("gateway.session_persistence.authority_persistence", lambda authority: None)
    policy = build_policy({"source": source, "cwd": str(tmp_path), **params}, {})
    with surface_turn_scope(committed):
        return set(policy_turn_toolsets(object(), policy, {}, "chat")), set(policy.toolsets)


@pytest.mark.parametrize("source, committed, params, gains", [
    ("tui", {"surface": "desktop"}, {}, True),
    ("cli", {"surface": "hud"}, {}, True),
    ("tui", {"surface": "voice-live", "hud_origin": True}, {}, True),
    ("cli", {"surface": "voice-live"}, {}, False),  # the classic CLI's own spoken turn
    ("tui", {"surface": "tui"}, {}, False),
    ("tui", None, {}, False),
    ("cli", {"surface": "desktop"}, {"toolsets": ["terminal"]}, False),  # the user's own pick
    ("gui", {"surface": "tui"}, {}, False),  # and no surface takes a tool away
])
def test_only_a_turn_the_desktop_answers_adds_its_tools(monkeypatch, tmp_path, source, committed, params, gains):
    turn, created = _turn_toolsets(monkeypatch, tmp_path, committed, source, **params)
    assert turn == (created | {"desktop_ui", "project", "catalog"} if gains else created)


def test_the_hop_names_the_new_tools_and_leaves_the_cached_tools_array_alone(monkeypatch, tmp_path):
    """The Desktop's tools sit behind ``tool_call``: the pinned array keeps its bytes across the hop, so the
    switch note has to name them, once."""
    from agent import tool_snapshot
    from agent.surface_switch import stage_surface_switch_note
    from tools.registry import registry
    from tools.schemas import get_tool_definitions
    from tools.toolsets import tool_selection_key

    pins = {}
    store = types.SimpleNamespace(update_session_tool_names=pins.__setitem__)

    def build(committed):
        toolsets = sorted(_turn_toolsets(monkeypatch, tmp_path, committed)[0])
        tools = list(get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True))
        return types.SimpleNamespace(
            platform="tui", session_id="hop", enabled_toolsets=toolsets, disabled_toolsets=None, tools=tools,
            valid_tool_names={t["function"]["name"] for t in tools}, _session_db=store, provider="p", api_mode="",
            _tool_snapshot_generation=registry._generation, _tool_snapshot_selection=tool_selection_key(toolsets, None))

    terminal = build({"surface": "tui"})
    tool_snapshot.persist_agent_tool_names(terminal)
    desktop = build({"surface": "desktop"})
    tool_snapshot.restore_agent_tool_prefix(desktop, pins["hop"])
    assert desktop.tools == terminal.tools

    prompt = "SYSTEM\n\nPlatform: tui"
    desktop._reply_surface = "desktop"
    assert stage_surface_switch_note(desktop, prompt, [])
    note = desktop._surface_switch_note
    assert "desktop_preview" in note and "`tool_call`" in note
    assert not stage_surface_switch_note(desktop, prompt, [{"role": "user", "content": "hi", "api_content": note}])
