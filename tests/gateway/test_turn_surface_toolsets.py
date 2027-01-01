"""A chat started in a terminal and continued in the Desktop app gets the Desktop's tools (#174473)."""
import json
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


@pytest.fixture
def fresh_tool_checks():
    from tools.registry import invalidate_check_fn_cache
    invalidate_check_fn_cache()
    yield
    invalidate_check_fn_cache()


TERMINAL_WITH_BRIDGE = ["terminal", "todo"]


@pytest.mark.parametrize("tool_search, own, reachable", [
    ({"defer": []}, TERMINAL_WITH_BRIDGE, False),
    ({"enabled": "off"}, TERMINAL_WITH_BRIDGE, False),
    ({"defer": ["todo_list"]}, TERMINAL_WITH_BRIDGE, False),
    ({}, ["file"], False),  # nothing of the terminal's defers: its tools[] has no bridge
    ({"enabled": "off"}, [], False),  # a chat created with no tools at all
    ({}, TERMINAL_WITH_BRIDGE, True),
])
def test_tools_the_bridge_cannot_hide_wait_for_compaction(fresh_tool_checks, tool_search, own, reachable):
    """Joining from the Desktop never grows the pinned array, and the model is told only of tools it can call.
    A compaction rebuilds the array, and then they are in it."""
    from agent import tool_snapshot
    from agent.surface_switch import stage_surface_switch_note
    from hermes_cli.config import load_config, save_config
    from tools import schemas
    from tools.calls import handle_function_call
    from tools.toolsets import CLIENT_SURFACE_TOOLSETS

    config = load_config()
    config["tools"]["tool_search"].update(tool_search)
    config.setdefault("display", {})["message_reactions"] = True  # a Desktop tool nothing defers
    save_config(config)
    pins = {}
    store = types.SimpleNamespace(update_session_tool_names=pins.__setitem__)

    def build(toolsets):
        tools = list(schemas.get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True))
        return types.SimpleNamespace(
            platform="cli", session_id="hop", enabled_toolsets=toolsets, disabled_toolsets=None, tools=tools,
            valid_tool_names={t["function"]["name"] for t in tools}, _session_db=store, provider="p", api_mode="")

    terminal = build(own)
    tool_snapshot.persist_agent_tool_names(terminal)
    joined = sorted({*own, *CLIENT_SURFACE_TOOLSETS})
    desktop = build(joined)
    tool_snapshot.restore_agent_tool_prefix(desktop, pins["hop"])
    assert desktop.tools == terminal.tools

    desktop._reply_surface = "desktop"
    assert stage_surface_switch_note(desktop, "SYSTEM\n\nPlatform: cli", [])
    assert ("desktop_preview" in desktop._surface_switch_note) is reachable
    if "tool_search" in desktop.valid_tool_names:
        found = handle_function_call("tool_search", {"queries": ["desktop_preview", "react_to_message"]},
                                     enabled_tools=sorted(desktop.valid_tool_names), enabled_toolsets=joined)
        assert "Already loaded" not in found and ("desktop_preview" in json.loads(found)["tools"]) is reachable

    tool_snapshot.refresh_agent_mcp_tools(desktop, content_aware=True)  # what a compaction runs
    assert "react_to_message" in desktop.valid_tool_names
    assert {"desktop_preview", "tool_call"} & desktop.valid_tool_names


@pytest.fixture
def tool_search_off(fresh_tool_checks):
    from hermes_cli.config import load_config, save_config
    config = load_config()
    config["tools"]["tool_search"]["enabled"] = "off"
    save_config(config)


def _hop(own, turn_toolsets, before_hop=lambda: None):
    """Pin a terminal chat's tools and build the agent of its next turn: (terminal, that agent, pin)."""
    from agent import tool_snapshot
    from tools.registry import registry
    from tools.schemas import get_tool_definitions
    from tools.toolsets import tool_selection_key
    pins = {}

    def build(toolsets):
        tools = list(get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True))
        return types.SimpleNamespace(
            platform="tui", session_id="hop", enabled_toolsets=toolsets, disabled_toolsets=None, tools=tools,
            valid_tool_names={t["function"]["name"] for t in tools}, _cached_system_prompt=None,
            _session_db=types.SimpleNamespace(update_session_tool_names=pins.__setitem__),
            _tool_snapshot_generation=registry._generation, _tool_snapshot_selection=tool_selection_key(toolsets, None))

    terminal = build(own)
    tool_snapshot.persist_agent_tool_names(terminal)
    before_hop()
    joined = build(turn_toolsets)
    return terminal, joined, pins["hop"]


def test_a_tool_that_recovers_while_the_desktop_joins_stays_out_too(tool_search_off):
    from agent.tool_snapshot import restore_agent_tool_prefix
    from tools.registry import invalidate_check_fn_cache, registry
    up = []
    registry.register(name="recovering_probe", toolset="web", handler=lambda args, **kw: "", check_fn=lambda: bool(up),
                      schema={"name": "recovering_probe", "parameters": {"type": "object", "properties": {}}})
    try:
        terminal, desktop, pin = _hop(["web"], ["catalog", "desktop_ui", "project", "web"],
                                          lambda: (up.append(1), invalidate_check_fn_cache()))
        assert "recovering_probe" in desktop.valid_tool_names
        restore_agent_tool_prefix(desktop, pin)
        assert desktop.tools == terminal.tools
    finally:
        registry.deregister("recovering_probe")


def test_a_terminal_chat_that_re_enables_projects_gets_them_at_once(tool_search_off):
    from agent.tool_snapshot import restore_agent_tool_prefix
    _, terminal, pin = _hop(["file"], ["file", "project"])
    restore_agent_tool_prefix(terminal, pin)
    assert "desktop_project" in terminal.valid_tool_names


@pytest.mark.parametrize("own, search, told", [
    (["file"], "off", False),  # read_window_below waits for compaction
    (["file"], "auto", False),  # so does tool_call: nothing of the terminal's defers
    (["file", "project"], "auto", True),  # desktop_project defers, so tool_call is there already
])
def test_the_first_hud_reply_names_only_tools_the_restored_chat_reaches(fresh_tool_checks, own, search, told):
    from agent.conversation_loop import _restore_pinned_tools
    from gateway.session_surface import arm_surface_turn, surface_turn_scope
    from hermes_cli.config import load_config, save_config
    config = load_config()
    config["tools"]["tool_search"]["enabled"] = search
    save_config(config)
    terminal, hud, pin = _hop(own, sorted({*own, "catalog", "desktop_ui", "project"}))
    with surface_turn_scope({"surface": "hud"}):
        arm_surface_turn(hud, ("Another note.",))
        assert "read_window_below" in hud._gateway_turn_context_notes  # written before the restore
        _restore_pinned_tools(hud, {"tool_names": json.dumps(pin)})
    assert hud.tools == terminal.tools
    assert ("read_window_below" in hud._gateway_turn_context_notes) is told
    assert hud._gateway_turn_context_notes.startswith("Another note.")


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
