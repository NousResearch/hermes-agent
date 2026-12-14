"""``continue_chat``: the agent's request to continue a Desktop chat in a fresh context."""

import json
from types import SimpleNamespace

import pytest

from tools import continue_chat_tool as cc


@pytest.fixture(autouse=True)
def _reset_callback():
    previous = cc.get_rollover_callback()
    cc.set_rollover_callback(None)
    yield
    cc.set_rollover_callback(previous)


def test_no_desktop_gateway_is_an_error():
    out = json.loads(cc.continue_chat_tool(task_id="t1"))
    assert "only available in the Hermes desktop app" in out["error"]


def test_pending_verdict_reports_the_boundary_rollover():
    calls = []
    cc.set_rollover_callback(lambda task_id: calls.append(task_id) or "pending")
    out = json.loads(cc.continue_chat_tool(task_id="t1"))
    assert calls == ["t1"]
    assert out == {"success": True, "rollover": "pending",
                   "note": "This chat continues in a fresh context after this reply; title and pin stay."}


@pytest.mark.parametrize("verdict", [False, None, True])
def test_any_other_verdict_is_an_error(verdict):
    cc.set_rollover_callback(lambda task_id: verdict)
    assert "error" in json.loads(cc.continue_chat_tool(task_id="t1"))


def test_registered_in_desktop_ui_only():
    from tools.registry import registry
    from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS
    assert registry.get_toolset_for_tool("continue_chat") == "desktop_ui"
    assert "continue_chat" in TOOLSETS["desktop_ui"]["tools"]
    assert "continue_chat" not in _HERMES_CORE_TOOLS


def _route(monkeypatch, *, platform, policy_platform):
    from gateway import local_desktop_ui as ui
    from gateway import session_local_recovery
    from gateway.config import Platform
    live = SimpleNamespace(source=SimpleNamespace(platform=platform, chat_id="chat"), pending_rollover=False)
    authority = SimpleNamespace(sessions={"sid": live})
    policies = {} if policy_platform is None else {"chat": SimpleNamespace(platform=policy_platform, source="gui")}
    monkeypatch.setattr(session_local_recovery, "local_adapter_map",
                        lambda _a: {Platform.LOCAL: SimpleNamespace(policies=policies)})
    monkeypatch.setitem(ui._workspace_routes, "task", (authority, "sid", "key", object()))
    return ui, live


def test_a_desktop_turn_marks_its_chat_for_the_boundary(monkeypatch):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.LOCAL, policy_platform="desktop")
    assert ui._request_rollover("task") == "pending"
    assert live.pending_rollover is True


@pytest.mark.parametrize("policy_platform", ["cli", "tui", None])
def test_a_non_desktop_chat_is_not_marked(monkeypatch, policy_platform):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.LOCAL, policy_platform=policy_platform)
    assert ui._request_rollover("task") is None
    assert live.pending_rollover is False


def test_an_unknown_task_or_messaging_chat_is_not_ours(monkeypatch):
    from gateway.config import Platform
    ui, live = _route(monkeypatch, platform=Platform.TELEGRAM, policy_platform="desktop")
    assert ui._request_rollover("task") is None
    assert ui._request_rollover("delegated-child") is None
    assert live.pending_rollover is False


def test_the_gateway_hook_falls_through_to_a_previous_host(monkeypatch):
    from gateway import local_desktop_ui as ui
    seen = []
    cc.set_rollover_callback(lambda task_id: seen.append(task_id) or "pending")
    ui._install_rollover_hook()
    assert json.loads(cc.continue_chat_tool(task_id="someone-else"))["rollover"] == "pending"
    assert seen == ["someone-else"]
