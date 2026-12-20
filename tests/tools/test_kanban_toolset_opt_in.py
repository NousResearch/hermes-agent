"""Saved tool opt-ins must reach the real schema without leaking across platforms."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


def _names(selection, disabled=None):
    from tools.schemas import get_tool_definitions

    return {
        row["function"]["name"]
        for row in get_tool_definitions(
            selection, disabled_toolsets=disabled, quiet_mode=True,
            skip_tool_search_assembly=True,
        )
        if row["function"]["name"].startswith("kanban_")
    }


@pytest.mark.parametrize("surface", ["cli", "http", "rpc"])
def test_saved_opt_in_roundtrip_reaches_schema_and_board(surface, tmp_path, monkeypatch):
    """Exercise the real config writer, availability gate, skills gate and handler."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    from hermes_cli.config import load_config, save_config
    from hermes_cli.tools_config import _apply_toolset_change
    from tools.toolsets import _get_platform_tools
    from tools.registry import registry

    save_config({"platform_toolsets": {"cli": ["file"], "telegram": ["file"]}})

    def selected(platform="cli"):
        return sorted(_get_platform_tools(load_config(), platform, include_default_mcp_servers=False))

    before = _names(selected())  # Warm both cache layers before enabling.
    assert not before
    client = None
    if surface == "http":
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from hermes_cli.web_routers.tools import router

        app = FastAPI()
        app.include_router(router)
        client = TestClient(app)

    def toggle(enabled):
        action = "enable" if enabled else "disable"
        if surface == "http":
            response = client.put("/api/tools/toolsets/kanban", json={"enabled": enabled})
            assert response.status_code == 200, response.text
            assert response.json()["enabled"] is enabled
        elif surface == "rpc":
            from tui_gateway.server import _methods

            response = _methods["tools.configure"]("kanban-opt-in", {"action": action, "names": ["kanban"]})
            assert "error" not in response, response
            assert "kanban" in response["result"]["changed"]
        else:
            _apply_toolset_change(load_config(), "cli", ["kanban"], action)

    try:
        toggle(True)
        enabled_names = _names(selected())
        assert {"kanban_list", "kanban_create", "kanban_complete"} <= enabled_names
        assert not _names(selected("telegram")), "CLI opt-in leaked to Telegram"
        assert "file" in selected()
        # A second profile in the same process must not borrow this grant or
        # poison the first profile's cached schema on return.
        from hermes_constants import set_hermes_home_override, reset_hermes_home_override
        other_home = tmp_path / "profiles" / "observer"
        token = set_hermes_home_override(other_home)
        try:
            save_config({"platform_toolsets": {"cli": ["file"]}})
            assert not _names(selected())
        finally:
            reset_hermes_home_override(token)
        assert _names(selected()) == enabled_names
        from agent.skill_utils import _detect_kanban
        assert _detect_kanban(), "Saved opt-in still hides the Kanban playbook"
        result = json.loads(registry.dispatch("kanban_create", {"title": "opt-in roundtrip", "assignee": "default"}))
        assert result.get("ok"), result
        from hermes_cli.kanban_db_connect import connect_closing
        from hermes_cli.kanban_db import get_task
        with connect_closing() as conn:
            assert get_task(conn, result["task_id"]).title == "opt-in roundtrip"
        toggle(False)
        assert not _names(selected())
        assert not _detect_kanban()
        assert "file" in selected()
        assert enabled_names, "Changing config must not mutate an already-built schema"
    finally:
        if client is not None:
            client.close()


@pytest.mark.parametrize("legacy", [False, True])
def test_selection_is_scoped_and_preserves_worker_and_deny_boundaries(legacy, tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    monkeypatch.delenv("HERMES_KANBAN_BOARD", raising=False)
    from hermes_cli.config import load_config, save_config
    from tools.toolsets import _get_platform_tools
    from agent.delegation_context import delegated_child_context

    save_config({"toolsets": ["kanban"] if legacy else [], "platform_toolsets": {"telegram": ["kanban"]}})
    # The same profile concurrently builds an explicitly opted-in schema and
    # an all/default schema. A platform grant must not become a cached global grant.
    with ThreadPoolExecutor(max_workers=2) as pool:
        named, broad = list(pool.map(_names, [["kanban"], ["hermes-cli"]]))
    assert "kanban_create" in named
    assert bool(broad) is legacy
    assert bool(_names(None)) is legacy
    assert bool(_names(["all"])) is legacy
    assert not _names(["kanban"], ["kanban"])
    assert not _names([])
    assert bool(_names(sorted(_get_platform_tools(load_config(), "cli")))) is legacy
    # An explicitly saved (non-empty) selection is authoritative over the legacy key.
    cfg = load_config()
    cfg["platform_toolsets"]["cli"] = ["file"]
    save_config(cfg)
    assert not _names(sorted(_get_platform_tools(load_config(), "cli")))

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    worker = _names(["file"])
    assert "kanban_complete" in worker
    assert "kanban_list" not in worker
    with delegated_child_context():
        assert not _names(["kanban"])
    assert "kanban_complete" in _names(["file"])


def test_kanban_deferral_keeps_worker_tools_direct_without_extending_scope(tmp_path, monkeypatch):
    """#156320: chat opt-in must not cost a claimed worker its direct handoff tools."""
    from agent.delegation_context import delegated_child_context, non_dispatcher_owned_context
    from hermes_cli.config import save_config
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tools.calls import handle_function_call
    from tools.schemas import get_tool_definitions

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    selection = ["kanban", "file"]
    defer = ["kanban_complete", "kanban_block", "kanban_heartbeat", "kanban_list", "read_file"]

    def names(**scope):
        return {row["function"]["name"] for row in get_tool_definitions(selection, quiet_mode=True, **scope)}

    def call(name, args, **scope):
        return json.loads(handle_function_call(name, args, enabled_toolsets=selection, **scope))

    def use_bridge(name, arguments=None, **scope):
        return call("tool_call", {"calls": [{"name": name, "arguments": arguments or {}}]}, **scope)

    save_config({"tools": {"tool_search": {"defer": []}}})
    chat_control = names()
    assert set(defer) <= chat_control
    save_config({"tools": {"tool_search": {"defer": defer}}})
    chat = names()
    assert chat == (chat_control - set(defer)) | {"tool_search", "tool_describe", "tool_call"}
    assert "kanban_list" in call("tool_search", {"queries": ["kanban_list"]})["tools"]
    assert "kanban_list" in call("tool_describe", {"names": ["kanban_list"]})["tools"]
    created = call("kanban_create", {"title": "deferral probe", "assignee": "default"})
    assert created.get("ok"), created
    listed = use_bridge("kanban_list")
    assert [task["id"] for task in listed["tasks"]] == [created["task_id"]], listed

    token = set_hermes_home_override(tmp_path / "profiles" / "observer")
    try:
        assert "kanban_complete" in names()
    finally:
        reset_hermes_home_override(token)
    assert names() == chat

    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_worker")
    worker = names()
    assert {"kanban_complete", "kanban_block", "kanban_heartbeat"} <= worker
    assert {"kanban_list", "kanban_unblock", "read_file"}.isdisjoint(worker)
    search = call("tool_search", {"queries": ["kanban_complete", "read_file", "kanban_list"]})
    assert search["results"][0]["loaded"] == ["kanban_complete"]
    assert "read_file" in search["tools"] and "kanban_list" not in search["tools"]
    described = call("tool_describe", {"names": ["kanban_complete", "kanban_list", "read_file"]})
    assert set(described["tools"]) == {"read_file"}
    assert "Call it directly" in described["errors"]["kanban_complete"]
    assert "not available" in described["errors"]["kanban_list"]
    assert "Call it directly" in use_bridge("kanban_complete", {"summary": "wrong door"})["error"]

    with non_dispatcher_owned_context():
        assert names() == chat
    with delegated_child_context():
        assert not any(name.startswith("kanban_") for name in names())
        assert "not available" in use_bridge("kanban_complete")["error"]
    disabled = {"disabled_toolsets": ["kanban"]}
    assert not any(name.startswith("kanban_") for name in names(**disabled))
    assert "not available" in use_bridge("kanban_complete", **disabled)["error"]
    assert names() == worker
