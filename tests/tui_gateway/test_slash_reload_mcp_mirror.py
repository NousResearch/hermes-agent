"""``/reload mcp`` through ``slash.exec`` runs the gateway's ``reload.mcp``: its MCP servers are reconciled
with config before the live agent's tool snapshot is rebuilt, and the slash worker never runs the command."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest

from tui_gateway import server


class _Worker:
    def __init__(self):
        self.commands = []

    def run(self, command):
        self.commands.append(command)
        return "worker output"


@pytest.fixture
def reload_env(monkeypatch):
    """A live session plus a fake MCP registry: reconcile adds a server whose tools only a refresh
    that runs AFTER it can see."""
    from agent import tool_snapshot
    from tools.mcp import manager, runtime

    events, registry = [], {"old_server__ping"}
    agent = SimpleNamespace(tools=sorted(registry), platform="cli", enabled_toolsets=None)
    worker = _Worker()
    sid = "sid-reload"
    monkeypatch.setitem(server._sessions, sid, {
        "agent": agent, "session_key": "session-key", "history": [], "history_lock": threading.Lock(),
        "running": False, "slash_worker": worker})

    def reconcile():
        events.append("reconcile")
        registry.add("new_server__search")
        return {"added": ["new_server"]}

    def refresh(target, **_kwargs):
        events.append("refresh_agent")
        target.tools = sorted(registry)
        return set()

    monkeypatch.setattr(manager, "retry_mcp_connections_now", lambda: events.append("retry"))
    monkeypatch.setattr(manager, "reconcile_mcp_servers_with_config", reconcile)
    monkeypatch.setattr(runtime, "wake_disconnected_mcp_servers", lambda **_: events.append("wake") or [])
    monkeypatch.setattr(runtime, "refresh_live_mcp_server_tools", lambda: events.append("refresh_registry"))
    monkeypatch.setattr(tool_snapshot, "reprobe_tool_availability", lambda: None)
    monkeypatch.setattr(tool_snapshot, "refresh_agent_mcp_tools", refresh)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *_a, **_k: False)
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_load_disabled_toolsets", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_session_info", lambda *_a, **_k: {})
    monkeypatch.setattr(server, "_emit", lambda *_a, **_k: None)
    return SimpleNamespace(sid=sid, agent=agent, worker=worker, events=events)


def _slash(sid, command):
    return server._methods["slash.exec"]("rid", {"session_id": sid, "command": command})


@pytest.mark.parametrize("command", ["/reload mcp now", "/reload mcp"])
def test_reload_mcp_reconciles_the_gateway_servers_before_refreshing_the_live_agent(
        monkeypatch, reload_env, command):
    monkeypatch.setattr(server, "_mcp_reload_confirm_required", lambda: False)

    response = _slash(reload_env.sid, command)

    assert "error" not in response, response
    assert reload_env.events.index("reconcile") < reload_env.events.index("refresh_agent")
    assert reload_env.agent.tools == ["new_server__search", "old_server__ping"]
    assert reload_env.worker.commands == []


def test_reload_mcp_without_consent_reloads_nothing(monkeypatch, reload_env):
    monkeypatch.setattr(server, "_mcp_reload_confirm_required", lambda: True)

    response = _slash(reload_env.sid, "/reload mcp")

    assert "/reload mcp now" in response["result"]["output"]
    assert reload_env.events == []
    assert reload_env.agent.tools == ["old_server__ping"]
    assert reload_env.worker.commands == []


def test_reload_mcp_always_persists_the_opt_out(monkeypatch, reload_env):
    import cli

    saved = []
    monkeypatch.setattr(server, "_mcp_reload_confirm_required", lambda: True)
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: saved.append((key, value)) or True)

    response = _slash(reload_env.sid, "/reload mcp always")

    assert "error" not in response, response
    assert saved == [("approvals.mcp_reload_confirm", False)]
    assert reload_env.agent.tools == ["new_server__search", "old_server__ping"]


@pytest.mark.parametrize("command", ["/reload", "/reload env"])
def test_other_reload_forms_still_run_in_the_slash_worker(reload_env, command):
    response = _slash(reload_env.sid, command)

    assert reload_env.worker.commands == [command]
    assert response["result"]["output"] == "worker output"
    assert reload_env.events == []


def test_compute_host_reload_mcp_uses_unique_request_ids_and_persists_always(monkeypatch, reload_env):
    import cli

    seen_request_ids, saved = [], []

    class _Supervisor:
        def reload_mcp(self, sid, *, request_id):
            seen_request_ids.append((sid, request_id))
            return {"ok": True}

    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *_a, **_k: True)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda: _Supervisor())
    monkeypatch.setattr(server, "_mcp_reload_confirm_required", lambda: True)
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: saved.append((key, value)) or True)

    r1 = _slash(reload_env.sid, "/reload mcp now")
    r2 = _slash(reload_env.sid, "/reload mcp always")

    assert "error" not in r1 and "error" not in r2
    assert len(seen_request_ids) == 2
    assert seen_request_ids[0][1] != seen_request_ids[1][1]
    assert saved == [("approvals.mcp_reload_confirm", False)]
    assert reload_env.worker.commands == []


def test_compute_host_reload_mcp_error_ack_does_not_persist_always(monkeypatch, reload_env):
    import cli

    saved = []

    class _FailingSupervisor:
        def reload_mcp(self, sid, *, request_id):
            return {"type": "control.error", "message": "host disconnected"}

    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *_a, **_k: True)
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda: _FailingSupervisor())
    monkeypatch.setattr(server, "_mcp_reload_confirm_required", lambda: True)
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: saved.append((key, value)) or True)

    response = _slash(reload_env.sid, "/reload mcp always")
    assert "host disconnected" in response["result"]["output"]
    assert saved == []
