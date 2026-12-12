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
    servers = {"ready": ["new_server", "old_server"], "failed": []}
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
    monkeypatch.setattr(manager, "mcp_servers_ready", lambda: list(servers["ready"]))
    monkeypatch.setattr(manager, "mcp_servers_not_connected", lambda: list(servers["failed"]))
    monkeypatch.setattr(runtime, "wake_disconnected_mcp_servers", lambda **_: events.append("wake") or [])
    monkeypatch.setattr(runtime, "refresh_live_mcp_server_tools", lambda: events.append("refresh_registry"))
    monkeypatch.setattr(tool_snapshot, "reprobe_tool_availability", lambda: None)
    monkeypatch.setattr(tool_snapshot, "refresh_agent_mcp_tools", refresh)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda *_a, **_k: False)
    monkeypatch.setattr(server, "_load_enabled_toolsets", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_load_disabled_toolsets", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_session_info", lambda *_a, **_k: {})
    monkeypatch.setattr(server, "_emit", lambda *_a, **_k: None)
    return SimpleNamespace(sid=sid, agent=agent, worker=worker, events=events, servers=servers)


def _slash(sid, command):
    return server._methods["slash.exec"]("rid", {"session_id": sid, "command": command})


def _confirm_gate(on: bool) -> None:
    """``approvals.mcp_reload_confirm`` in the test's isolated profile config, read the way the gateway reads it."""
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "config.yaml").write_text(
        f"approvals:\n  mcp_reload_confirm: {'true' if on else 'false'}\n", encoding="utf-8")


@pytest.mark.parametrize(("command", "gate"), [
    ("/reload mcp now", True), ("/reload mcp YES", True), ("/reload mcp approve", True), ("/reload mcp", False)])
def test_reload_mcp_reconciles_the_gateway_servers_before_refreshing_the_live_agent(reload_env, command, gate):
    _confirm_gate(gate)

    response = _slash(reload_env.sid, command)

    assert "error" not in response, response
    assert reload_env.events.index("reconcile") < reload_env.events.index("refresh_agent")
    assert reload_env.agent.tools == ["new_server__search", "old_server__ping"]
    assert reload_env.worker.commands == []


@pytest.mark.parametrize("command", ["/reload mcp", "/reload mcp cancel", "/reload mcp later"])
def test_reload_mcp_without_consent_reloads_nothing(reload_env, command):
    _confirm_gate(True)

    response = _slash(reload_env.sid, command)

    assert "/reload mcp now" in response["result"]["output"]
    assert reload_env.events == []
    assert reload_env.agent.tools == ["old_server__ping"]
    assert reload_env.worker.commands == []


def test_reload_mcp_always_persists_the_opt_out(monkeypatch, reload_env):
    import cli

    from agent.i18n import t

    saved = []
    _confirm_gate(True)
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: saved.append((key, value)) or True)

    response = _slash(reload_env.sid, "/reload mcp always")

    assert "error" not in response, response
    assert saved == [("approvals.mcp_reload_confirm", False)]
    assert reload_env.agent.tools == ["new_server__search", "old_server__ping"]
    assert t("gateway.reload_mcp.always_followup") in response["result"]["output"]


def test_reload_mcp_always_whose_opt_out_did_not_land_does_not_claim_it(monkeypatch, reload_env):
    import cli
    from agent.i18n import t

    _confirm_gate(True)
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: False)

    response = _slash(reload_env.sid, "/reload mcp always")

    assert reload_env.agent.tools == ["new_server__search", "old_server__ping"]
    assert t("gateway.reload_mcp.always_followup") not in response["result"]["output"]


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
    _confirm_gate(True)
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
    _confirm_gate(True)
    monkeypatch.setattr(cli, "save_config_value", lambda key, value: saved.append((key, value)) or True)

    response = _slash(reload_env.sid, "/reload mcp always")
    assert "host disconnected" in response["result"]["output"]
    assert saved == []


def test_reload_mcp_that_reached_no_server_says_so(reload_env):
    """Discovery logs a failed connect instead of raising, so the reload's own reply is where a user learns
    that nothing connected and which configured servers did not."""
    from agent.i18n import t

    _confirm_gate(False)
    reload_env.servers.update(ready=[], failed=["broken"])

    output = _slash(reload_env.sid, "/reload mcp")["result"]["output"]

    assert t("gateway.reload_mcp.none_connected") in output
    assert "did not connect: broken" in output
