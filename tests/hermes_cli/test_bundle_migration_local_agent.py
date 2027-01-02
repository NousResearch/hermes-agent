"""Removing or updating the agent Hermes Light downloaded never cuts live work or another install's gateway."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

from hermes_cli import gateway as gw
from hermes_cli.bundle_migration import local_agent

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture
def world(tmp_path, monkeypatch):
    store, home, units = tmp_path / "my agents", tmp_path / "home", tmp_path / "units"
    for path in (store, home, units):
        path.mkdir()
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    state = {"work": [], "late": [], "calls": [], "exe": store / "old" / "agent-payload" / "python3"}

    def pause(_home, **_kw):
        state["calls"].append("pause")
        if not state["late"]:
            proc.kill()
            proc.wait()
        return {"pid": proc.pid, "pausing": True, "waiting_on": state["late"]}

    def cancel(_home, **_kw):
        state["calls"].append("cancel")
        return {"cancelled": True}

    def systemctl(args, **_kw):
        state["calls"].append(args[0])
        return subprocess.CompletedProcess(args, 0, "enabled\n", "")

    monkeypatch.setattr(gw, "user_systemd_unit_dir", lambda: units)
    monkeypatch.setattr(gw, "_SYSTEM_UNIT_DIR", tmp_path / "system")
    monkeypatch.setattr(gw, "_prepare_service_launcher", lambda: None)
    monkeypatch.setattr(local_agent, "get_real_home", lambda: str(tmp_path))
    monkeypatch.setattr(gw, "_run_systemctl", systemctl)
    monkeypatch.setattr(local_agent, "live_gateway_pid_for_home", lambda _h: proc.pid if proc.poll() is None else None)
    monkeypatch.setattr(local_agent, "_exe", lambda pid: state["exe"] if pid == proc.pid else None)
    monkeypatch.setattr(local_agent, "query_gateway_control",
                        lambda *_a, **_kw: {"pid": proc.pid, "active_agents": len(state["work"]), "active_work": state["work"]})
    monkeypatch.setattr(local_agent, "pause_gateway_for_update", pause)
    monkeypatch.setattr(local_agent, "cancel_gateway_update_pause", cancel)
    monkeypatch.setattr(local_agent, "_restart_when_idle", lambda gateway, _root: state["calls"].append("restart"))
    unit = units / "hermes-gateway.service"
    launcher = gw._systemd_command([str(store / "old" / "agent-payload" / "bin" / "hermes"), "gateway", "run"])
    unit.write_text(f'[Service]\nExecStart={launcher}\nEnvironment="HERMES_HOME={home}"\n')
    yield store, home, unit, proc, state
    proc.kill()
    proc.wait()


@pytest.mark.parametrize("when", ["work", "late"])
def test_removal_refuses_while_the_gateway_works_and_leaves_it_running(world, when):
    store, home, unit, proc, state = world
    state[when] = [{"kind": "chat", "session": "s1"}]
    with pytest.raises(local_agent.Refused) as refused:
        local_agent.retire(store, home)
    assert refused.value.status == "busy"
    assert proc.poll() is None and unit.exists()
    assert state["calls"] == (["pause", "cancel"] if when == "late" else [])


def test_removal_stops_the_idle_gateway_and_its_service_only(world):
    store, home, unit, proc, state = world
    other = unit.with_name("hermes-gateway-other.service")
    other.write_text('[Service]\nExecStart="/opt/hermes/bin/hermes" "gateway" "run"\n')
    (home / "state.db").write_text("kept")
    (store / "agent.json").write_text('{"build":"old"}')
    local_agent.retire(store, home)
    assert not (store / "agent.json").exists()
    assert proc.poll() is not None and not unit.exists()
    assert state["calls"][0] == "pause" and "disable" in state["calls"]
    assert other.exists() and (home / "state.db").read_text() == "kept"


@pytest.mark.parametrize("failure", ["disable", "partial-disable", "daemon-reload"])
def test_failed_removal_restores_services_before_restarting_only_the_running_gateway(world, monkeypatch, failure):
    store, home, unit, proc, _state = world
    files = {unit: unit.read_bytes()}
    for profile in ("work", "manual"):
        other = home / "profiles" / profile
        other.mkdir(parents=True)
        (other / "config.yaml").touch()
        path = unit.with_name(f"hermes-gateway-{profile}.service")
        path.write_text(unit.read_text().replace(f"HERMES_HOME={home}", f"HERMES_HOME={other}"))
        files[path] = path.read_bytes()
    initial = {unit.name, "hermes-gateway-work.service"}
    enabled = initial.copy()
    restarted = []
    missing_during_disable = []

    def systemctl(args, **_kw):
        action, name = args[0], args[-1]
        if action == "is-enabled":
            if name not in enabled:
                return subprocess.CompletedProcess(args, 1, "disabled\n", "")
            return subprocess.CompletedProcess(args, 0, "enabled\n", "")
        if action == "disable":
            missing_during_disable.extend(p for p in files if not p.exists())
            if failure != "disable" or name != unit.name:
                enabled.discard(name)
            if failure.endswith("disable") and name == unit.name:
                return subprocess.CompletedProcess(args, 1, "", "removal refused")
        if action == failure == "daemon-reload":
            return subprocess.CompletedProcess(args, 1, "", "removal refused")
        if action == "enable":
            assert name in initial and name not in enabled
            enabled.add(name)
        if action == "start":
            assert enabled == initial
            assert {p: p.read_bytes() for p in files} == files
            restarted.append(name)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(gw, "_run_systemctl", systemctl)
    with pytest.raises(local_agent.Refused, match="removal refused"):
        local_agent.retire(store, home)
    assert proc.poll() is not None
    assert restarted == [unit.name]
    assert not missing_during_disable


@pytest.mark.skipif(getattr(os, "geteuid", lambda: 1)() == 0, reason="root ignores read-only directories")
def test_failed_record_removal_restores_the_service_and_restarts_the_gateway(world):
    store, home, unit, proc, state = world
    record = store / "agent.json"
    record.write_text('{"build":"old"}')
    service = unit.read_bytes()
    store.chmod(0o500)
    try:
        with pytest.raises(PermissionError):
            local_agent.retire(store, home)
    finally:
        store.chmod(0o700)
    assert proc.poll() is not None and "start" in state["calls"]
    assert unit.read_bytes() == service and record.read_text() == '{"build":"old"}'


def test_late_holder_refusal_preserves_login_service(world, monkeypatch):
    store, home, unit, _proc, state = world
    monkeypatch.setattr(local_agent, "_holders", lambda _store, gateways: [] if gateways else ["worker"])
    monkeypatch.setattr(local_agent, "_SETTLE_S", 0.1)
    with pytest.raises(local_agent.Refused) as refused:
        local_agent.retire(store, home)
    assert refused.value.status == "in-use"
    assert unit.exists()
    assert "disable" not in state["calls"] and "start" in state["calls"]


def test_late_holder_refusal_restarts_a_gateway_without_a_service(world, monkeypatch):
    store, home, unit, _proc, state = world
    unit.unlink()
    monkeypatch.setattr(local_agent, "_holders", lambda _store, gateways: [] if gateways else ["worker"])
    monkeypatch.setattr(local_agent, "_SETTLE_S", 0.1)
    monkeypatch.setattr(local_agent, "_ensure", lambda gateway, _root: state["calls"].append("ensure"))
    with pytest.raises(local_agent.Refused) as refused:
        local_agent.retire(store, home)
    assert refused.value.status == "in-use"
    assert state["calls"] == ["pause", "ensure"]


def test_another_installs_gateway_is_left_alone(world):
    store, home, unit, proc, state = world
    unit.unlink()
    state["exe"] = home / "elsewhere" / "python3"
    state["work"] = [{"kind": "chat", "session": "s1"}]
    local_agent.adopt(store, home, store / "new" / "agent-payload")
    local_agent.retire(store, home)
    assert proc.poll() is None and state["calls"] == []


def test_an_update_moves_the_service_and_restarts_the_old_gateway(world):
    store, home, unit, _proc, state = world
    local_agent.adopt(store, home, store / "new" / "agent-payload")
    assert f"{store}/new/agent-payload/bin/hermes" in unit.read_text()
    assert state["calls"] == ["daemon-reload", "restart"]


def test_restart_keeps_the_selected_profile_without_the_parent_supervisor(tmp_path, monkeypatch):
    gateway = local_agent.Gateway("work", tmp_path / "profiles" / "work", 42, None)
    monkeypatch.setenv("HERMES_PROFILE", "other")
    monkeypatch.setenv("NOTIFY_SOCKET", "parent-only")
    seen = {}

    def run(command, *, env, **kwargs):
        seen["args"] = command[command.index("--profile"):]
        seen["home"] = env["HERMES_HOME"]
        seen["inherited"] = set(env) & {"HERMES_PROFILE", "NOTIFY_SOCKET"}
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(local_agent.subprocess, "run", run)
    local_agent._restart_when_idle(gateway, tmp_path)
    assert seen["args"] == ["--profile", "work", "gateway", "restart", "--when-idle", "--detach"]
    assert seen["home"] == str(tmp_path)
    assert not seen["inherited"]
