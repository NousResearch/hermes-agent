"""macOS and Windows keep the same removal and update promises as Linux for the agent Hermes Light downloaded."""
from __future__ import annotations

import plistlib
import subprocess

import pytest

from hermes_cli.bundle_migration import local_agent, local_agent_services as services
from hermes_cli.gateway_launchd import launchd_program_arguments

pytestmark = pytest.mark.platforms("linux")


@pytest.fixture
def world(tmp_path, monkeypatch):
    store, home = tmp_path / "Application Support" / "light-agent", tmp_path / "home"
    (home / "profiles" / "work").mkdir(parents=True)
    (home / "profiles" / "work" / "config.yaml").touch()
    store.mkdir(parents=True)
    (store / "agent.json").write_text('{"build":"old"}', encoding="utf-8")
    monkeypatch.setattr(local_agent, "live_gateway_pid_for_home", lambda _home: None)
    monkeypatch.setattr(local_agent, "get_real_home", lambda: str(tmp_path))
    monkeypatch.setattr(services, "get_real_home", lambda: str(tmp_path))
    monkeypatch.setattr(local_agent, "_SETTLE_S", 0.0)
    return store, home


def _agent(tmp_path, name, build, home):
    agents = tmp_path / "Library" / "LaunchAgents"
    agents.mkdir(parents=True, exist_ok=True)
    path = agents / f"{name}.plist"
    command = [str(build / "agent-payload" / "bin" / "hermes"), "gateway", "run"]
    path.write_bytes(plistlib.dumps({
        "Label": name, "ProgramArguments": launchd_program_arguments(command, home / "out.log", home / "err.log"),
        "EnvironmentVariables": {"HERMES_HOME": str(home)},
    }))
    return path


@pytest.fixture
def launchctl(monkeypatch):
    calls = []

    def run(command, **_kw):
        calls.append(command[1:])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(services.subprocess, "run", run)
    monkeypatch.setattr("hermes_cli.gateway_launchd._probe_launchd_domain_for_label", lambda _label: "gui/501")
    monkeypatch.setattr(local_agent, "service_manager", services.Launchd)
    return calls


def test_removal_on_macos_unloads_and_deletes_only_this_stores_launch_agents(world, tmp_path, launchctl):
    store, home = world
    mine = _agent(tmp_path, "ai.hermes.gateway", store / "old", home)
    other = _agent(tmp_path, "ai.hermes.gateway-app", tmp_path / "Hermes.app", home)
    local_agent.retire(store, home)
    assert launchctl == [["bootout", "gui/501/ai.hermes.gateway"]]
    assert not mine.exists() and other.exists() and not (store / "agent.json").exists()


def test_removal_on_macos_refuses_an_agent_of_another_hermes_home(world, tmp_path, launchctl):
    store, home = world
    mine = _agent(tmp_path, "ai.hermes.gateway", store / "old", tmp_path / "another home")
    with pytest.raises(services.Refused) as refused:
        local_agent.retire(store, home)
    assert refused.value.status == "in-use" and mine.exists() and launchctl == []


def test_an_update_on_macos_moves_idle_agents_and_leaves_a_running_gateways_to_its_restart(
        world, tmp_path, launchctl, monkeypatch):
    store, home = world
    work = home / "profiles" / "work"
    running = _agent(tmp_path, "ai.hermes.gateway", store / "old", home)
    idle = _agent(tmp_path, "ai.hermes.gateway-work", store / "old", work)
    before = running.read_bytes()
    gateway = local_agent.Gateway("default", home, 42, None)
    restarted = []
    monkeypatch.setattr(local_agent, "_gateways", lambda *_a: [gateway])
    monkeypatch.setattr(local_agent, "_exe", lambda _pid: store / "old" / "agent-payload" / "python3")
    monkeypatch.setattr(local_agent, "_restart_when_idle", lambda g, _root: restarted.append(g))

    local_agent.adopt(store, home, store / "new" / "agent-payload")
    # `gateway restart` reloads launchd only when it finds the definition stale.
    assert running.read_bytes() == before and restarted == [gateway]
    assert f"{store}/new/agent-payload/bin/hermes" in plistlib.loads(idle.read_bytes())["ProgramArguments"][-1]
    assert launchctl == [["bootout", "gui/501/ai.hermes.gateway-work"]]


TASK = """<?xml version="1.0"?><Task><Actions><Exec><Command>wscript.exe</Command>
<Arguments>"{launcher}"</Arguments></Exec></Actions></Task>"""


@pytest.fixture
def windows(world, tmp_path, monkeypatch):
    store, home = world
    scripts, startup = home / "gateway-service", tmp_path / "Startup"
    scripts.mkdir()
    startup.mkdir()
    python = store / "old" / "agent-payload" / "tools" / "python" / "python.exe"
    launcher = scripts / "Hermes_Gateway.vbs"
    text = f'env.Item("HERMES_HOME") = "{home}"\r\nsh.Run """{python}"" -m hermes_cli.main gateway run"\r\n'
    launcher.write_text(text, encoding="utf-16", newline="")
    (scripts / "Hermes_Gateway.decide.vbs").write_text(text, encoding="utf-16", newline="")
    (scripts / "Hermes_Gateway.cmd").write_text(f'set "HERMES_HOME={home}"\r\n"{python}"\r\n', newline="")
    (startup / "Hermes_Gateway.vbs").write_text(f'target = "{launcher}"\r\n', encoding="utf-16", newline="")
    (startup / "Hermes_Gateway_other.vbs").write_text('target = "C:\\other.vbs"\r\n', encoding="utf-16", newline="")
    tasks, calls = {"Hermes_Gateway": TASK.format(launcher=launcher)}, []

    def schtasks(args, **_kw):
        calls.append(args[0])
        name = args[args.index("/TN") + 1]
        if args[0] == "/Delete":
            del tasks[name]
        if args[0] == "/Create":
            tasks[name] = open(args[args.index("/XML") + 1], encoding="utf-16").read()
        return 0, "", ""

    monkeypatch.setattr(services, "_windows_startup_dir", lambda: startup)
    monkeypatch.setattr(services, "_query_windows_task_xml", lambda name: (tasks.get(name), False))
    monkeypatch.setattr("hermes_cli.gateway_windows._exec_schtasks", schtasks)
    monkeypatch.setattr(local_agent, "service_manager", services.WindowsLogin)
    return scripts, startup, tasks, calls


def test_removal_on_windows_deletes_the_task_its_scripts_and_its_startup_entry(world, windows):
    store, home = world
    scripts, startup, tasks, _calls = windows
    local_agent.retire(store, home)
    assert not tasks and not list(scripts.glob("*.vbs")) and not list(scripts.glob("*.cmd"))
    assert [path.name for path in startup.iterdir()] == ["Hermes_Gateway_other.vbs"]
    assert not (store / "agent.json").exists()


def test_a_failed_removal_on_windows_puts_login_start_back(world, windows, monkeypatch):
    store, home = world
    scripts, startup, tasks, _calls = windows
    files = {path: path.read_bytes() for path in (*scripts.iterdir(), *startup.iterdir())}
    before = dict(tasks)
    (store / "agent.json").unlink()
    (store / "agent.json").mkdir()  # cannot be unlinked
    with pytest.raises(OSError):
        local_agent.retire(store, home)
    assert tasks == before
    assert {path: path.read_bytes() for path in files} == files


def test_an_update_on_windows_moves_every_script_and_keeps_its_encoding(world, windows):
    store, home = world
    scripts, _startup, tasks, _calls = windows
    before = {path: path.read_bytes() for path in scripts.iterdir()}
    local_agent.adopt(store, home, store / "new" / "agent-payload")
    for path, raw in before.items():
        encoding = "utf-16" if raw[:2] == b"\xff\xfe" else "utf-8"
        moved = raw.decode(encoding).replace(f"{store}/old/", f"{store}/new/")
        assert path.read_bytes() == moved.encode(encoding)
    assert tasks
