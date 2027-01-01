"""#173403: every explicit Windows gateway start goes through ONE launch path.

With the gateway Scheduled Task registered and enabled, ``start``, ``restart``, ``install --start-now``
and the post-update cold start run the task (``schtasks /Run``), so the gateway is the child of the
task's launcher and Task Scheduler's RestartOnFailure supervises it. Without an enabled task, or when
the task does not bring the gateway up, the console-less ``_spawn_detached()`` is used instead.

Everything here is faked (``schtasks``, the process table, the spawn, the platform): nothing touches
a real Scheduled Task, so it runs on Windows and on Linux CI alike.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import gateway as hermes_gateway
from hermes_cli import gateway_windows as gw
from hermes_cli import main as cli_main
from hermes_cli import main_install_repair
from hermes_cli.gateway_windows_launch import launch_gateway
from hermes_cli import update_cmd

_TASK = "Hermes_Gateway"


class FakeWindows:
    """A fake Task Scheduler plus process table. ``up`` is whether a gateway process is alive."""

    def __init__(self, *, registered=True, enabled=True, run_code=0, run_starts_gateway=True,
                 spawn_starts_gateway=True, xml_readable=True):
        self.registered, self.enabled, self.run_code = registered, enabled, run_code
        self.run_starts_gateway, self.spawn_starts_gateway = run_starts_gateway, spawn_starts_gateway
        self.xml_readable = xml_readable
        self.up = False
        self.late_gateway = False  # a gateway that shows up only after the readiness poll gave up
        self.schtasks: list[list[str]] = []
        self.spawns = 0

    @property
    def runs(self) -> list[list[str]]:
        return [a for a in self.schtasks if a[0] == "/Run"]

    def task_xml(self) -> str:
        xml = gw._build_scheduled_task_xml(_TASK, Path("C:/hermes/gateway-service/Hermes_Gateway.vbs"), None)
        value = "true" if self.enabled else "false"
        return xml.replace("<AllowStartOnDemand>true</AllowStartOnDemand>\n    <Enabled>true</Enabled>",
                           f"<AllowStartOnDemand>true</AllowStartOnDemand>\n    <Enabled>{value}</Enabled>")

    def exec_schtasks(self, args, timeout=None):
        self.schtasks.append(list(args))
        verb = args[0]
        if verb == "/Query":
            if not self.registered:
                return (1, "", "ERROR: The system cannot find the file specified.")
            if "/XML" in args:
                return (0, self.task_xml(), "") if self.xml_readable else (1, "", "boom")
            return (0, "", "")
        if verb == "/Run":
            if self.run_code == 0 and self.run_starts_gateway:
                self.up = True
            return (self.run_code, "", "ERROR: access denied" if self.run_code else "")
        return (0, "", "")

    def spawn(self, *args, **kwargs):
        self.spawns += 1
        self.up = self.spawn_starts_gateway
        return 4242

    def ready(self, *args, **kwargs):
        return [777] if self.up else []

    def live(self, *args, **kwargs):
        return [777] if (self.up or (self.late_gateway and self.runs)) else []


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_GATEWAY_INSTALL_START_ON_LOGIN", raising=False)
    monkeypatch.setattr(gw, "_assert_windows", lambda: None)
    monkeypatch.setattr(gw, "get_task_name", lambda: _TASK)
    monkeypatch.setattr(gw, "_print_start_attestation_warning", lambda: None)
    monkeypatch.setattr(gw, "_write_start_attestation", lambda *a, **k: None)
    monkeypatch.setattr(gw, "reconcile_scheduled_task", lambda name: False)
    monkeypatch.setattr(gw, "is_startup_entry_installed", lambda: False)
    monkeypatch.setattr(gw, "_gateway_pids", list)
    # update cold-start plumbing
    monkeypatch.setattr(cli_main, "_is_windows", lambda: True)
    monkeypatch.setattr(main_install_repair, "_is_windows", lambda: True)
    monkeypatch.setattr(update_cmd, "_desktop_owns_gateway_lifecycle", lambda: False)
    monkeypatch.setattr(hermes_gateway, "find_gateway_pids", lambda **k: [])

    def install(world: FakeWindows) -> FakeWindows:
        monkeypatch.setattr(gw, "_exec_schtasks", world.exec_schtasks)
        monkeypatch.setattr(gw, "_spawn_detached", world.spawn)
        monkeypatch.setattr(gw, "_wait_for_gateway_ready", world.ready)
        monkeypatch.setattr(gw, "_live_gateway_pids", world.live)
        return world

    return install


def _do_start():
    gw.start()


def _do_restart(monkeypatch):
    monkeypatch.setattr(gw, "stop", lambda: None)
    monkeypatch.setattr(gw, "_wait_for_gateway_absent", lambda timeout_s=0: True)
    monkeypatch.setattr(gw, "_mark_planned_restart", lambda: None)
    monkeypatch.setattr(hermes_gateway, "_wait_for_api_server_port_free", lambda *a, **k: None)
    gw.restart()


def _do_install(monkeypatch, world):
    monkeypatch.setattr(gw, "_console_can_answer", lambda: False)
    monkeypatch.setattr(gw, "_is_running_as_admin", lambda: True)
    monkeypatch.setattr(gw, "_write_task_script", lambda: Path("C:/hermes/gateway-service/Hermes_Gateway.cmd"))

    def create(name, script):
        world.registered = True
        return (True, f"Created Scheduled Task {name!r}")

    monkeypatch.setattr(gw, "_install_scheduled_task", create)
    monkeypatch.setattr(gw, "_remove_startup_entries", lambda: ([], []))
    gw.install(start_now=True, start_on_login=True)


def _do_update_cold_start(monkeypatch, world):
    update_cmd._cold_start_windows_gateway_after_update()


ENTRY_POINTS = ["start", "restart", "install", "update_cold_start"]


def _invoke(entry, monkeypatch, world):
    if entry == "start":
        _do_start()
    elif entry == "restart":
        _do_restart(monkeypatch)
    elif entry == "install":
        _do_install(monkeypatch, world)
    else:
        _do_update_cold_start(monkeypatch, world)


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_enabled_task_is_run_and_nothing_is_spawned(entry, env, monkeypatch, capsys):
    world = env(FakeWindows(registered=True, enabled=True))
    _invoke(entry, monkeypatch, world)
    assert world.runs == [["/Run", "/TN", _TASK]]
    assert world.spawns == 0
    assert "Scheduled Task" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_unreadable_task_state_still_tries_the_task(entry, env, monkeypatch):
    """An unreadable XML is not evidence of a disable (is_task_enabled -> None): fail open."""
    world = env(FakeWindows(registered=True, xml_readable=False))
    _invoke(entry, monkeypatch, world)
    assert len(world.runs) == 1 and world.spawns == 0


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_no_task_uses_the_direct_spawn(entry, env, monkeypatch, capsys):
    world = env(FakeWindows(registered=False))
    if entry == "start":
        monkeypatch.setattr(gw, "is_startup_entry_installed", lambda: True)  # an installed Startup entry
    if entry == "install":
        # install registers the task; for the no-task case take the "no login auto-start" branch.
        monkeypatch.setattr(gw, "_prompt_install_choices", lambda *a, **k: (True, False))
        gw.install(start_now=True, start_on_login=False)
    else:
        _invoke(entry, monkeypatch, world)
    assert world.runs == []
    assert world.spawns == 1
    assert "direct spawn" in capsys.readouterr().out


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_disabled_task_is_never_run(entry, env, monkeypatch):
    """A disabled task keeps meaning "don't run" (#169146): no /Run, whatever the entry point."""
    world = env(FakeWindows(registered=True, enabled=False))
    _invoke(entry, monkeypatch, world)
    assert world.runs == []


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_refused_run_falls_back_to_the_direct_spawn(entry, env, monkeypatch, capsys):
    world = env(FakeWindows(registered=True, run_code=1))
    _invoke(entry, monkeypatch, world)
    assert len(world.runs) == 1
    assert world.spawns == 1
    assert world.up
    out = capsys.readouterr().out
    assert "starting it directly" in out and "direct spawn" in out


@pytest.mark.parametrize("entry", ENTRY_POINTS)
def test_task_that_never_brings_the_gateway_up_falls_back(entry, env, monkeypatch):
    """/Run was accepted but no gateway appeared (e.g. session 0, nobody signed in): never leave it down."""
    world = env(FakeWindows(registered=True, run_starts_gateway=False))
    _invoke(entry, monkeypatch, world)
    assert len(world.runs) == 1
    assert world.spawns == 1
    assert world.up


@pytest.mark.parametrize("entry", ["start", "update_cold_start"])
def test_gateway_that_shows_up_late_is_not_doubled(entry, env, monkeypatch):
    world = env(FakeWindows(registered=True, run_starts_gateway=False))
    world.late_gateway = True
    _invoke(entry, monkeypatch, world)
    assert len(world.runs) == 1
    assert world.spawns == 0


def test_launch_reports_how_it_started(env):
    env(FakeWindows(registered=True))
    task = launch_gateway()
    assert (task.via, task.pid, task.ready_pids) == ("Scheduled Task", None, [777])
    env(FakeWindows(registered=False))
    direct = launch_gateway()
    assert (direct.via, direct.pid, direct.ready_pids) == ("direct spawn", 4242, [777])


def test_cold_start_after_update_still_fails_when_nothing_comes_up(env, monkeypatch):
    env(FakeWindows(registered=True, run_starts_gateway=False, spawn_starts_gateway=False))
    with pytest.raises(RuntimeError, match="did not become ready"):
        update_cmd._cold_start_windows_gateway_after_update()


@pytest.mark.parametrize("enabled,expected", [(True, True), (False, False)])
def test_is_task_enabled_reads_the_settings_flag(enabled, expected, env):
    env(FakeWindows(registered=True, enabled=enabled))
    assert gw.is_task_enabled() is expected


def test_is_task_enabled_is_none_when_unregistered_or_unreadable(env):
    env(FakeWindows(registered=False))
    assert gw.is_task_enabled() is None
    env(FakeWindows(registered=True, xml_readable=False))
    assert gw.is_task_enabled() is None
