"""Windows rollback and ``--restore`` of ``hermes gateway migrate --backends``: what puts the old backend back
(its task, its Startup-folder entry, its by-hand steps) and the runs that may not. Task Scheduler and the
process table are fakes passed in as data; nothing here changes the machine.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import gateway_migrate_backends_windows as gw
from hermes_cli.gateway_migrate_backends import BackendItem
from tests.hermes_cli.test_gateway_migrate_backends_apply import FakeHost, _args, _files
from tests.hermes_cli import test_gateway_migrate_backends_windows as windows_tests
from tests.hermes_cli.test_gateway_migrate_backends_windows import _ARGS, _BACKEND, _EXE, WindowsHost, _moved

home = windows_tests.home  # the same Hermes home, standard root and fakes as the Windows apply tests
_standard_root = windows_tests._standard_root


@pytest.mark.platforms("windows")
def test_the_by_hand_file_step_copies_the_backup_as_powershell_and_command_prompt_run_it(tmp_path):
    """Windows PowerShell's ``copy`` rejects ``/Y`` (a positional parameter error) and overwrites without it."""
    backup = tmp_path / "config.yaml.bak"
    backup.write_text("old: 1\n", encoding="utf-8")
    step = engine._file_step({"backups": {"config": str(backup)}}, r"C:\h", "config", "config.yaml")
    assert step == f'copy "{backup}" "C:\\h\\config.yaml"'


def test_a_startup_folder_backend_is_started_again_from_its_recorded_command_line(home, capsys):
    """Explorer opens a Startup-folder entry only at sign-in: a rollback moves the entry back and starts the
    backend again from the command line and environment the move recorded, as for a hand-started one."""
    host = WindowsHost(home)
    host.supervisor_name = "startup-folder"
    host.gateway_lies = True  # /api/status never answers 200
    started = []

    def old_start(rec, launcher_env, argv=None):
        started.append((argv, (launcher_env or {}).get("HERMES_DASHBOARD_BASIC_AUTH_USERNAME")))
        return FakeHost.old_start(host, rec, launcher_env, argv)

    host.old_start = old_start
    code, out = _moved(host, home, capsys)

    assert code == engine.EXIT_ROLLED_BACK, out
    assert host.calls[-2:] == ["old_enable", "old_start"] and started == [(_BACKEND, "spike")]


@pytest.mark.parametrize("caller", [{"elevated": True, "session": 1}, {"elevated": False, "session": 0}])
def test_restore_and_recovery_refuse_the_runs_the_move_refuses(home, capsys, caller):
    """--restore and the rollback of an unfinished run start the old backend and the gateway again: from an
    elevated or session-0 run they would run under its token or in its session, as the move would."""
    host = WindowsHost(home)
    host.supervisor_name = "manual"
    assert engine.cmd_apply(host, _args()) == engine.EXIT_OK
    host.caller = caller
    host.calls.clear()
    capsys.readouterr()

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_BLOCKED
    engine.write_manifest(home, {**(engine.read_manifest(home) or {}), "state": "failed"})  # an unfinished run
    assert engine.cmd_apply(host, _args()) == engine.EXIT_BLOCKED
    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_BLOCKED

    assert host.calls == [] and capsys.readouterr().out.count("This command runs") == 3


@pytest.mark.parametrize("state", ["enabled", "disabled"])
def test_the_old_task_is_run_again_and_keeps_its_enablement(monkeypatch, state):
    """Task Scheduler refuses to run a disabled task ("could not run because it is disabled"), and a task can be
    disabled while its instance runs: the rollback enables it for the run and disables it again."""
    task = {"enabled": False, "runs": 0}  # the move disabled it

    def schtasks(args):
        if args[0] == "/Change":
            task["enabled"] = args[-1] == "/ENABLE"
        elif args[0] == "/Run" and not task["enabled"]:
            return 1, "", 'ERROR: The scheduled task "Dash" could not run because it is disabled.'
        elif args[0] == "/Run":
            task["runs"] += 1
        return 0, "SUCCESS", ""

    monkeypatch.setattr(gw, "_schtasks", schtasks)
    rec = {"supervisor": "scheduled-task", "unit": "Dash", "unit_file_state": state}
    gw.enable_backend(None, rec)  # the rollback's re-enable step, then its start step
    gw.start_backend(None, rec, None, None)

    assert task == {"enabled": state == "enabled", "runs": 1}


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_task_whose_enablement_cannot_be_read_is_refused_before_anything_changes(home, capsys, dry_run):
    """A rollback puts the task's enablement back as recorded: an unreadable one (schtasks failed) would be
    taken as enabled and could enable a task the user had disabled."""
    host = WindowsHost(home)
    host.task_writable = True
    host.windows_task_state = lambda name: None
    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = " ".join(capsys.readouterr().out.split())
    assert code == engine.EXIT_BLOCKED and host.calls == [], out
    assert "Whether the task Hermes Dashboard is enabled cannot be read" in out


@pytest.mark.parametrize("ancestor", [True, False])
def test_a_task_and_a_startup_entry_that_both_start_the_backend_are_printed_steps(tmp_path, monkeypatch, ancestor):
    """The move retires one launcher: with a Startup-folder entry beside the task, disabling the task alone
    would leave the entry starting the old backend beside the gateway at the next sign-in."""
    entry = tmp_path / "Hermes dashboard.cmd"
    entry.write_text(f'"{_EXE}" {_ARGS}\r\n')
    monkeypatch.setattr(gw, "startup_dirs", lambda: [tmp_path])
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: 700)
    monkeypatch.setattr(gw, "_ancestors", lambda pid: [(700, "svchost.exe")] if ancestor else [(10, "python.exe")])
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: "<xml/>")
    monkeypatch.setattr(gw, "tasks_running", lambda xml, argv, **kw: [("Hermes Dashboard", True)])
    sup, unit, path = gw.supervisor(42, list(_BACKEND))
    assert (sup, unit, path) == ("scheduled-task", "Hermes Dashboard", str(entry))

    item = BackendItem(supervisor=sup, running=True, argv=list(_BACKEND), unit=unit, unit_path=path)
    kind, why = gw.drive_kind(item, WindowsHost(tmp_path / "home"))
    assert kind == "windows" and "Hermes Dashboard" in why and str(entry) in why
    steps = gw.manual_steps("0.0.0.0", 9119, item, home=r"C:\h")
    assert 'schtasks /Change /TN "Hermes Dashboard" /DISABLE' in steps
    assert any(s.startswith("move ") and str(entry) in s for s in steps)


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_startup_entry_in_the_all_users_folder_is_printed_steps_and_nothing_stops(home, capsys, monkeypatch, dry_run):
    """A standard user cannot move an entry out of the all-users Startup folder (and moving it would change
    sign-in for every user): refused before the old backend is stopped, not after the park fails."""
    monkeypatch.setenv("PROGRAMDATA", r"C:\ProgramData")
    entry = r"C:\ProgramData\Microsoft\Windows\Start Menu\Programs\StartUp\Hermes Dashboard.lnk"
    host = WindowsHost(home)
    host.supervisor_name = "startup-folder"
    real_backends = host.backends
    host.backends = lambda: [dataclasses.replace(i, unit_path=entry) for i in real_backends()]
    before = _files(home)
    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = " ".join(capsys.readouterr().out.split())
    assert code == engine.EXIT_UNSUPPORTED and host.calls == [] and _files(home) == before, out
    assert "all-users Startup folder" in out and f'move "{entry}"' in out


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_stale_parked_startup_entry_is_refused_before_anything_stops(home, capsys, dry_run):
    """A ``backend_migration`` copy left from an earlier move by hand: parking the live entry would fail after
    the stop, and a rollback could move the stale copy into the Startup folder."""
    host = WindowsHost(home)
    host.supervisor_name = "startup-folder"
    stale = home / "backend_migration" / "Hermes Dashboard.lnk"
    stale.parent.mkdir()
    stale.write_bytes(b"stale")
    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = " ".join(capsys.readouterr().out.split())
    assert code == engine.EXIT_BLOCKED and host.calls == [] and stale.read_bytes() == b"stale", out
    assert f"{stale} already exists" in out


@pytest.mark.parametrize("alive", [False, True])
def test_a_task_end_refused_in_another_language_is_judged_by_the_process(monkeypatch, alive):
    """``schtasks /End`` says "not running" in the display language: a backend that exited just before is
    told apart from a real failure by its recorded process, not by English text."""
    monkeypatch.setattr(gw, "_schtasks", lambda args: (1, "", "FEHLER: Die Aufgabe wird nicht ausgeführt."))
    monkeypatch.setattr(gw, "terminate_tree", lambda host, pid, started: None)
    monkeypatch.setattr(gw.time, "sleep", lambda s: None)
    host = SimpleNamespace(same_process=lambda pid, started: alive)
    rec = {"supervisor": "scheduled-task", "unit": "Dash", "pid": 42, "start_time": 1.0}
    if alive:
        with pytest.raises(RuntimeError, match="could not end the task Dash"):
            gw.stop_backend(host, rec)
    else:
        gw.stop_backend(host, rec)  # gone already: nothing to end


def test_another_installations_startup_entry_beside_the_task_is_never_named_for_a_move(tmp_path, monkeypatch):
    """An entry with the same arguments whose ``hermes.exe`` is another installation's is not this backend's
    to move: the steps must never tell the user to move it into this home's folder."""
    monkeypatch.setattr(gw, "_on_path", lambda name: r"C:\B\hermes.exe")
    (tmp_path / "other.cmd").write_text(r"C:\B\hermes.exe " + _ARGS)
    monkeypatch.setattr(gw, "startup_dirs", lambda: [tmp_path])
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: None)
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: "<xml/>")
    monkeypatch.setattr(gw, "tasks_running", lambda xml, argv, **kw: [("Hermes Dashboard", True)])
    sup, unit, path = gw.supervisor(42, list(_BACKEND))
    assert (sup, unit, path) == ("scheduled-task", "Hermes Dashboard", None)
    item = BackendItem(supervisor=sup, running=True, argv=list(_BACKEND), unit=unit, unit_path=path)
    assert not any("other.cmd" in step for step in gw.manual_steps("0.0.0.0", 9119, item, home=r"C:\h"))


def _beside_the_task(tmp_path, monkeypatch, name, text):
    """A backend its task starts, with one Startup-folder entry *name* (*text*) beside it."""
    startup = tmp_path / "Startup"
    startup.mkdir()
    (startup / name).write_text(text)
    monkeypatch.setattr(gw, "startup_dirs", lambda: [startup])
    monkeypatch.setattr(gw, "_on_path", lambda name: r"C:\B\hermes.exe")
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: None)
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: "<xml/>")
    monkeypatch.setattr(gw, "tasks_running", lambda xml, argv, **kw: [("Hermes Dashboard", True)])
    sup, unit, path = gw.supervisor(42, list(_BACKEND))
    return BackendItem(supervisor=sup, running=True, argv=list(_BACKEND), unit=unit, unit_path=path)


def _task_host(home):
    host = WindowsHost(home)
    host.task_writable = True  # this user may disable the task: only the entry beside it is judged
    return host


def test_an_unowned_startup_entry_for_this_home_beside_the_task_is_printed_steps(home, monkeypatch, tmp_path):
    """An entry that sets HERMES_HOME to this home and runs this backend's command, which this installation
    cannot show it owns: the move would leave it, and it would start the old backend beside the gateway at
    the next sign-in. Refused, named, and never moved by the printed steps."""
    item = _beside_the_task(tmp_path, monkeypatch, "mine.cmd", f'set "HERMES_HOME={home}"\r\n"{_EXE}" {_ARGS}\r\n')
    assert item.unit_path is None
    kind, why = gw.drive_kind(item, _task_host(home))
    entry = str(tmp_path / "Startup" / "mine.cmd")
    assert kind == "windows" and "Hermes Dashboard" in why and entry in why and "by hand" in why
    assert not any(step.startswith("move ") and entry in step
                   for step in gw.manual_steps("0.0.0.0", 9119, item, home=str(home)))


@pytest.mark.parametrize(("name", "text"), [
    ("other-home.cmd", 'set "HERMES_HOME=C:\\other\\home"\r\n"{exe}" {args}\r\n'),  # another home
    ("other-install.cmd", "C:\\B\\hermes.exe {args}\r\n"),  # another installation's hermes.exe
])
def test_a_startup_entry_clearly_for_another_home_or_install_leaves_the_task_move(home, monkeypatch, tmp_path,
                                                                                    name, text):
    item = _beside_the_task(tmp_path, monkeypatch, name, text.format(exe=_EXE, args=_ARGS))
    assert gw.drive_kind(item, _task_host(home)) == ("scheduled-task", None)
