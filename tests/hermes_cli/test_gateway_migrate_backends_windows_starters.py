"""What starts an old Windows backend at sign-in, found whatever form the running process has.

``hermes update`` stops a task-started dashboard and relaunches it itself; after an interpreter change
the relaunched process is ``python.exe -I -I -c <inline launcher source>`` (``venv_sync.relaunch_command``),
not a child of the Schedule service and with no ``hermes.exe dashboard ...`` on its command line. The task
still starts the old dashboard at the next sign-in, so the move must find it from the task definition
(this installation's ``hermes.exe``, the backend's subcommand and address), disable it, and put it back on
a rollback. Task Scheduler, the process table and the Startup folder are passed in as data.
"""

from __future__ import annotations

import json

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import gateway_migrate_backends_windows as gw
from hermes_cli.gateway_migrate_backends import BackendItem
from tests.hermes_cli import test_gateway_migrate_backends_windows as windows_tests
from tests.hermes_cli.test_gateway_migrate_backends_apply import _args
from tests.hermes_cli.test_gateway_migrate_backends_windows import _EXE, WindowsHost, _dump, _moved, _task

home = windows_tests.home  # the same Hermes home, standard root and fakes as the Windows apply tests
_standard_root = windows_tests._standard_root

_ROOT = r"C:\Users\u\AppData\Local\hermes\hermes-agent"
_PY_NEW = r"C:\Users\u\AppData\Local\hermes\tools\python-3.14.9-win32-x64\python.exe"
_TASK_ARGS = "dashboard --no-open --host 0.0.0.0 --port 9119"


def _inline(*args: str) -> list[str]:
    """The relaunched backend's argv: ``venv_sync.relaunch_command`` re-entering ``hermes.exe``."""
    argv = [_EXE, *args]
    source = (f"import sys, runpy; sys.path.insert(0, {_ROOT!r}); sys.argv = {argv!r}; "
              f"sys._hermes_relaunched = True; runpy.run_path({_EXE!r}, run_name='__main__')")
    return [_PY_NEW, "-I", "-I", "-c", source]


_RELAUNCHED = _inline(*_TASK_ARGS.split())


@pytest.fixture
def system(tmp_path, monkeypatch):
    """No Schedule-service ancestor (the update relaunched it), an empty Startup folder, and the tasks the
    test registers in ``system["tasks"]``."""
    state = {"tasks": []}
    startup = tmp_path / "Startup"
    startup.mkdir()
    monkeypatch.setattr(gw, "startup_dirs", lambda: [startup])
    monkeypatch.setattr(gw, "_on_path", lambda name: None)
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: 700)
    monkeypatch.setattr(gw, "_ancestors", lambda pid: [(5128, "python.exe"), (1696, "cmd.exe")])
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: _dump(*state["tasks"]))
    state["startup"] = startup
    return state


@pytest.mark.parametrize("argv", [
    _RELAUNCHED,  # the 1b shape: a new interpreter, -I -I -c, the launcher's source inline
    [_PY_NEW, "-I", _EXE, "dashboard", "--port", "9119", "--host", "0.0.0.0", "--no-open"],  # its options reordered
], ids=["inline-launcher", "reordered"])
def test_a_relaunched_backend_is_tied_to_the_task_that_starts_it_at_sign_in(system, argv):
    system["tasks"] = [_task(r"\Hermes Dashboard", _EXE, _TASK_ARGS)]
    assert gw.supervisor(6248, list(argv)) == ("scheduled-task", "Hermes Dashboard", None)


def test_a_task_naming_no_address_starts_a_backend_on_the_default_address(system):
    system["tasks"] = [_task(r"\Hermes Dashboard", _EXE, "dashboard --no-open")]
    assert gw.supervisor(6248, _inline("dashboard")) == ("scheduled-task", "Hermes Dashboard", None)


@pytest.mark.parametrize("task", [
    _task(r"\Other port", _EXE, "dashboard --no-open --host 0.0.0.0 --port 9200"),  # another address
    _task(r"\Other install", r"C:\B\hermes.exe", _TASK_ARGS),  # another installation's hermes.exe
    _task(r"\Serve", _EXE, "serve --host 0.0.0.0 --port 9119"),  # another subcommand
    _task(r"\Other profile", _EXE, "-p work " + _TASK_ARGS),  # another home's profile
    _task(r"\Disabled", _EXE, _TASK_ARGS, enabled=False),  # starts nothing at sign-in
])
def test_a_hand_started_backend_with_no_starter_of_its_own_stays_hand_started(system, task):
    system["tasks"] = [task]
    assert gw.supervisor(6248, list(_RELAUNCHED)) == ("manual", None, None)


def test_two_tasks_that_start_the_relaunched_backend_are_printed_steps(system):
    system["tasks"] = [_task(r"\Morning", _EXE, _TASK_ARGS), _task(r"\Login", _EXE, "dashboard --port 9119 "
                                                                    "--host 0.0.0.0")]
    sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
    assert (sup, unit, path) == ("scheduled-task", None, None)
    item = BackendItem(supervisor=sup, running=True, pid=6248, argv=list(_RELAUNCHED), unit=unit, unit_path=path)
    assert gw.drive_kind(item, _writable(WindowsHost)(system["startup"]))[0] == "windows"


def test_a_startup_entry_that_starts_the_relaunched_backend_is_its_supervisor(system):
    entry = system["startup"] / "Hermes dashboard.cmd"
    entry.write_text(f'"{_EXE}" {_TASK_ARGS}\r\n')
    assert gw.supervisor(6248, list(_RELAUNCHED)) == ("startup-folder", entry.name, str(entry))


def test_an_unprovable_startup_entry_beside_a_relaunched_backend_is_printed_steps(system):
    (system["startup"] / "dash.cmd").write_text(f"hermes {_TASK_ARGS}\r\n")  # a bare name: install unknown
    sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
    assert (sup, unit, path) == ("startup-folder", None, None)
    item = BackendItem(supervisor=sup, running=True, pid=6248, argv=list(_RELAUNCHED), unit=unit, unit_path=path)
    assert gw.drive_kind(item, _writable(WindowsHost)(system["startup"]))[0] == "windows"


def _writable(cls):
    class Host(cls):
        task_writable = True
    return Host


def test_the_relaunched_backends_task_is_disabled_by_the_move_and_put_back_by_restore(home, system, capsys):
    """The 1b run end to end: the task is disabled with the move (not left to start the old dashboard beside
    the gateway at sign-in), recorded, re-enabled and run again by --restore."""
    system["tasks"] = [_task(r"\Hermes Dashboard", _EXE, _TASK_ARGS)]
    sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
    host = _writable(WindowsHost)(home)
    host.backends = lambda: [BackendItem(supervisor=sup, running=True, pid=4242, argv=list(_RELAUNCHED), unit=unit,
                                         unit_path=path, hermes_home=str(home), this_home=True)]

    code, out = _moved(host, home, capsys)

    assert code == engine.EXIT_OK, out
    assert host.calls[2:] == ["install_gateway", "old_stop", "old_disable", "gateway_start"]
    rec = json.loads((home / "backend_migration.json").read_text())["old_backend"]
    assert (rec["supervisor"], rec["unit"], rec["unit_file_state"]) == ("scheduled-task", "Hermes Dashboard", "enabled")
    assert "its task Hermes Dashboard disabled" in out

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_OK
    assert host.calls[-2:] == ["old_enable", "old_start"]
