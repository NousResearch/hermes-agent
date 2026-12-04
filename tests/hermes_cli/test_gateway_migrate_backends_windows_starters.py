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
from types import SimpleNamespace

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


_BY_HAND = [_EXE, "dashboard", "--no-open"]  # typed in a terminal: the default address, no starter of its own


@pytest.mark.parametrize("arguments", [
    "dashboard --status",  # lists the running backends and exits
    "dashboard --stop",  # stops them and exits
    "dashboard --no-open --status",
    "dashboard --stat",  # argparse takes an unambiguous abbreviation
    "dashboard --help",
    "dashboard -h",
    "dashboard register --name home",  # the sub-actions start no server
    "dashboard --no-open password",
], ids=lambda a: a.replace(" ", "_"))
def test_a_task_that_exits_without_serving_does_not_start_a_hand_started_backend(system, arguments):
    system["tasks"] = [_task(r"\Hermes status", _EXE, arguments)]
    assert gw.supervisor(6248, list(_BY_HAND)) == ("manual", None, None)
    assert gw.tasks_running(_dump(*system["tasks"]), [_EXE, *arguments.split()]) == []  # nor a process spelled alike


def test_a_serve_task_that_exits_without_serving_does_not_start_a_hand_started_serve(system):
    system["tasks"] = [_task(r"\Hermes serve status", _EXE, "serve --status")]
    assert gw.supervisor(6248, [_EXE, "serve"]) == ("manual", None, None)


def test_the_task_that_serves_is_the_starter_beside_one_that_only_reports(system):
    system["tasks"] = [_task(r"\Hermes status", _EXE, "dashboard --status"),
                       _task(r"\Hermes Dashboard", _EXE, "dashboard --no-open --port 9119")]
    assert gw.supervisor(6248, list(_BY_HAND)) == ("scheduled-task", "Hermes Dashboard", None)


def test_a_startup_entry_that_exits_without_serving_does_not_start_a_hand_started_backend(system):
    (system["startup"] / "Hermes status.cmd").write_text(f'"{_EXE}" dashboard --status\r\n')
    assert gw.supervisor(6248, list(_BY_HAND)) == ("manual", None, None)


def test_a_hand_started_backend_beside_a_status_task_is_moved_and_the_task_left_alone(home, system, capsys,
                                                                                      monkeypatch):
    """The move records the backend as started by hand, so no task is disabled, and undoing it starts the
    backend again from its recorded command instead of running the task that only reports."""
    system["tasks"] = [_task(r"\Hermes status", _EXE, "dashboard --status")]
    sup, unit, path = gw.supervisor(6248, list(_BY_HAND))
    host = _writable(WindowsHost)(home)
    host.backends = lambda: [BackendItem(supervisor=sup, running=True, pid=4242, argv=list(_BY_HAND), unit=unit,
                                         unit_path=path, hermes_home=str(home), this_home=True)] \
        if host.old["active"] else []

    code, out = _moved(host, home, capsys)

    assert code == engine.EXIT_OK, out
    rec = json.loads((home / "backend_migration.json").read_text())["old_backend"]
    assert (rec["supervisor"], rec["unit"]) == ("manual", None)
    schtasks, respawned = [], []
    monkeypatch.setattr(gw, "_schtasks", lambda args: schtasks.append(args) or (0, "", ""))
    real = SimpleNamespace(home=home, _respawn_manual=lambda rec, env, argv: respawned.append(argv) or 4243)
    gw.disable_backend(real, rec)
    gw.enable_backend(real, rec)
    assert gw.start_backend(real, rec, None, list(_BY_HAND)) == 4243
    assert schtasks == [] and respawned == [_BY_HAND]


def _server_parsers():
    """The ``dashboard`` and ``serve`` parsers as ``hermes`` builds them."""
    import argparse
    from hermes_cli.subcommands.dashboard import build_dashboard_parser
    commands = argparse.ArgumentParser(prog="hermes").add_subparsers(dest="command")
    build_dashboard_parser(commands, cmd_dashboard=lambda args: None, cmd_dashboard_register=lambda args: None)
    return commands.choices["dashboard"], commands.choices["serve"]


#: Every other ``dashboard`` / ``serve`` option: the command still starts a server with it.
_SERVING_OPTIONS = {"--port", "--host", "--insecure", "--skip-build", "--isolated", "--open-profile", "--no-open",
                    "--external-supervisor", "--tui", "--ssh-session-token-file", "--ssh-owner-nonce"}


def test_every_dashboard_and_serve_option_is_known_to_serve_or_to_exit():
    """A new option or sub-action of ``hermes dashboard`` / ``hermes serve`` fails here until it is filed:
    under ``gw._EXITS_WITHOUT_SERVING`` / ``gw._ACTIONS_WITHOUT_SERVING`` when the command prints or acts and
    exits (as ``--status`` and ``--stop`` do), else under ``_SERVING_OPTIONS`` above."""
    import argparse
    options, actions = set(), set()
    for parser in _server_parsers():
        for action in parser._actions:
            options.update(action.option_strings)
            if isinstance(action, argparse._SubParsersAction):
                actions.update(action.choices)
    assert options == _SERVING_OPTIONS | set(gw._EXITS_WITHOUT_SERVING)
    assert not _SERVING_OPTIONS & set(gw._EXITS_WITHOUT_SERVING)
    assert actions == set(gw._ACTIONS_WITHOUT_SERVING)
    # an abbreviation of an exiting option is read as that option, so no serving option may be one
    assert not [o for o in _SERVING_OPTIONS for e in gw._EXITS_WITHOUT_SERVING if e.startswith(o)]


def test_the_options_filed_as_exiting_exit_before_a_server_starts(monkeypatch):
    """``--status`` and ``--stop`` leave ``cmd_dashboard`` through SystemExit before anything is started."""
    from hermes_cli import main as hermes_main
    monkeypatch.setattr(hermes_main, "_report_dashboard_status", lambda host, port: None)
    monkeypatch.setattr(hermes_main, "_find_stale_dashboard_pids", lambda scope_home=None: [])
    monkeypatch.setattr(hermes_main, "_dashboard_validate_serve_args",
                        lambda *a, **k: pytest.fail("went on to start a server"))
    dashboard, serve = _server_parsers()
    for parser in (dashboard, serve):
        for option in sorted(set(gw._EXITS_WITHOUT_SERVING)):
            with pytest.raises(SystemExit):
                hermes_main.cmd_dashboard(parser.parse_args([option]))
