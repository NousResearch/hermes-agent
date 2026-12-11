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
_QUERY_TASKS = gw._query_tasks_xml  # the real reader: the `system` fixture stands in for it
_BROKEN = "\r\n<!-- \\Broken -->\r\n<Task><Actions>"  # a task whose definition does not parse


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


def _answers(monkeypatch, answer):
    """Task Scheduler answers ``schtasks /Query /XML`` with *answer* ``(code, stdout, stderr)``."""
    monkeypatch.setattr(gw, "_query_tasks_xml", _QUERY_TASKS)
    monkeypatch.setattr("hermes_cli.gateway_windows._exec_schtasks", lambda args, timeout=0: answer)


@pytest.mark.parametrize("answer", [
    (1, "", "ERROR: Access is denied."),
    (124, "", "schtasks timed out after 30s"),
    (0, "", ""),  # no dump at all: not a list with no tasks in it
], ids=["refused", "timed-out", "empty"])
def test_a_task_list_that_cannot_be_read_does_not_pass_for_a_backend_started_by_hand(system, monkeypatch, answer):
    """The task that started a relaunched backend still starts it at the next sign-in. With no task list,
    nothing shows there is no such task, so the move is not the engine's to make."""
    _answers(monkeypatch, answer)
    sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
    assert (sup, unit, path) == ("unknown", None, None)
    item = BackendItem(supervisor=sup, running=True, pid=6248, argv=list(_RELAUNCHED), unit=unit, unit_path=path)
    assert gw.drive_kind(item, _writable(WindowsHost)(system["startup"])) == ("windows", None)


def test_a_startup_entry_beside_an_unread_task_list_is_named_in_the_steps_and_left_alone(system, monkeypatch):
    entry = system["startup"] / "Hermes dashboard.cmd"
    entry.write_text(f'"{_EXE}" {_TASK_ARGS}\r\n')
    _answers(monkeypatch, (1, "", "ERROR: Access is denied."))
    sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
    assert (sup, unit, path) == ("unknown", None, str(entry))  # not startup-folder: a task may start it too
    item = BackendItem(supervisor=sup, running=True, pid=6248, argv=list(_RELAUNCHED), unit=unit, unit_path=path)
    assert gw.drive_kind(item, _writable(WindowsHost)(system["startup"])) == ("windows", None)
    steps = gw.manual_steps("0.0.0.0", 9119, item, home=r"C:\Users\u\AppData\Local\hermes")
    assert "taskkill /PID 6248 /T /F" in steps and "# and remove whatever starts it at sign-in" in steps
    assert any(s.startswith(f'move "{entry}" ') for s in steps)


@pytest.mark.parametrize(("tasks", "ancestors", "expected"), [
    ([_BROKEN], [(5128, "python.exe")], ("unknown", None, None)),
    ([_task(r"\Other port", _EXE, "dashboard --no-open --host 0.0.0.0 --port 9200"), _BROKEN],
     [(5128, "python.exe")], ("unknown", None, None)),
    # one task is known to start it, but the unread one may start it too: which to disable is not proven
    ([_task(r"\Hermes Dashboard", _EXE, _TASK_ARGS), _BROKEN], [(5128, "python.exe")], ("unknown", None, None)),
    ([_task(r"\Hermes Dashboard", _EXE, _TASK_ARGS), _BROKEN], [(700, "svchost.exe")],
     ("scheduled-task", None, None)),
], ids=["only-unread", "unread-beside-another", "unread-beside-its-task", "started-by-task-scheduler"])
def test_a_task_whose_definition_cannot_be_read_may_be_the_one_that_starts_the_backend(system, monkeypatch, tasks,
                                                                                       ancestors, expected):
    system["tasks"] = tasks
    monkeypatch.setattr(gw, "_ancestors", lambda pid: ancestors)
    assert gw.supervisor(6248, list(_RELAUNCHED)) == expected


def test_a_task_list_cut_short_does_not_pass_for_a_backend_started_by_hand(system, monkeypatch):
    dump = _dump(_task(r"\Other port", _EXE, "dashboard --no-open --host 0.0.0.0 --port 9200"),
                 _task(r"\Hermes Dashboard", _EXE, _TASK_ARGS))
    _answers(monkeypatch, (0, dump[:dump.rindex("<Command>")], ""))
    assert gw.supervisor(6248, list(_RELAUNCHED)) == ("unknown", None, None)


_OTHER = _task(r"\\Other", "notepad.exe", "")
_ITS_TASK = _task(r"\\Hermes Dashboard", _EXE, _TASK_ARGS)
_WHOLE = _dump(_OTHER, _ITS_TASK)


@pytest.mark.parametrize("dump", [
    _WHOLE[:_WHOLE.index(_ITS_TASK)],  # every task it shows is complete, but </Tasks> never came
    _WHOLE[:_WHOLE.index(_ITS_TASK) + 12],  # cut inside the next task's name
    _dump(_OTHER, "\r\n<!-- \\Hermes Dashboard -->\r\n"),  # a name with no definition after it
    _dump(_OTHER) + "<!-- \\Hermes",  # text after the closing </Tasks>
    _OTHER + "\r\n<!-- \\Hermes",  # no wrapper: the next task's name is cut
    _OTHER + "\r\n<!-- \\Hermes Dashboard -->\r\n",
    _OTHER + _ITS_TASK[:_ITS_TASK.index("<Settings>")],
], ids=["between-tasks", "in-the-next-name", "name-without-a-task", "after-the-end", "bare-in-the-next-name",
        "bare-name-without-a-task", "bare-unclosed-task"])
def test_a_task_list_cut_after_a_whole_task_does_not_pass_for_a_backend_started_by_hand(system, monkeypatch, dump):
    """Every task such a dump shows is complete and none runs the backend, but the one that does may be
    in the part that never arrived."""
    _answers(monkeypatch, (0, dump, ""))
    unread: list[str] = []
    assert gw.tasks_running(dump, list(_RELAUNCHED), unread=unread) == [] and unread
    assert gw.supervisor(6248, list(_RELAUNCHED)) == ("unknown", None, None)


@pytest.mark.parametrize(("dump", "tasks"), [
    ("<Tasks></Tasks>", []),
    ("\r\n<Tasks>\r\n</Tasks>\r\n", []),
    ("<Tasks/>", []),
    ("", []),
    (_WHOLE, [("Hermes Dashboard", True)]),
    ("\ufeff" + _WHOLE, [("Hermes Dashboard", True)]),
    (_OTHER + _ITS_TASK, [("Hermes Dashboard", True)]),  # named documents one after another, no wrapper
    ("\ufeff" + _OTHER + _ITS_TASK, [("Hermes Dashboard", True)]),
], ids=["no-tasks", "no-tasks-spaced", "no-tasks-self-closed", "empty", "wrapped", "wrapped-bom", "bare", "bare-bom"])
def test_a_whole_task_list_is_read_with_nothing_left_unread(dump, tasks):
    unread: list[str] = []
    assert gw.tasks_running(dump, list(_RELAUNCHED), unread=unread) == tasks
    assert unread == []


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


@pytest.mark.parametrize(("name", "line"), [
    ("Dashboard.cmd", f'"{_EXE}" dashboard --no-open & rem check with hermes dashboard --status'),
    ("Dashboard.cmd", f'"{_EXE}" dashboard --no-open&rem hermes dashboard --stop'),
    ("Dashboard.cmd", f'"{_EXE}" dashboard --no-open && echo see hermes dashboard --help'),
    ("Dashboard.cmd", f'"{_EXE}" dashboard --no-open || "{_EXE}" dashboard --status'),
    ("Dashboard.cmd", f'"{_EXE}" dashboard --no-open | findstr /v --status'),
    ("Dashboard.cmd", f'"{_EXE}" dashboard --no-open >> dashboard.log 2>&1 --status'),
    ("Dashboard.ps1", f'{_EXE} dashboard --no-open # check with hermes dashboard --status'),
    ("Dashboard.ps1", f'{_EXE} dashboard --no-open; {_EXE} dashboard --status'),
    ("Dashboard.cmd", f'"{_EXE}" dashboard --stop & "{_EXE}" dashboard --no-open'),  # stops the old one, then serves
], ids=lambda v: v.split("hermes.exe", 1)[-1].strip('" ').replace(" ", "_") if "hermes.exe" in v else v)
def test_only_the_hermes_commands_own_arguments_decide_whether_a_startup_entry_serves(system, name, line):
    """Words after a shell operator, a redirection or a comment belong to no ``hermes`` argument: the entry
    still starts the backend at sign-in, so the move must park it."""
    entry = system["startup"] / name
    entry.write_text(line + "\r\n")
    assert gw.supervisor(6248, list(_BY_HAND)) == ("startup-folder", name, str(entry))


@pytest.mark.parametrize("line", [
    f'"{_EXE}" dashboard --status>>dashboard.log',  # the redirection is attached to the option
    f'"{_EXE}" dashboard --stop 2>nul',
    f'"{_EXE}" dashboard --status&rem "{_EXE}" dashboard --no-open',  # the serving command is only a comment
    f'"{_EXE}" dashboard --status & "{_EXE}" gateway run',  # the second command is no dashboard
], ids=lambda v: v.split("hermes.exe", 1)[-1].strip('" ').replace(" ", "_"))
def test_a_startup_entry_whose_hermes_command_only_reports_is_no_starter_whatever_follows_it(system, line):
    (system["startup"] / "Dashboard.cmd").write_text(line + "\r\n")
    assert gw.supervisor(6248, list(_BY_HAND)) == ("manual", None, None)


def test_a_script_with_a_line_that_serves_and_a_line_that_reports_is_the_starter(system):
    entry = system["startup"] / "Dashboard.cmd"
    entry.write_text(f'@echo off\r\n"{_EXE}" dashboard --status\r\n"{_EXE}" dashboard --no-open\r\n')
    assert gw.supervisor(6248, list(_BY_HAND)) == ("startup-folder", entry.name, str(entry))


@pytest.mark.parametrize("arguments", [
    "dashboard -p register --isolated",  # a profile named like a sub-action
    "dashboard --profile password",
    "-p register dashboard --no-open",
    "dashboard --host password",  # a host named like one
    "dashboard --ho password",  # argparse reads the abbreviation as --host
    "serve --open-profile register",
], ids=lambda a: a.replace(" ", "_"))
def test_an_options_value_is_not_read_as_an_option_or_a_sub_action(system, arguments):
    system["tasks"] = [_task(r"\Hermes Dashboard", _EXE, arguments)]
    assert gw.supervisor(6248, [_EXE, *arguments.split()]) == ("scheduled-task", "Hermes Dashboard", None)
    assert not gw._exits_without_serving(arguments.split())


@pytest.mark.parametrize("arguments", [
    "dashboard --host localhost register",  # the sub-action after an option and its value
    "dashboard -p work --status",
    "-p status dashboard --stop",
    "dashboard --host=password password",
    "serve --ssh-owner-nonce --status",  # argparse takes no option for a value: it refuses the line
], ids=lambda a: a.replace(" ", "_"))
def test_a_filtered_word_after_an_options_value_still_counts(arguments):
    assert gw._exits_without_serving(arguments.split())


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
    # an option that takes a value is filed as one, so its value is never read as an option or a sub-action;
    # the profile flag is the top-level parser's (hermes strips it wherever it sits)
    from hermes_cli._parser import scan_profile_flag
    takes_value = {o for parser in _server_parsers() for action in parser._actions if action.nargs != 0
                   for o in action.option_strings}
    profile = {flag for flag in ("-p", "--profile") if scan_profile_flag(["dashboard", flag, "work"])[2] == 1}
    assert takes_value | profile == set(gw._OPTIONS_WITH_VALUE) and profile == {"-p", "--profile"}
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


# ---- Windows headless `hermes serve` parity --------------------------------------------------------------

_SERVE_ARGS = "serve --no-open --host 0.0.0.0 --port 9119"
_SERVE_ARGV = [_PY_NEW, "-I", _EXE, *_SERVE_ARGS.split()]
_SERVE_INLINE = _inline(*_SERVE_ARGS.split())


class _WindowsServeHost(WindowsHost):
    def __init__(self, home, *, argv: list[str], supervisor_name: str = "scheduled-task", task_writable: bool = True):
        super().__init__(home)
        self._serve_argv = list(argv)
        self.supervisor_name = supervisor_name
        self.task_writable = task_writable
        self.build_calls = 0
        self.page_problem_calls = 0

    def backends(self):
        items = super().backends()
        for item in items:
            item.argv = list(self._serve_argv)
        return items

    def bundle_missing(self):
        return "The Webapp is not built (dist-webapp/index.html is missing)."

    def build_bundle(self):
        self.build_calls += 1
        raise AssertionError("build_bundle must not be called for headless Windows serve")

    def webapp_page_problem(self, host: str, port: int):
        self.page_problem_calls += 1
        return "the Webapp bundle cannot be served: index.html is missing"


@pytest.mark.parametrize(("supervisor_name", "argv"), [
    ("scheduled-task", _SERVE_ARGV),
    ("startup-folder", _SERVE_ARGV),
    ("manual", _SERVE_ARGV),
    ("scheduled-task", _SERVE_INLINE),
], ids=["task", "startup-folder", "manual", "inline-relaunch"])
def test_windows_headless_serve_skips_bundle_build_and_html_verification(home, supervisor_name, argv):
    from hermes_cli import gateway_migrate_backends_plan as plan_mod

    host = _WindowsServeHost(home, argv=argv, supervisor_name=supervisor_name, task_writable=True)
    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert plan.rec["mode"] == "serve"
    assert plan.is_serve is True
    assert plan.bundle_missing is None

    assert engine.apply(host, plan) == engine.EXIT_OK
    assert host.build_calls == 0
    assert host.page_problem_calls == 0


def test_windows_relaunched_serve_matches_its_scheduled_task(system):
    system["tasks"] = [_task(r"\Hermes Serve", _EXE, _SERVE_ARGS)]
    assert gw.supervisor(6248, list(_SERVE_INLINE)) == ("scheduled-task", "Hermes Serve", None)
    assert gw.supervisor(6248, [_PY_NEW, "-I", _EXE, "serve", "--port", "9119", "--host", "0.0.0.0", "--no-open"]) == (
        "scheduled-task", "Hermes Serve", None,
    )


@pytest.mark.parametrize(("argv", "expect_build"), [
    (_SERVE_ARGV, False),
    (_SERVE_INLINE, False),
    ([_PY_NEW, "-I", _EXE, *_TASK_ARGS.split()], True),
], ids=["serve", "serve-inline", "dashboard-control"])
def test_windows_manual_steps_omit_webapp_build_only_for_headless_serve(home, argv, expect_build):
    from hermes_cli import gateway_migrate_backends_plan as plan_mod

    host = _WindowsServeHost(home, argv=argv, supervisor_name="scheduled-task", task_writable=False)
    plan = plan_mod.build_plan(host)
    assert plan.blockers == []
    assert len(plan.unsupported) == 1
    _item, _why, steps = plan.unsupported[0]
    assert any("--build-only" in step for step in steps) is expect_build, steps


# ---- Startup-folder scripts in UTF-16, and starters that cannot be read ----------------------------------

_VBS = f'CreateObject("WScript.Shell").Run "{_EXE} {_TASK_ARGS}", 0\r\n'
_ENCODINGS = {
    "utf-8": lambda text: text.encode("utf-8"),
    "utf-16-le-bom": lambda text: b"\xff\xfe" + text.encode("utf-16-le"),  # Notepad "Unicode", Out-File (5.1)
    "utf-16-be-bom": lambda text: b"\xfe\xff" + text.encode("utf-16-be"),
}


def _starter_drive(argv, *, supervisor="manual", unit=None, unit_path=None, home=r"C:\Users\u\.hermes"):
    item = BackendItem(supervisor=supervisor, running=True, pid=6248, unit=unit, unit_path=unit_path)
    item.argv = list(argv)
    host = SimpleNamespace(home=home, windows_store_autostart=lambda: None,
                           windows_caller=lambda: {"elevated": False, "session": 1},
                           windows_process=lambda pid: {"elevated": False, "session": 1},
                           windows_task_writable=lambda name: True)
    return gw.drive_kind(item, host)


@pytest.mark.parametrize("encoding", sorted(_ENCODINGS))
@pytest.mark.parametrize("name", ["dash.vbs", "dash.ps1"])
def test_a_startup_script_in_any_launcher_encoding_is_the_backends_starter(system, encoding, name):
    entry = system["startup"] / name
    entry.write_bytes(_ENCODINGS[encoding](_VBS if name.endswith(".vbs") else f"{_EXE} {_TASK_ARGS}\r\n"))
    assert gw.startup_entries_running(_RELAUNCHED) == [entry]
    assert gw.supervisor(6248, list(_RELAUNCHED)) == ("startup-folder", name, str(entry))


@pytest.mark.parametrize("encoding", ["utf-16-le-bom", "utf-16-be-bom"])
def test_a_utf16_startup_script_beside_the_task_keeps_the_printed_steps(system, encoding):
    system["tasks"] = [_task(r"\Hermes Dashboard", _EXE, _TASK_ARGS)]
    entry = system["startup"] / "dash.vbs"
    entry.write_bytes(_ENCODINGS[encoding](_VBS))
    sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
    assert (sup, unit, path) == ("scheduled-task", "Hermes Dashboard", str(entry))
    assert _starter_drive(_RELAUNCHED, supervisor=sup, unit=unit, unit_path=path)[0] == "windows"


def test_a_utf16_startup_script_for_this_home_is_left_for_the_operator(system):
    """A bare ``hermes`` whose install is not provable, setting HERMES_HOME to this home: never parked, listed."""
    home = r"C:\Users\u\.hermes"
    text = (f'Set sh = CreateObject("WScript.Shell")\r\nsh.Environment("Process")("HERMES_HOME") = "{home}"\r\n'
            f'sh.Run "hermes {_TASK_ARGS}", 0\r\n')
    entry = system["startup"] / "dash.vbs"
    entry.write_bytes(_ENCODINGS["utf-16-le-bom"](text))
    assert gw.startup_entries_left(_RELAUNCHED, home) == [entry]


def _unreadable(path):
    path.write_bytes(_VBS.encode())
    path.chmod(0)


@pytest.mark.parametrize("make", [
    lambda p: p.write_bytes(_VBS.encode("utf-16-le")),  # UTF-16LE with no BOM (wscript reads it as ANSI)
    lambda p: p.write_bytes(b"\xff\xfe" + _VBS.encode("utf-16-le") + b"\x00"),  # a BOM, then no valid UTF-16
    lambda p: p.write_bytes(_VBS.encode() + b"\xff\xfe\x80"),  # mentions hermes, neither UTF-16 nor UTF-8
    lambda p: p.write_bytes(b"L\x00\x00\x00" + b"\x00" * 0x48 + "hermes".encode("utf-16-le")),  # a broken .lnk
    _unreadable,  # cannot be opened
], ids=["utf16-no-bom", "bad-utf16", "bad-utf8", "bad-lnk", "no-access"])
@pytest.mark.parametrize("supervisor", ["manual", "task"])
def test_a_startup_starter_that_cannot_be_read_refuses_the_automatic_move(system, make, supervisor, request):
    if request.node.callspec.id.startswith("bad-lnk"):
        entry = system["startup"] / "dash.lnk"
    else:
        entry = system["startup"] / "dash.vbs"
    make(entry)
    if supervisor == "task":
        system["tasks"] = [_task(r"\Hermes Dashboard", _EXE, _TASK_ARGS)]
    try:
        sup, unit, path = gw.supervisor(6248, list(_RELAUNCHED))
        assert sup == ("scheduled-task" if supervisor == "task" else "manual") and path is None
        kind, why = _starter_drive(_RELAUNCHED, supervisor=sup, unit=unit, unit_path=path)
    finally:
        entry.chmod(0o600)
    assert kind == "windows" and str(entry) in why


def test_files_that_cannot_start_the_backend_do_not_refuse_the_move(system):
    startup = system["startup"]
    (startup / "desktop.ini").write_bytes(b"\xff\xfe" + "[.ShellClassInfo]\r\n".encode("utf-16-le"))
    (startup / "notes.txt").write_bytes(_VBS.encode("utf-16-le"))  # not a starter suffix
    (startup / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00")
    _unreadable(startup / "locked.txt")
    (startup / "Jos\xe9.bat").write_bytes('@start "" "C:\\Users\\Jos\xe9\\tool.exe"\r\n'.encode("cp1252"))  # ANSI
    (startup / "app.lnk").write_bytes(b"L\x00\x00\x00" + b"\x00" * 0x48)  # a shell-namespace link: no path
    try:
        assert gw.supervisor(6248, list(_RELAUNCHED)) == ("manual", None, None)
        assert _starter_drive(_RELAUNCHED) == ("manual", None)
    finally:
        (startup / "locked.txt").chmod(0o600)


def test_a_startup_folder_that_cannot_be_listed_refuses_the_automatic_move(system):
    system["startup"].chmod(0)
    try:
        kind, why = _starter_drive(_RELAUNCHED)
    finally:
        system["startup"].chmod(0o700)
    assert kind == "windows" and str(system["startup"]) in why
