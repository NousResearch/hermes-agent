"""Windows facts for ``hermes gateway migrate --backends``: which Task Scheduler task or Startup-folder
entry starts an old backend, the ``hermes.exe`` launcher collapsed into its backend child, and printed
steps that run as typed in PowerShell and Command Prompt. Pure inputs only (a ``schtasks /Query /XML``
dump, a process table, files in a temporary Startup folder); nothing here needs Windows."""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import gateway_migrate_backends_windows as gw
from hermes_cli import gateway_migrate_backends_plan as plan_mod
from hermes_cli.gateway_migrate_backends import BackendItem
from tests.hermes_cli.test_gateway_migrate_backends_apply import (
    _PASSWORD, FakeHost, _args, _files, no_health_host, no_health_server,
)


@pytest.fixture(autouse=True)
def _standard_root(monkeypatch):
    """The homes here stand for the user's standard Hermes root, so steps say `hermes -p NAME`; the root
    pin for any other root is tested in test_gateway_migrate_backends_root_pin.py."""
    monkeypatch.setattr("hermes_cli.gateway_migrate_backends_plan._is_standard_root", lambda root: True)

_PY = r"C:\Users\u\AppData\Local\hermes\tools\python-3.14.9-win32-x64\python.exe"
_EXE = r"C:\Users\u\AppData\Local\hermes\bin\hermes.exe"
_BACKEND = [_PY, "-I", _EXE, "dashboard", "--no-open", "--host", "0.0.0.0", "--port", "9119"]


def _task(path: str, command: str, arguments: str, *, enabled: bool = True) -> str:
    settings = "" if enabled else "<Enabled>false</Enabled>"
    return (f"\r\n<!-- {path} -->\r\n<?xml version=\"1.0\" encoding=\"UTF-16\"?>\r\n"
            "<Task version=\"1.3\" xmlns=\"http://schemas.microsoft.com/windows/2004/02/mit/task\">\r\n"
            f"  <Settings>{settings}<ExecutionTimeLimit>PT0S</ExecutionTimeLimit></Settings>\r\n"
            "  <Actions Context=\"Author\"><Exec>\r\n"
            f"    <Command>{command}</Command>\r\n    <Arguments>{arguments}</Arguments>\r\n"
            "  </Exec></Actions>\r\n</Task>\r\n")


def _dump(*tasks: str) -> str:
    return "\r\n<Tasks>\r\n" + "".join(tasks) + "</Tasks>\r\n"


def test_the_task_that_runs_the_backends_arguments_is_named_with_its_folder():
    xml = _dump(_task(r"\Hermes_Gateway", "wscript.exe", r'"C:\x\gateway.vbs"'),
                _task(r"\Hermes Dashboard", _EXE, "dashboard --no-open --host 0.0.0.0 --port 9119"),
                _task(r"\Me\Other", _EXE, "dashboard --port 9200"),
                _task(r"\Microsoft\Windows\Defrag", "defrag.exe", "-c"))
    assert gw.tasks_running(xml, _BACKEND) == [("Hermes Dashboard", True)]
    assert gw.tasks_running(xml, [_PY, "-I", _EXE, "dashboard", "--port", "9200"]) == [(r"Me\Other", True)]


def test_a_task_whose_action_quotes_the_command_and_is_disabled_still_matches():
    xml = _dump(_task(r"\Dash", f'"{_EXE}"', '"dashboard" --no-open --host 0.0.0.0 --port 9119', enabled=False))
    assert gw.tasks_running(xml, _BACKEND) == [("Dash", False)]


def test_no_task_matches_a_wrapper_script_or_an_unreadable_dump():
    xml = _dump(_task(r"\Dash", "powershell.exe", "-File C:\\x\\start-dashboard.ps1"))
    assert gw.tasks_running(xml, _BACKEND) == []
    assert gw.tasks_running("<!-- \\Broken -->\r\n<Task><Actions>", _BACKEND) == []
    assert gw.tasks_running(xml, ["python.exe", "server.py"]) == []


def test_the_hermes_exe_launcher_is_dropped_for_the_backend_child_it_runs():
    rows = [(10, f'"{_EXE}" dashboard --port 9119'), (11, " ".join(_BACKEND)), (30, f'"{_EXE}" serve')]
    parents = {10: 4, 11: 10, 30: 2}
    assert gw.drop_launchers(rows, ppid_of=parents.get) == [(11, " ".join(_BACKEND)), (30, f'"{_EXE}" serve')]


def _lnk(target: str, arguments: str) -> bytes:
    """A minimal Shell Link: header + RELATIVE_PATH and COMMAND_LINE_ARGUMENTS string data (Unicode)."""
    import struct
    clsid = bytes.fromhex("0114020000000000c000000000000046")
    header = struct.pack("<I16sIIQQQIIIHHII", 0x4C, clsid, 0x08 | 0x20 | 0x80, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0)
    strings = b"".join(struct.pack("<H", len(s)) + s.encode("utf-16-le") for s in (target, arguments))
    return header + strings + b"\x00\x00\x00\x00"


_ARGS = "dashboard --no-open --host 0.0.0.0 --port 9119"


def test_startup_folder_entries_are_found_by_the_exact_command_they_start(tmp_path):
    lnk = tmp_path / "Hermes dashboard.lnk"
    lnk.write_bytes(_lnk(_EXE, _ARGS))
    (tmp_path / "other port.lnk").write_bytes(_lnk(_EXE, "dashboard --no-open --host 0.0.0.0 --port 9200"))
    (tmp_path / "fewer args.lnk").write_bytes(_lnk(_EXE, "dashboard"))
    (tmp_path / "gateway.vbs").write_text('CreateObject("WScript.Shell").Run "hermes gateway run", 0')
    (tmp_path / "notes.txt").write_text(f"hermes {_ARGS}")
    assert gw.lnk_command(lnk.read_bytes()) == [_EXE, *_ARGS.split()]
    assert gw.startup_entries_running(_BACKEND, dirs=[tmp_path, tmp_path / "missing"]) == [lnk]


def test_a_script_in_the_startup_folder_is_matched_by_its_whole_command(tmp_path, monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "which", lambda name: _EXE if name == "hermes" else None)  # PATH: this install
    vbs = tmp_path / "dash.vbs"
    vbs.write_text(f'CreateObject("WScript.Shell").Run "hermes {_ARGS}", 0')
    (tmp_path / "dash9200.cmd").write_text(f'@"{_EXE}" dashboard --no-open --host 0.0.0.0 --port 9200\r\n')
    assert gw.startup_entries_running(_BACKEND, dirs=[tmp_path]) == [vbs]


def test_two_matching_startup_entries_name_none_and_the_steps_ask_the_operator(tmp_path, monkeypatch):
    for name in ("a.lnk", "b.lnk"):
        (tmp_path / name).write_bytes(_lnk(_EXE, _ARGS))
    monkeypatch.setattr(gw, "startup_dirs", lambda: [tmp_path])
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: None)
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: "")

    sup, unit, path = gw.supervisor(42, list(_BACKEND))
    steps = gw.manual_steps("0.0.0.0", 9119, _item(supervisor=sup, unit=unit, unit_path=path, pid=42))

    assert (sup, unit, path) == ("startup-folder", None, None)
    assert any("more than one Startup-folder entry starts this exact command" in s for s in steps)
    assert not any(s.startswith("move ") for s in steps)


_H = "hermes -p default"  # a bare `hermes` would follow a sticky `hermes profile use` choice
_TAIL = [f"{_H} gateway status", f"# then by what it prints: 'Gateway is not running' (no service installed) -> "
         f"{_H} gateway install; 'No gateway process detected' -> {_H} gateway start; 'Gateway process running' or "
         f"'Running manually' -> {_H} gateway restart", "# the gateway takes a few seconds to serve the address: if the next line prints 'The gateway is "
         "not running', wait 5 seconds and run it again", f"{_H} webapp --status"]


def test_windows_steps_name_the_profile_and_copy_an_accepted_public_url(tmp_path):
    profile = tmp_path / "hermes" / "profiles" / "work"
    steps = gw.manual_steps("127.0.0.1", 9120, _item(pid=42), home=str(profile),
                            public_url=("https://dash.example", None))
    assert not any("dash.example" in s for s in steps)
    assert any("into webapp.public_url: open config.yaml with hermes -p work config edit" in s for s in steps)
    assert all(s.startswith(("hermes -p work ", "taskkill", "#")) for s in steps)
    refused = gw.manual_steps("127.0.0.1", 9120, _item(pid=42), public_url=(None, "The old backend's public URL"))
    assert any("not a URL the gateway accepts" in s for s in refused)


@pytest.mark.parametrize("url", ["https://dash.example/$tenant", "https://dash.example/$(Get-Date)",
                                 "https://dash.example/o'brien"])
def test_windows_steps_never_put_a_public_url_on_a_command_line(url):
    """PowerShell expands $name and $(...) inside double quotes, and a ' ends a single-quoted literal."""
    steps = gw.manual_steps("127.0.0.1", 9120, _item(pid=42), public_url=(url, None))

    assert not any("dash.example" in s for s in steps)
    assert any(s.startswith("# copy the old backend's public URL") for s in steps)


def _item(**kw):
    return SimpleNamespace(**{"supervisor": "manual", "unit": None, "unit_path": None, "pid": None, **kw})


def test_steps_for_a_scheduled_task_end_and_disable_it_before_the_gateway_is_installed():
    steps = gw.manual_steps("0.0.0.0", 9119, _item(supervisor="scheduled-task", unit="Hermes Dashboard", pid=11))
    assert steps == [f"{_H} webapp --build-only", f"{_H} config set webapp.enabled true",
                     f"{_H} config set webapp.host 0.0.0.0", f"{_H} config set webapp.port 9119",
                     'schtasks /End /TN "Hermes Dashboard"', 'schtasks /Change /TN "Hermes Dashboard" /DISABLE',
                     *_TAIL]


def test_steps_never_use_posix_only_syntax_and_name_env_keys_without_values(tmp_path):
    entry = tmp_path / "Hermes dashboard.lnk"
    for item in (_item(supervisor="startup-folder", unit=entry.name, unit_path=str(entry), pid=42),
                 _item(supervisor="scheduled-task"), _item(pid=42), _item()):
        steps = gw.manual_steps("127.0.0.1", 9120, item, env_keys=["HERMES_DASHBOARD_BASIC_AUTH_PASSWORD"],
                                home=str(tmp_path))
        joined = "\n".join(steps)
        assert "&&" not in joined and "chmod" not in joined and "sudo" not in joined
        assert steps[0].startswith("# these lines set HERMES_HOME")  # a home that is no profile: pinned per line
        pinned = plan_mod.pin_hermes_home(str(tmp_path), "hermes", powershell=True)
        assert steps[-len(_TAIL):] == [s.replace(_H, pinned) for s in _TAIL]
        assert f"HERMES_DASHBOARD_BASIC_AUTH_PASSWORD from the old backend's environment into {tmp_path / '.env'}" \
            in joined
    steps = gw.manual_steps("127.0.0.1", 9120, _item(supervisor="startup-folder", unit_path=str(entry), pid=42))
    assert steps[4] == "taskkill /PID 42 /T /F"
    assert steps[6] == "# move it to a folder outside shell:startup, and move it back to undo"  # home unknown
    assert steps[5].startswith("# this Startup-folder entry starts the same command; if it is what starts")
    steps = gw.manual_steps("127.0.0.1", 9120, _item(supervisor="scheduled-task", pid=42))  # task not named
    assert steps[4:6] == ["taskkill /PID 42 /T /F", "# and Disable that task in Task Scheduler"]


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "hermes-home"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    for name in ("VERIFY_SECONDS", "ROLLBACK_VERIFY_SECONDS", "RESTART_HANDOFF_SECONDS"):
        monkeypatch.setattr(engine, name, 0.0)
    (h / "config.yaml").write_text("model:\n  default: fake-model\n", encoding="utf-8")
    (h / ".env").write_text("OPENAI_API_KEY=t2-fake\n", encoding="utf-8")
    os.chmod(h / ".env", 0o600)
    return h


class WindowsHost(FakeHost):
    """The fake host on Windows: a Task Scheduler backend (credentials in its process env) in the signed-in
    session, unelevated, as is this run. ``task_writable`` False is a task an administrator registered for
    this user (it may end it, not disable it): those keep the printed steps (exit 6)."""

    task_writable = False
    caller = {"elevated": False, "session": 1}
    backend = {"elevated": False, "session": 1}
    supervisor_name = "scheduled-task"

    def os_family(self):
        return "win32"

    def backends(self):
        if not self.old["active"]:
            return []  # the no-wmic scan lists running processes only
        path = r"C:\Users\u\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup\Hermes Dashboard.lnk"
        unit = {"scheduled-task": "Hermes Dashboard", "startup-folder": "Hermes Dashboard.lnk"}.get(self.supervisor_name)
        return [BackendItem(supervisor=self.supervisor_name, running=True, pid=4242, argv=list(_BACKEND), unit=unit,
                            unit_path=path if self.supervisor_name == "startup-folder" else None,
                            hermes_home=str(self.home), this_home=True)]

    def same_process(self, pid, start_time):
        return pid == 4242 and self.old["active"]

    def windows_caller(self):
        return dict(self.caller)

    def windows_process(self, pid):
        return dict(self.backend)

    def windows_task_writable(self, name):
        return self.task_writable

    store_blocker = None
    hidden_blocker = None

    def windows_hidden_backend(self):
        return self.hidden_blocker

    def windows_store_autostart(self):
        return self.store_blocker

    def windows_task_state(self, name):
        return "enabled" if self.old["enabled"] else "disabled"

    def gateway_kind(self):
        return "windows"

    def linger(self):
        return None  # no lingering on Windows: get_systemd_linger_status says "not supported"

    def gateway_state(self):
        return {**super().gateway_state(), "kind": "windows", "unit": "Hermes_Gateway",
                "task": self.gw.get("task", False), "launcher_files": []}


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_task_this_user_cannot_change_exits_6_changes_nothing_and_prints_the_task_steps(home, capsys, dry_run):
    """An administrator registered the task: this user may end it but never disable it, so the move stays the
    printed steps, with the reason first."""
    host = WindowsHost(home)
    before = _files(home)

    code = engine.cmd_apply(host, _args(dry_run=dry_run))

    assert code == engine.EXIT_UNSUPPORTED and host.calls == [] and _files(home) == before
    assert not (home / "backend_migration.json").exists()
    out = capsys.readouterr().out
    lines = [line.strip() for line in out.splitlines()]
    steps = lines[lines.index("Steps, in this order (one command per line):") + 1:]
    assert steps[4].startswith("# copy HERMES_DASHBOARD_BASIC_AUTH_PASSWORD, HERMES_DASHBOARD_BASIC_AUTH_SECRET")
    assert steps[5:] == ['schtasks /End /TN "Hermes Dashboard"', 'schtasks /Change /TN "Hermes Dashboard" /DISABLE',
                         *_TAIL]
    assert _PASSWORD not in out and "chmod" not in out and "&&" not in out


def test_windows_steps_block_when_a_turn_is_running_unless_force_interrupt(home, capsys):
    host = WindowsHost(home)
    host.turns = 1

    assert engine.cmd_apply(host, _args(dry_run=True, json=True)) == engine.EXIT_BLOCKED
    blocked = json.loads(capsys.readouterr().out)
    assert blocked["plan"]["running_turns"] == 1
    assert blocked["plan"]["unsupported"][0]["steps"] == []
    assert any("--force-interrupt" in b for b in blocked["plan"]["blockers"])

    assert engine.cmd_apply(host, _args(dry_run=True, force_interrupt=True)) == engine.EXIT_UNSUPPORTED
    out = capsys.readouterr().out
    assert "1 turn(s) are running on it now: stopping it interrupts them" in out
    assert 'schtasks /End /TN "Hermes Dashboard"' in out


def test_forced_windows_steps_with_unreadable_turns_carry_a_warning(home, capsys):
    host = WindowsHost(home)
    host.turns = None

    assert engine.cmd_apply(host, _args(dry_run=True, force_interrupt=True)) == engine.EXIT_UNSUPPORTED
    out = capsys.readouterr().out
    assert "Its turn activity could not be read, so turns may be running on it now: stopping it interrupts them." \
        in out
    assert 'schtasks /End /TN "Hermes Dashboard"' in out


def test_an_already_blocked_windows_plan_reads_no_turns_and_adds_no_turn_blocker(home, capsys):
    (home / "config.yaml").write_text("model:\n  default: fake-model\nsecrets:\n  vault:\n    enabled: true\n",
                                      encoding="utf-8")
    host = WindowsHost(home)
    host.running_turns = lambda pid, start_time: pytest.fail("turn markers read for an already blocked plan")

    assert engine.cmd_apply(host, _args(dry_run=True, json=True)) == engine.EXIT_BLOCKED
    blocked = json.loads(capsys.readouterr().out)["plan"]
    assert len(blocked["blockers"]) == 1 and "external secret source is enabled" in blocked["blockers"][0]
    assert blocked["unsupported"][0]["steps"] == []


@pytest.mark.parametrize("dry_run", [True, False])
def test_forced_windows_steps_warn_when_a_turn_is_running_on_the_old_backend(home, capsys, dry_run):
    host = WindowsHost(home)
    host.turns = 1

    assert engine.cmd_apply(host, _args(dry_run=dry_run, force_interrupt=True)) == engine.EXIT_UNSUPPORTED
    assert host.calls == []
    assert "1 turn(s) are running on it now: stopping it interrupts them" in capsys.readouterr().out


def test_where_wmic_works_the_windows_report_reads_and_prints_what_main_does(monkeypatch):
    from hermes_cli import gateway_migrate_backends as gmb
    monkeypatch.setattr(gmb, "os_family", lambda: "win32")
    monkeypatch.setattr(gw, "wmic_missing", lambda: False)
    monkeypatch.setattr("hermes_cli.dashboard_procs._iter_process_table",
                        lambda: [(10, f'"{_EXE}" dashboard --port 9119'), (11, " ".join(_BACKEND))])
    for name in ("process_rows", "drop_launchers", "argv_of", "supervisor"):
        monkeypatch.setattr(gw, name, lambda *a, _n=name, **k: pytest.fail(f"{_n} used where wmic works"))

    rows = gmb._running_backends()
    item = gmb.BackendItem(supervisor="unknown", running=True, pid=11, argv=list(_BACKEND))

    assert [pid for pid, _ in rows] == [10, 11]  # main lists the hermes.exe launcher too
    assert gmb.format_report([item])[3] == f"    runs:    {shlex.join(_BACKEND)}"


def test_wmic_missing_follows_the_path_through_the_shared_resolver(tmp_path, monkeypatch):
    """The lookup goes through hermes_platform's resolver (no bare shutil.which): an empty PATH has no
    wmic, a PATH holding one does."""
    tool = tmp_path / ("wmic.exe" if os.name == "nt" else "wmic")
    tool.write_text("@echo off\n" if os.name == "nt" else "#!/bin/sh\n", encoding="utf-8")
    tool.chmod(0o755)
    for path, missing in (("", True), (str(tmp_path), False)):
        monkeypatch.setenv("PATH", path)
        gw.wmic_missing.cache_clear()
        assert gw.wmic_missing() is missing
    gw.wmic_missing.cache_clear()


def test_a_task_of_another_install_with_the_same_arguments_is_not_named():
    """InstallB's task runs the same arguments, but stopping it leaves InstallA's backend starting at sign-in."""
    other = r"C:\InstallB\hermes\bin\hermes.exe"
    xml = _dump(_task(r"\Hermes Dashboard", other, "dashboard --no-open --host 0.0.0.0 --port 9119"))
    assert gw.tasks_running(xml, _BACKEND) == []
    # A task that names a bare `hermes` cannot be tied to an install: it is not named either.
    assert gw.tasks_running(_dump(_task(r"\Bare", "hermes", "dashboard --no-open --host 0.0.0.0 --port 9119")),
                            _BACKEND) == []


def test_a_backend_found_without_wmic_gets_its_profile_home_from_its_exact_argv(tmp_path, monkeypatch):
    """The no-wmic scan reads exact args with psutil, but the shared home resolver re-read argv with the
    dashboard reader, which has no Windows implementation: `hermes -p work serve` under a root-pinned
    environment resolved to the root, not profiles/work."""
    from hermes_cli import dashboard_procs, main_dashboard
    from hermes_cli import gateway_migrate_backends as gmb
    root = tmp_path / "hermes"
    (root / "profiles" / "work").mkdir(parents=True)
    exact = [_EXE, "-p", "work", "serve", "--port", "9119"]
    monkeypatch.setattr(gmb, "os_family", lambda: "win32")
    monkeypatch.setattr(gw, "wmic_missing", lambda: True)
    monkeypatch.setattr(gw, "argv_of", lambda pid: list(exact))
    monkeypatch.setattr(gw, "supervisor", lambda pid, argv: ("manual", None, None))
    monkeypatch.setattr(main_dashboard, "_dashboard_cmdline_for_pid", lambda pid: None)
    monkeypatch.setattr(main_dashboard, "_systemd_owner_for_pid", lambda pid: None)
    monkeypatch.setattr(gmb, "_s6_slot", lambda pid: None)
    monkeypatch.setattr(gmb, "_container_cgroup", lambda pid: False)
    monkeypatch.setattr(gmb, "_in_container", lambda: False)
    monkeypatch.setattr(dashboard_procs, "_pid_environ", lambda pid: {"HERMES_HOME": str(root)})

    item = gmb._classify_running(4242, " ".join(exact), launchd_jobs=None, plists={}, ssh_pids=set(),
                                 desktop_pids=set(), seen_units=set())

    assert Path(item.hermes_home) == root / "profiles" / "work"


def test_a_startup_shortcut_is_moved_out_of_the_startup_folder_with_its_undo():
    """A renamed `.lnk.disabled` left in Startup makes Windows ask which app opens it at every sign-in."""
    startup = r"C:\Users\u\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup"
    entry, home = startup + r"\Hermes dashboard.lnk", r"C:\Users\u\.hermes"
    item = _item(supervisor="startup-folder", unit="Hermes dashboard.lnk", unit_path=entry, pid=42)

    steps = gw.manual_steps("127.0.0.1", 9120, item, home=home)

    backup = home + r"\backend_migration\Hermes dashboard.lnk"
    i = steps.index(f'move "{entry}" "{backup}"')
    assert steps[i - 2] == f'mkdir "{home}\\backend_migration"'
    assert steps[i + 1] == f'# to undo later: move "{backup}" "{entry}"'
    assert not any(".disabled" in s for s in steps)
    assert not any(s.startswith("move ") and startup in s.split('" "')[-1] for s in steps), steps


@pytest.fixture
def no_health_backend():
    with no_health_server() as stub:
        yield stub


def test_a_windows_backend_without_api_health_is_unknown_activity(home, capsys, no_health_backend):
    """A Scheduled Task backend older than v2026.7.30: no GET /api/health, no turn markers."""
    host = no_health_host(WindowsHost, home, no_health_backend)
    argv = [a if a != "9119" else str(no_health_backend.port) for a in _BACKEND]
    host.backends = lambda: [BackendItem(supervisor="scheduled-task", running=True, pid=4242, argv=argv,
                                         unit="Hermes Dashboard", hermes_home=str(home), this_home=True)]

    assert engine.cmd_apply(host, _args(dry_run=True, json=True)) == engine.EXIT_BLOCKED
    blocked = json.loads(capsys.readouterr().out)["plan"]
    assert "/api/health" in no_health_backend.seen
    assert blocked["running_turns"] is None and blocked["unsupported"][0]["steps"] == []

    assert engine.cmd_apply(host, _args(dry_run=True, force_interrupt=True)) == engine.EXIT_UNSUPPORTED
    assert 'schtasks /End /TN "Hermes Dashboard"' in capsys.readouterr().out


def test_a_forced_windows_plan_with_running_turns_keeps_the_count_in_its_instructions(home, capsys):
    host = WindowsHost(home)
    host.turns = 2

    assert engine.cmd_apply(host, _args(dry_run=True, json=True, force_interrupt=True)) == engine.EXIT_UNSUPPORTED
    (entry,) = json.loads(capsys.readouterr().out)["plan"]["unsupported"]
    assert entry["steps"] and "2 turn(s) are running on it now: stopping it interrupts them" in entry["instructions"]


def test_a_refused_old_public_url_withholds_the_windows_steps(home, capsys):
    (home / "config.yaml").write_text("dashboard:\n  public_url: https://admin:url-pw-62@dash.example/\n",
                                      encoding="utf-8")

    assert engine.cmd_apply(WindowsHost(home), _args(dry_run=True, json=True)) == engine.EXIT_BLOCKED
    out = capsys.readouterr().out
    plan = json.loads(out)["plan"]
    assert plan["unsupported"][0]["steps"] == [] and "url-pw-62" not in out
    assert any("is not one the gateway accepts as webapp.public_url" in b for b in plan["blockers"])


def test_a_forced_windows_plan_names_the_running_turns_exactly_once(home, capsys):
    host = WindowsHost(home)
    host.turns = 2

    assert engine.cmd_apply(host, _args(dry_run=True, json=True, force_interrupt=True)) == engine.EXIT_UNSUPPORTED
    (entry,) = json.loads(capsys.readouterr().out)["plan"]["unsupported"]
    assert entry["instructions"].count("2 turn(s) are running on it now: stopping it interrupts them") == 1


def test_the_windows_recipe_copies_only_what_the_env_file_lacks(home, capsys):
    """The old backend loads the home's .env over its launch environment: a password the .env sets is the
    one it uses, and the recipe must not tell the user to copy the launcher's older one over it."""
    with (home / ".env").open("a", encoding="utf-8") as f:
        f.write("HERMES_DASHBOARD_BASIC_AUTH_PASSWORD=pw-current-in-env-file\n")

    code = engine.cmd_apply(WindowsHost(home), _args(dry_run=True))

    out = capsys.readouterr().out
    (copy,) = [line.strip() for line in out.splitlines() if line.strip().startswith("# copy")]
    assert code == engine.EXIT_UNSUPPORTED
    assert copy.startswith("# copy HERMES_DASHBOARD_BASIC_AUTH_SECRET, HERMES_DASHBOARD_BASIC_AUTH_USERNAME from")


@pytest.mark.parametrize("as_json", [False, True])
def test_detach_on_windows_refuses_up_front_with_the_steps_and_leaves_no_record(home, capsys, as_json):
    host = WindowsHost(home)
    before = _files(home)

    code = engine.cmd_apply(host, _args(detach=True, json=as_json))

    assert code == engine.EXIT_UNSUPPORTED and host.spawned == [] and host.calls == []
    assert _files(home) == before  # no detached-refused.json, no manifest: --status stays "none"
    out = capsys.readouterr().out
    assert "schtasks /End" in out
    assert engine.status_payload(host)["state"] == "none"


# --------------------------------------------------------------------------- the automatic move


_USER_SID = "S-1-5-21-3192417069-1340710053-2985924268-1001"
# Read on Windows 11 26100 with Schedule.Service GetSecurityDescriptor(4): a task the user registered
# itself, and one an administrator registered for that user (schtasks /Create /RU user from an elevated shell).
_SD_OWN = f"D:(A;ID;0x1f019f;;;BA)(A;ID;0x1f019f;;;SY)(A;ID;FA;;;{_USER_SID})(A;;FR;;;{_USER_SID})"
_SD_ADMIN = f"D:(A;ID;0x1f019f;;;BA)(A;ID;0x1f019f;;;SY)(A;ID;FA;;;BA)(A;;FR;;;{_USER_SID})"


@pytest.mark.parametrize(("sddl", "writable"), [
    (_SD_OWN, True), (_SD_ADMIN, False), (f"O:BAD:(A;;0x1f019f;;;{_USER_SID})", True),
    (f"D:(A;;FA;;;AU)(D;;FW;;;{_USER_SID})", False), ("D:(A;;GA;;;BU)", True), ("D:(A;;FRFX;;;WD)", False),
    ("", False)])
def test_who_may_change_a_task_is_read_from_its_security_descriptor(sddl, writable):
    """Administrators does not count: an unelevated token carries it deny-only."""
    assert gw.sddl_grants_write(sddl, _USER_SID) is writable


def _drive(**kw):
    item = BackendItem(supervisor=kw.pop("supervisor", "scheduled-task"), running=True, pid=4242,
                       unit=kw.pop("unit", "Hermes Dashboard"), unit_path=kw.pop("unit_path", None))
    host = SimpleNamespace(windows_store_autostart=lambda: kw.get("store"),
                           windows_caller=lambda: kw.get("caller", {"elevated": False, "session": 1}),
                           windows_process=lambda pid: kw.get("backend", {"elevated": False, "session": 1}),
                           windows_task_writable=lambda name: kw.get("writable", True))
    return gw.drive_kind(item, host)


@pytest.mark.parametrize(("kw", "kind", "why"), [
    ({}, "scheduled-task", None),
    ({"supervisor": "manual", "unit": None}, "manual", None),
    ({"supervisor": "startup-folder", "unit": "d.lnk", "unit_path": r"C:\S\d.lnk"}, "startup-folder", None),
    ({"supervisor": "unknown", "unit": None}, "windows", None),  # where wmic did the scan: as before
    ({"unit": None}, "windows", "No single Task Scheduler task"),
    ({"supervisor": "startup-folder", "unit": None}, "windows", "More than one Startup-folder entry"),
    ({"caller": {"elevated": True, "session": 1}}, "windows", "runs as administrator"),
    ({"caller": {"elevated": False, "session": 0}}, "windows", "session 0"),
    ({"backend": {"elevated": False, "session": 0}}, "windows", "another Windows session (0)"),
    ({"backend": {"elevated": True, "session": 1}}, "windows", "(pid 4242) runs as administrator"),
    ({"backend": {"elevated": None, "session": 1}}, "windows", "(pid 4242) runs as administrator"),
    ({"writable": False}, "windows", "an administrator registered it"),
    ({"writable": None}, "windows", "security descriptor cannot be read"),
    ({"store": "a Store install"}, "windows", "a Store install"),
    ({"supervisor": "manual", "unit": None, "store": "a Store install"}, "windows", "a Store install"),
])
def test_only_what_the_signed_in_unelevated_user_can_undo_is_moved_automatically(kw, kind, why):
    got_kind, got_why = _drive(**kw)
    assert got_kind == kind
    assert (got_why is None) if why is None else (why in got_why)


def _moved(host, home, capsys, **kw):
    code = engine.cmd_apply(host, _args(**kw))
    return code, capsys.readouterr().out


def test_a_task_the_user_registered_is_ended_disabled_and_the_gateway_started(home, capsys):
    host = WindowsHost(home)
    host.task_writable = True

    plan_code, plan = engine.cmd_apply(host, _args(dry_run=True, json=True)), json.loads(capsys.readouterr().out)
    code, out = _moved(host, home, capsys)

    assert plan_code == engine.EXIT_OK and plan["plan"]["old_backend"]["supervisor"] == "scheduled-task"
    assert plan["plan"]["old_backend"]["unit_file_state"] == "enabled"
    titles = {s["name"]: s["title"] for s in plan["steps"]}
    assert titles["stop_old_backend"].startswith("end the old backend's task and disable it")
    assert titles["gateway_service"].startswith("make sure the gateway starts at sign-in")
    assert code == engine.EXIT_OK, out
    assert host.calls[:2] == ["set_env", "set_config"]
    assert host.calls[2:] == ["install_gateway", "old_stop", "old_disable", "gateway_start"]
    assert "its task Hermes Dashboard disabled" in out and "starts when you sign in to Windows" in out
    assert json.loads((home / "backend_migration.json").read_text())["state"] == "done"


def test_a_failed_verify_puts_the_task_back_and_runs_it(home, capsys):
    host = WindowsHost(home)
    host.task_writable = True
    host.gateway_lies = True  # /api/status never answers 200

    code, out = _moved(host, home, capsys)

    assert code == engine.EXIT_ROLLED_BACK, out
    undo = host.calls[host.calls.index("gateway_start") + 1:]
    assert undo == ["gateway_stop", "uninstall_gateway", "old_enable", "old_start"], host.calls
    assert host.old == {"enabled": True, "active": True}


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


def test_restore_puts_a_disabled_task_back_disabled(home, capsys):
    """A task that was disabled (started by hand once) stays disabled after --restore."""
    host = WindowsHost(home)
    host.task_writable = True
    host.old["enabled"] = False
    assert _moved(host, home, capsys)[0] == engine.EXIT_OK
    rec = json.loads((home / "backend_migration.json").read_text())["old_backend"]
    assert rec["unit_file_state"] == "disabled"
    assert engine.rec_enabled(rec) is False

    assert engine.cmd_restore(host, _args(apply=False, restore=True)) == engine.EXIT_OK
    assert "old_enable" not in host.calls and host.calls[-1] == "old_start"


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


def test_an_elevated_run_keeps_the_printed_steps_and_changes_nothing(home, capsys):
    host = WindowsHost(home)
    host.task_writable = True
    host.caller = {"elevated": True, "session": 1}
    before = _files(home)

    code, out = _moved(host, home, capsys)

    assert code == engine.EXIT_UNSUPPORTED and host.calls == [] and _files(home) == before
    assert "This command runs as administrator" in out and 'schtasks /End /TN "Hermes Dashboard"' in out


def test_detach_on_windows_starts_the_background_run_for_a_task_it_can_move(home, capsys):
    host = WindowsHost(home)
    host.task_writable = True

    assert engine.cmd_apply(host, _args(detach=True)) == engine.EXIT_OK
    assert host.spawned == [["-p", "default", "gateway", "migrate", "--backends", "--apply", "--yes", "--detached-run"]]


def test_a_startup_entry_is_moved_into_the_home_and_back(tmp_path):
    startup = tmp_path / "Startup"
    startup.mkdir()
    entry = startup / "Hermes Dashboard.lnk"
    entry.write_bytes(_lnk(_EXE, _ARGS))
    host = SimpleNamespace(home=tmp_path / "home")
    rec = {"supervisor": "startup-folder", "unit_path": str(entry)}

    gw.disable_backend(host, rec)
    gw.disable_backend(host, rec)  # an interrupted run's retry: already moved

    assert list(startup.iterdir()) == []  # nothing left for Explorer to open at sign-in, renamed or not
    assert (tmp_path / "home" / "backend_migration" / entry.name).read_bytes() == _lnk(_EXE, _ARGS)
    gw.enable_backend(host, rec)
    assert [p.name for p in startup.iterdir()] == [entry.name]
    assert not (tmp_path / "home" / "backend_migration" / entry.name).exists()


def test_the_printed_and_the_automatic_move_park_a_startup_entry_in_the_same_place(tmp_path):
    entry = r"C:\Users\u\AppData\Roaming\Microsoft\Windows\Start Menu\Programs\Startup\Hermes dashboard.lnk"
    home = r"C:\Users\u\AppData\Local\hermes"
    steps = gw.manual_steps("127.0.0.1", 9120, _item(supervisor="startup-folder", unit_path=entry, pid=4), home=home)
    import ntpath
    assert f'move "{entry}" "{ntpath.join(home, "backend_migration", "Hermes dashboard.lnk")}"' in steps
    assert gw.startup_backup(home, entry).name == "Hermes dashboard.lnk"
    assert gw.startup_backup(home, entry).parent.name == "backend_migration"


def test_rollback_removes_only_the_gateway_login_item_files_the_move_wrote(tmp_path, monkeypatch):
    paths = [tmp_path / "Hermes_Gateway.vbs", tmp_path / "Hermes_Gateway.cmd", tmp_path / "launcher.vbs"]
    for p in paths:
        p.write_text("x")
    monkeypatch.setattr(gw, "_launcher_paths", lambda: paths)

    gw.uninstall_gateway([str(paths[1])])  # the .cmd was there before the move

    assert [p.exists() for p in paths] == [False, True, False]


def test_the_gateway_is_started_without_touching_a_registered_gateway_task(monkeypatch):
    """`hermes gateway start` re-registers a drifted task first; an old task an administrator made cannot be
    re-registered (or put back) by this user, so the move starts the process directly."""
    from hermes_cli import gateway_windows as w
    calls = []
    pids = []
    monkeypatch.setattr(w, "start", lambda: pytest.fail("gateway_windows.start re-registers the task"))
    monkeypatch.setattr(w, "reconcile_scheduled_task", lambda name: pytest.fail("task re-registered"))
    monkeypatch.setattr(w, "_gateway_pids", lambda: list(pids))
    monkeypatch.setattr(w, "_spawn_detached", lambda: calls.append("spawn") or pids.append(7) or 7)
    monkeypatch.setattr(w, "_wait_for_gateway_ready", lambda timeout_s=0: list(pids))
    monkeypatch.setattr(w, "stop", lambda: calls.append("stop") or pids.clear())
    monkeypatch.setattr(w, "_wait_for_gateway_absent", lambda timeout_s=0: not pids)
    monkeypatch.setattr(w, "_mark_planned_restart", lambda: calls.append("marker"))
    monkeypatch.setattr(gw, "foreign_task", lambda home: None)  # this home's task (test_..._task_owner.py)

    gw.gateway_verb("start")
    gw.gateway_verb("start")  # already running: nothing
    gw.gateway_verb("restart")
    gw.gateway_verb("enable")

    assert calls == ["spawn", "stop", "marker", "spawn"]


def test_a_gateway_that_dies_right_after_its_start_fails_the_step(monkeypatch):
    from hermes_cli import gateway_windows as w
    monkeypatch.setattr(w, "_gateway_pids", list)
    monkeypatch.setattr(w, "_spawn_detached", lambda: 7)
    monkeypatch.setattr(w, "_wait_for_gateway_ready", lambda timeout_s=0: [])
    with pytest.raises(RuntimeError, match="did not stay up"):
        gw.gateway_verb("start")


class _Proc:
    """psutil.Process for a fixed table: ``table[pid] = (ppid, name, username or None, create_time)``."""
    table: dict = {}

    def __init__(self, pid=None):
        self.pid = pid
        if pid not in self.table:
            import psutil
            raise psutil.NoSuchProcess(pid)

    def ppid(self):
        return self.table[self.pid][0]

    def name(self):
        return self.table[self.pid][1]

    def username(self):
        if self.table[self.pid][2] is None:
            import psutil
            raise psutil.AccessDenied(self.pid)
        return self.table[self.pid][2]

    def create_time(self):
        return self.table[self.pid][3]


def test_a_task_started_backend_is_traced_past_a_svchost_this_user_cannot_read(monkeypatch):
    """psutil's parents() stopped at hermes.exe: the start time it read for the Task Scheduler's svchost
    (SYSTEM) was later than the task's own launcher."""
    import psutil
    _Proc.table = {11: (10, "python.exe", "u", 500.0), 10: (2296, "hermes.exe", "u", 499.0),
                   2296: (700, "svchost.exe", None, 900.0), 700: (4, "services.exe", None, 1.0)}
    monkeypatch.setattr(psutil, "Process", _Proc)
    assert [pid for pid, _name in gw._ancestors(11)] == [10, 2296, 700, 4]


def test_a_reused_parent_pid_of_this_user_ends_the_chain(monkeypatch):
    import psutil
    _Proc.table = {11: (10, "python.exe", "u", 500.0), 10: (2296, "explorer.exe", "u", 800.0)}
    monkeypatch.setattr(psutil, "Process", _Proc)
    assert gw._ancestors(11) == []


def test_the_by_hand_rollback_steps_name_the_task_or_the_entry(tmp_path):
    task = {"old_backend": {"supervisor": "scheduled-task", "unit": "Dash", "unit_file_state": "enabled"}}
    assert gw.rollback_steps(task) == ['schtasks /Change /TN "Dash" /ENABLE', 'schtasks /Run /TN "Dash"']
    task["old_backend"]["unit_file_state"] = "disabled"
    assert gw.rollback_steps(task) == ['schtasks /Change /TN "Dash" /ENABLE', 'schtasks /Run /TN "Dash"',
                                       'schtasks /Change /TN "Dash" /DISABLE']
    entry = r"C:\S\Dash.lnk"
    steps = gw.rollback_steps({"home": r"C:\h", "old_address": "127.0.0.1:9230",
                               "old_backend": {"supervisor": "startup-folder", "unit_path": entry}})
    assert steps[0].startswith('move "') and steps[0].endswith(f'"{entry}"') and "127.0.0.1:9230" in steps[1]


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


# --------------------------------------------------------------------------- Microsoft Store (MSIX) installs

_PKG = r"C:\Program Files\WindowsApps\NousResearchInc.HermesAgent_2026.7946.591.0_x64__abc123"
_PAYLOAD_PY = _PKG + r"\agent-payload\tools\python-3.14.9-win32-x64\python.exe"
_ALIAS = r"C:\Users\u\AppData\Local\Microsoft\WindowsApps\hermes.exe"


@pytest.mark.parametrize(("path", "inside"), [
    (_PAYLOAD_PY, True), (_PKG.lower() + r"\python.exe", True), (r"D:\WindowsApps\Pkg_1.0_x64__x\python.exe", True),
    (_ALIAS, False), (r"C:\Users\u\AppData\Local\hermes\tools\python-3.14.9\python.exe", False),
    (r"C:\Program Files\WindowsApps", False), (r"C:\Program Files\WindowsApps\python.exe", False), ("", False)])
def test_a_package_folder_is_told_from_the_app_execution_alias_folder(path, inside):
    assert gw.in_package_folder(path) is inside


@pytest.fixture
def store(monkeypatch, tmp_path):
    """A faked install root: ``pm.user_facing.applies`` says sealed Windows payload or not, and the launcher
    interpreter is the one the move would write (no launcher installed yet)."""
    import pm.user_facing
    from hermes_cli import gateway_windows as w
    state = {"sealed": True, "python": _PAYLOAD_PY}
    monkeypatch.setattr(pm.user_facing, "applies", lambda: state["sealed"])
    monkeypatch.setattr(w, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(w, "_launcher_settings", lambda home=None: (state["python"], str(tmp_path), str(tmp_path), ""))
    monkeypatch.setattr(w, "_resolve_detached_python", lambda p: (p, Path(p).parent, []))
    return state


def test_a_store_install_whose_launcher_runs_the_packaged_python_is_a_plan_blocker(store, tmp_path):
    why = gw.store_autostart_blocker(tmp_path)
    assert why and "Microsoft Store (MSIX)" in why and _PAYLOAD_PY in why and "#154335" in why


def test_a_store_install_whose_launcher_runs_the_alias_moves(store, tmp_path):
    store["python"] = _ALIAS
    assert gw.store_autostart_blocker(tmp_path) is None


def test_an_installed_launcher_decides_over_the_one_the_move_would_write(store, tmp_path, monkeypatch):
    from hermes_cli import gateway_runtime_service_identity as ident
    store["python"] = _ALIAS
    (tmp_path / "gateway-service").mkdir()
    (tmp_path / "gateway-service" / "Hermes_Gateway.vbs").write_text("x")
    monkeypatch.setattr(ident, "_vbs_identity", lambda text: (str(tmp_path), [_PAYLOAD_PY, "-m", "hermes_cli.main"]))
    assert "Microsoft Store" in gw.store_autostart_blocker(tmp_path)


@pytest.mark.parametrize("failure", ["unsealed", "raises"])
def test_nothing_changes_for_an_install_that_is_not_a_sealed_payload(store, tmp_path, monkeypatch, failure):
    import pm.user_facing
    store["sealed"] = False
    if failure == "raises":
        monkeypatch.setattr(pm.user_facing, "applies", lambda: (_ for _ in ()).throw(OSError("no store root")))
    assert gw.store_autostart_blocker(tmp_path) is None


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_store_install_keeps_the_printed_steps_and_changes_nothing(home, capsys, dry_run):
    host = WindowsHost(home)
    host.task_writable = True
    host.store_blocker = gw.STORE_BLOCKER.format(interpreter=_PAYLOAD_PY)
    before = _files(home)

    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = capsys.readouterr().out

    assert code == engine.EXIT_UNSUPPORTED and host.calls == [] and _files(home) == before
    assert "Microsoft Store (MSIX) install" in out and 'schtasks /End /TN "Hermes Dashboard"' in out


# --------------------------------------------------------------------------- a backend this user cannot read


def test_a_listener_this_user_cannot_identify_is_a_blocker_not_nothing_to_do(home, capsys):
    """An elevated or session-0 dashboard: its command line is unreadable, so the scan lists nothing."""
    host = WindowsHost(home)
    host.old["active"] = False  # the scan sees no backend
    host.hidden_blocker = gw.hidden_listener_blocker(
        [{"pid": 8096, "exe": r"C:\Users\u\AppData\Local\hermes\tools\python\python.exe", "host": "127.0.0.1",
          "port": 9230, "session": 0, "hermes": True}])
    before = _files(home)

    code = engine.cmd_apply(host, _args(dry_run=True))
    out = capsys.readouterr().out

    assert code != engine.EXIT_OK and host.calls == [] and _files(home) == before
    assert "pid 8096" in out and "taskkill /PID 8096 /T /F" in out and "nothing to migrate" not in out


class _Conn(SimpleNamespace):
    pass


def test_hidden_listeners_lists_only_unreadable_processes_inside_the_install(monkeypatch):
    import psutil
    root = r"C:\Users\u\AppData\Local\hermes"
    procs = {
        1: (psutil.AccessDenied(1), root + r"\tools\python\python.exe"),  # elevated backend
        2: (["python.exe", "-m", "x"], root + r"\tools\python\python.exe"),  # readable: the scan saw it
        3: (psutil.AccessDenied(3), r"C:\Windows\System32\svchost.exe"),  # not Hermes
    }

    class P:
        def __init__(self, pid):
            self.pid = pid

        def cmdline(self):
            v = procs[self.pid][0]
            if isinstance(v, Exception):
                raise v
            return v

        def exe(self):
            return procs[self.pid][1]

    listen = psutil.CONN_LISTEN
    conns = [_Conn(status=listen, pid=p, laddr=SimpleNamespace(ip="127.0.0.1", port=9230 + p)) for p in procs]
    conns.append(_Conn(status="ESTABLISHED", pid=1, laddr=SimpleNamespace(ip="127.0.0.1", port=1)))
    monkeypatch.setattr(psutil, "net_connections", lambda kind="tcp": conns)
    monkeypatch.setattr(psutil, "Process", P)
    monkeypatch.setattr(gw, "_session_of", lambda pid: 0)

    rows = gw.hidden_listeners([root])

    assert [(r["pid"], r["port"], r["session"]) for r in rows] == [(1, 9231, 0)]
    assert gw.hidden_listener_blocker([]) is None


@pytest.mark.parametrize(("tasks", "expected"), [
    ([("Hermes Dashboard", True)], ("scheduled-task", "Hermes Dashboard", None)),
    ([("Hermes Dashboard", False)], ("manual", None, None)),  # a disabled task does not start it again
    ([("A", True), ("B", True)], ("scheduled-task", None, None)),  # which to disable: printed steps
    ([], ("manual", None, None)),
])
def test_a_backend_relaunched_outside_its_task_still_names_the_task(monkeypatch, tasks, expected):
    """``hermes update`` stops a task-started backend and relaunches it from its argv: Task Scheduler is no
    longer its ancestor, but the task still starts it at the next sign-in, so the move must disable it."""
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: 700)
    monkeypatch.setattr(gw, "_ancestors", lambda pid: [(10, "python.exe")])
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: "<xml/>")
    monkeypatch.setattr(gw, "tasks_running", lambda xml, argv: list(tasks))
    monkeypatch.setattr(gw, "startup_entries_running", lambda argv, **kw: [])
    assert gw.supervisor(42, list(_BACKEND)) == expected


# ---- review round: what the move may touch is proven, not guessed ----------------------------------------

def test_a_task_that_only_mentions_the_command_in_its_arguments_is_not_the_backends_task():
    xml = _dump(_task(r"\PrintHelp", "cmd.exe", f"/c echo {_EXE} {_ARGS}"),
                _task(r"\Py", _PY, f"-I {_EXE} {_ARGS}"))
    assert gw.tasks_running(xml, _BACKEND) == [("Py", True)]


def test_two_enabled_tasks_that_start_the_backend_are_printed_steps(monkeypatch):
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: None)
    monkeypatch.setattr(gw, "_query_tasks_xml",
                        lambda: _dump(_task(r"\Morning", _EXE, _ARGS), _task(r"\Login", _EXE, _ARGS)))
    sup, unit, _path = gw.supervisor(42, list(_BACKEND))
    assert (sup, unit) == ("scheduled-task", None)
    assert _drive(supervisor=sup, unit=unit)[0] == "windows"


@pytest.mark.parametrize("entry", [
    ("other.cmd", r"C:\B\hermes.exe " + _ARGS),  # another installation's hermes.exe
    ("home.cmd", f"set HERMES_HOME=C:\\other\r\n\"{_EXE}\" {_ARGS}"),  # this install, another home
    ("bare.cmd", f"hermes {_ARGS}"),  # a bare name PATH does not resolve to this install
])
def test_a_startup_entry_this_installation_cannot_be_shown_to_own_is_printed_steps(tmp_path, monkeypatch, entry):
    monkeypatch.setattr(gw, "_on_path", lambda name: r"C:\B\hermes.exe")
    (tmp_path / entry[0]).write_text(entry[1])
    monkeypatch.setattr(gw, "startup_dirs", lambda: [tmp_path])
    monkeypatch.setattr(gw, "_schedule_service_pid", lambda: None)
    monkeypatch.setattr(gw, "_query_tasks_xml", lambda: "")
    sup, unit, path = gw.supervisor(42, list(_BACKEND))
    assert (sup, unit, path) == ("startup-folder", None, None)
    assert _drive(supervisor=sup, unit=unit, unit_path=path)[0] == "windows"
    assert (tmp_path / entry[0]).exists()


def test_a_backend_whose_session_and_elevation_are_both_unreadable_is_printed_steps():
    kind, why = _drive(supervisor="manual", unit=None, backend={"elevated": None, "session": None})
    assert kind == "windows" and "cannot read" in why


def test_a_disabled_gateway_task_is_not_autostart_and_blocks_the_plan(home, capsys, monkeypatch):
    from hermes_cli import gateway_windows as w
    import gateway.status
    monkeypatch.setattr(gateway.status, "live_gateway_pid_for_home", lambda home: None)
    monkeypatch.setattr(w, "is_task_registered", lambda: True)
    monkeypatch.setattr(w, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(gw, "task_state", lambda name: "disabled")
    monkeypatch.setattr(gw, "foreign_task", lambda home: None)
    monkeypatch.setattr(gw, "_launcher_paths", list)
    state = gw.gateway_state(home)
    assert state["installed"] and not state["enabled"]

    host = WindowsHost(home)
    host.task_writable = True  # a task this user may move: the plan reaches the gateway checks
    host.gw.update(installed=True, enabled=False, task=True, unit="Hermes_Gateway")
    before = _files(home)
    code = engine.cmd_apply(host, _args(dry_run=True))
    out = capsys.readouterr().out
    assert code != engine.EXIT_OK and _files(home) == before
    assert "Hermes_Gateway is disabled" in out and "Enable the task" in out


def test_only_this_installations_own_launcher_is_ended_with_the_backend(monkeypatch):
    import psutil
    killed = []

    def proc(pid, name, cmd, parent=None):
        return SimpleNamespace(pid=pid, name=lambda: name, cmdline=lambda: cmd, parent=lambda: parent,
                               children=lambda recursive: [], kill=lambda: killed.append(pid))

    for launcher_exe, expected in ((r"C:\B\hermes.exe", [42]), (_EXE, [42, 40])):
        killed.clear()
        parent = proc(40, "hermes.exe", [launcher_exe, *_ARGS.split()])
        child = proc(42, "python.exe", list(_BACKEND), parent)
        monkeypatch.setattr(gw, "_protected_pids", lambda: set())
        monkeypatch.setattr(psutil, "Process", lambda pid: child)
        gw.terminate_tree(SimpleNamespace(same_process=lambda *a: True), 42, 1.0)
        assert killed == expected


def test_a_listener_that_only_shares_the_python_is_not_called_hermes(monkeypatch):
    row = {"pid": 7, "exe": r"C:\Python314\python.exe", "host": "127.0.0.1", "port": 7777, "session": 0}
    text = gw.hidden_listener_blocker([{**row, "hermes": False}])
    assert text.startswith("An unidentified process") and "taskkill" not in text
    assert gw.hidden_listener_blocker([{**row, "hermes": True}]).startswith("A Hermes process")
