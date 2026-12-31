"""Whose gateway task the Windows move of ``hermes gateway migrate --backends`` may take.

A profile's gateway Scheduled Task is named after the profile only (``Hermes_Gateway_<name>``), so two
installations or custom roots can share it. The move accepts a registered task as this home's sign-in
launcher and ends it on a rollback or restart, so it must first read whose home the task's launcher runs:
another home's task, or one whose home cannot be read, is refused before anything changes and never ended.
Task Scheduler answers through ``gateway_windows`` and is replaced with fixed data here; the launcher
files are real files.
"""

from __future__ import annotations

import os

import pytest

from hermes_cli import gateway_migrate_backends_apply as engine
from hermes_cli import gateway_migrate_backends_windows as gw
from hermes_cli import gateway_windows as w
from tests.hermes_cli.test_gateway_migrate_backends_apply import _args, _files
from tests.hermes_cli.test_gateway_migrate_backends_windows import WindowsHost


def _task_xml(launcher) -> str:
    return ('<?xml version="1.0" encoding="UTF-16"?>\r\n'
            '<Task version="1.3" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">\r\n'
            '  <Actions Context="Author"><Exec><Command>wscript.exe</Command>'
            f'<Arguments>//B //Nologo "{launcher}"</Arguments></Exec></Actions>\r\n</Task>\r\n')


@pytest.fixture
def moved_home(tmp_path, monkeypatch):
    """A home the move runs on (``HERMES_HOME``), its waits shortened."""
    h = tmp_path / "hermes-home"
    h.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(h))
    for name in ("VERIFY_SECONDS", "ROLLBACK_VERIFY_SECONDS", "RESTART_HANDOFF_SECONDS"):
        monkeypatch.setattr(engine, name, 0.0)
    (h / "config.yaml").write_text("model:\n  default: fake-model\n", encoding="utf-8")
    (h / ".env").write_text("OPENAI_API_KEY=t2-fake\n", encoding="utf-8")
    os.chmod(h / ".env", 0o600)
    return h


@pytest.fixture
def task(tmp_path, monkeypatch):
    """A registered ``Hermes_Gateway`` task whose ``.vbs`` launcher runs ``task["home"]``."""
    state = {"registered": True, "home": None, "xml": True}
    launcher = tmp_path / "gateway-service" / "Hermes_Gateway.vbs"
    launcher.parent.mkdir()

    def query(name):
        if not state["xml"]:
            return None
        if state["home"] is not None:
            launcher.write_text(f'env.Item("HERMES_HOME") = "{state["home"]}"\r\n', encoding="utf-8")
        return _task_xml(launcher)

    monkeypatch.setattr(w, "is_task_registered", lambda: state["registered"])
    monkeypatch.setattr(w, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(w, "_query_scheduled_task_xml", query)
    return state


def test_this_homes_own_task_is_taken(tmp_path, task):
    task["home"] = tmp_path / "mine"
    assert gw.foreign_task(tmp_path / "mine") is None


def test_no_task_is_nobody_elses(tmp_path, task):
    task["registered"] = False
    assert gw.foreign_task(tmp_path / "mine") is None


def test_another_homes_task_is_named_with_its_home(tmp_path, task):
    task["home"] = tmp_path / "other"
    why = gw.foreign_task(tmp_path / "mine")
    assert why is not None and str(tmp_path / "other") in why


@pytest.mark.parametrize("unreadable", ["no xml", "no launcher file", "no home in the launcher"])
def test_a_task_whose_home_cannot_be_read_is_not_taken(tmp_path, task, unreadable):
    if unreadable == "no xml":
        task["xml"] = False
    elif unreadable == "no home in the launcher":
        (tmp_path / "gateway-service" / "Hermes_Gateway.vbs").write_text("WScript.Quit 0\r\n", encoding="utf-8")
    assert gw.foreign_task(tmp_path / "mine") is not None


def test_a_home_named_in_the_task_definition_itself_is_no_proof(tmp_path, task, monkeypatch):
    """Only a launcher the task starts says whose home it runs: text in the task's XML (a description, an
    argument) is not read as the home."""
    xml = (f'<Task><RegistrationInfo><Description>HERMES_HOME={tmp_path / "mine"}\r\n</Description></RegistrationInfo>'
           '<Actions><Exec><Command>C:\\Hermes\\hermes.exe</Command></Exec></Actions></Task>')
    monkeypatch.setattr(w, "_query_scheduled_task_xml", lambda name: xml)
    assert gw.foreign_task(tmp_path / "mine") is not None


def test_the_gateway_state_carries_whose_task_it_is(tmp_path, task, monkeypatch):
    import gateway.status
    monkeypatch.setattr(gateway.status, "live_gateway_pid_for_home", lambda home: None)
    monkeypatch.setattr(gw, "task_state", lambda name: "enabled")
    monkeypatch.setattr(gw, "_launcher_paths", list)
    task["home"] = tmp_path / "other"
    assert str(tmp_path / "other") in gw.gateway_state(tmp_path / "mine")["foreign"]
    task["home"] = tmp_path / "mine"
    assert gw.gateway_state(tmp_path / "mine")["foreign"] is None


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_move_beside_another_homes_task_is_refused_and_changes_nothing(moved_home, capsys, dry_run):
    home = moved_home
    host = WindowsHost(home)
    host.task_writable = True  # a backend the move could drive: the gateway check is what refuses
    host.gw.update(installed=True, enabled=True, task=True, unit="Hermes_Gateway",
                   foreign=r"runs HERMES_HOME=C:\other\home")
    before = _files(home)
    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = " ".join(capsys.readouterr().out.split())
    assert code == engine.EXIT_BLOCKED and _files(home) == before and host.calls == []
    assert r"Hermes_Gateway runs HERMES_HOME=C:\other\home" in out


@pytest.fixture
def startup_entry(tmp_path, monkeypatch):
    """No task; ``startup_entry(home)`` writes the profile's Startup-folder login item as ``hermes gateway
    install`` writes it for *home* (its ``.lnk`` chains to that home's ``gateway-service`` launcher spec)."""
    import json
    from tests.hermes_cli.test_gateway_migrate_backends_windows import _lnk

    entry = tmp_path / "Startup" / "Hermes_Gateway.lnk"
    entry.parent.mkdir()
    monkeypatch.setattr(w, "is_task_registered", lambda: False)
    monkeypatch.setattr(w, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(w, "get_startup_entry_path", lambda: entry)
    monkeypatch.setattr(w, "_legacy_startup_entry_path", lambda: entry.with_suffix(".cmd"))

    def install(home):
        launcher = home / "gateway-service" / "Hermes_Gateway.launcher.json"
        launcher.parent.mkdir(parents=True, exist_ok=True)
        launcher.write_text(
            json.dumps({
                "version": 1,
                "hermes_home": str(home),
                "working_dir": str(home),
                "env": {"HERMES_HOME": str(home), "HERMES_SUPERVISED_CHILD": "1"},
                "pythonpath": [],
                "argv": [r"C:\venv\Scripts\python.exe", "-m", "hermes_cli.main", "gateway", "run"],
            }),
            encoding="utf-8",
        )
        entry.write_bytes(_lnk(r"C:\venv\Scripts\pythonw.exe", f'--startup "{launcher}"'))
    return install


def test_another_homes_startup_login_item_is_not_taken_as_this_homes_autostart(tmp_path, startup_entry, monkeypatch):
    import gateway.status
    monkeypatch.setattr(gateway.status, "live_gateway_pid_for_home", lambda home: None)
    monkeypatch.setattr(gw, "_launcher_paths", list)
    startup_entry(tmp_path / "other")
    state = gw.gateway_state(tmp_path / "mine")
    assert state["installed"] and str(tmp_path / "other") in state["foreign"]
    startup_entry(tmp_path / "mine")
    assert gw.gateway_state(tmp_path / "mine")["foreign"] is None


def test_a_legacy_cmd_login_item_is_judged_by_the_home_it_sets(tmp_path, startup_entry):
    legacy = w._legacy_startup_entry_path()
    legacy.write_text(f'@echo off\r\nset "HERMES_HOME={tmp_path / "other"}"\r\n', encoding="utf-8")
    why = gw.foreign_startup_entry(tmp_path / "mine")
    assert why is not None and str(tmp_path / "other") in why
    legacy.write_text(f'@echo off\r\nset "HERMES_HOME={tmp_path / "mine"}"\r\n', encoding="utf-8")
    assert gw.foreign_startup_entry(tmp_path / "mine") is None


@pytest.mark.parametrize("unreadable", ["its launcher is gone", "the entry is no text"])
def test_a_startup_login_item_whose_home_cannot_be_read_is_not_taken(tmp_path, startup_entry, unreadable):
    startup_entry(tmp_path / "mine")
    if unreadable == "its launcher is gone":
        (tmp_path / "mine" / "gateway-service" / "Hermes_Gateway.launcher.json").unlink()
    else:
        w.get_startup_entry_path().write_bytes(b"\x80\x81")
    assert gw.foreign_startup_entry(tmp_path / "mine") is not None


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_move_beside_another_homes_startup_login_item_is_refused(moved_home, capsys, dry_run):
    home = moved_home
    host = WindowsHost(home)
    host.task_writable = True
    host.gw.update(installed=True, enabled=True, task=False, foreign=r"C:\S\Hermes_Gateway.vbs runs HERMES_HOME=C:\o")
    before = _files(home)
    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = " ".join(capsys.readouterr().out.split())
    assert code == engine.EXIT_BLOCKED and _files(home) == before and host.calls == []
    assert r"Startup-folder login item C:\S\Hermes_Gateway.vbs runs HERMES_HOME=C:\o" in out


@pytest.mark.parametrize("verb", ["stop", "restart"])
def test_another_homes_task_is_never_ended(tmp_path, task, monkeypatch, verb):
    task["home"] = tmp_path / "other"
    monkeypatch.setattr(w, "_hermes_home", lambda: tmp_path / "mine")
    monkeypatch.setattr(w, "stop", lambda: pytest.fail("another home's task was ended"))
    with pytest.raises(RuntimeError, match="another Hermes home"):
        gw.gateway_verb(verb)


def test_a_gateway_task_whose_enablement_cannot_be_read_is_not_taken_as_enabled(tmp_path, task, monkeypatch):
    """schtasks /Query failed: a disabled gateway task would pass the plan's disabled-task check, and nothing
    would start at the next sign-in."""
    import gateway.status
    monkeypatch.setattr(gateway.status, "live_gateway_pid_for_home", lambda home: None)
    monkeypatch.setattr(gw, "task_state", lambda name: None)
    monkeypatch.setattr(gw, "_launcher_paths", list)
    task["home"] = tmp_path / "mine"
    assert gw.gateway_state(tmp_path / "mine")["state_unread"] is True
    monkeypatch.setattr(gw, "task_state", lambda name: "enabled")
    assert gw.gateway_state(tmp_path / "mine")["state_unread"] is False


@pytest.mark.parametrize("dry_run", [True, False])
def test_a_move_beside_a_gateway_task_whose_state_cannot_be_read_is_refused(moved_home, capsys, dry_run):
    home = moved_home
    host = WindowsHost(home)
    host.task_writable = True
    host.gw.update(installed=True, enabled=True, task=True, state_unread=True)
    before = _files(home)
    code = engine.cmd_apply(host, _args(dry_run=dry_run))
    out = " ".join(capsys.readouterr().out.split())
    assert code == engine.EXIT_BLOCKED and _files(home) == before and host.calls == [], out
    assert "Whether the gateway's sign-in task Hermes_Gateway is enabled cannot be read" in out


@pytest.mark.parametrize(("rc", "xml", "expected"), [
    (0, '<?xml version="1.0" encoding="UTF-16"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        '<Settings><Enabled>true</Enabled></Settings></Task>', "enabled"),
    (0, '<?xml version="1.0" encoding="UTF-16"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        '<Settings></Settings></Task>', "enabled"),
    (0, '<?xml version="1.0" encoding="UTF-16"?><Task xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">'
        '<Settings><Enabled>false</Enabled></Settings></Task>', "disabled"),
    (0, "<Task><Settings>", None),
    (1, "", None),
])
def test_task_state_reads_task_xml_with_defusedxml(monkeypatch, rc, xml, expected):
    monkeypatch.setattr(gw, "_schtasks", lambda args: (rc, xml, ""))
    assert gw.task_state("Hermes_Gateway") == expected
