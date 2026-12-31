"""A Microsoft Store install's sign-in launchers run the package's alias (#154335).

Only the sign-in launchers change: starts made from a running Hermes keep running Python, and an
ordinary install renders the same bytes as before.
"""
import json
from pathlib import PurePosixPath, PureWindowsPath
from types import SimpleNamespace

import pytest

from hermes_cli import gateway_migrate_backends_windows as migrate_win
from hermes_cli import gateway_windows
from hermes_cli.gateway_runtime_service_identity import launcher_spec_identity
from hermes_cli.gateway_windows_store import AliasUnavailable
from tests.hermes_cli.gateway_windows_store.packaged import (
    PER_PACKAGE,
    PER_PACKAGE_GATEWAY,
    PYTHON,
    SHARED_GATEWAY,
    as_unpackaged,
    settings,
)

pytestmark = pytest.mark.platforms("any")


@pytest.mark.parametrize("found", [{PER_PACKAGE_GATEWAY}, {PER_PACKAGE_GATEWAY, SHARED_GATEWAY}])
def test_the_sign_in_launchers_run_the_package_alias(store, monkeypatch, found):
    store.present.update(found)
    rendered = gateway_windows._render_launchers(settings(store.home, "--profile work"), store.home / "Hermes_Gateway.cmd")
    assert [path.name for path, _, _ in rendered] == ["Hermes_Gateway.cmd", "Hermes_Gateway.launcher.json"]
    cmd, raw_spec = rendered[0][1], rendered[1][1]

    configured, argv, requires = launcher_spec_identity(raw_spec.encode("utf-8"))
    assert configured == str(store.home)
    assert argv == [PER_PACKAGE, "--profile", "work", "gateway", "run"]
    assert requires == PER_PACKAGE_GATEWAY
    data = json.loads(raw_spec)
    assert data["pythonpath"] == []
    assert "VIRTUAL_ENV" not in data["env"]
    assert f"{PER_PACKAGE} --profile work gateway run" in cmd.splitlines()
    assert cmd.splitlines().index(f"if not exist {PER_PACKAGE} exit /b 0") == len(cmd.splitlines()) - 3

    as_unpackaged(monkeypatch)
    py_data = json.loads(gateway_windows._render_launchers(settings(store.home, "--profile work"), store.home / "Hermes_Gateway.cmd")[1][1])
    assert "requires" not in py_data and py_data["argv"][0] == PYTHON


def test_without_the_alias_no_launcher_is_rendered(store):
    with pytest.raises(AliasUnavailable):
        gateway_windows._render_launchers(settings(store.home), store.home / "Hermes_Gateway.cmd")


def test_starts_from_a_running_hermes_keep_running_python(store, monkeypatch):
    """``hermes gateway start``/``restart`` run inside the package already: no alias needed or used."""
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    argv, _cwd, _env = gateway_windows._build_gateway_argv(store.home)
    assert argv[:3] == [PYTHON, "-m", "hermes_cli.main"] and argv[-2:] == ["gateway", "run"]


_PYTHON = r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"
_VENV = r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv"
_WORK = r"C:\Users\Sam\AppData\Local\hermes"


@pytest.mark.parametrize("path_rules", [None, PureWindowsPath, PurePosixPath])
@pytest.mark.parametrize("profile", ["", "--profile work"])
def test_an_ordinary_install_renders_a_json_spec_and_cmd_without_vbs(tmp_path, monkeypatch, profile, path_rules):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Sam\AppData\Local")
    monkeypatch.setattr(gateway_windows, "project_root_str", lambda: rf"{_WORK}\hermes-agent")
    monkeypatch.setattr(gateway_windows, "_resolve_detached_python", lambda python: (python, _VENV, []))
    monkeypatch.setattr(gateway_windows, "_preserve_hermes_home_path", lambda path: str(path))
    if path_rules is not None:
        monkeypatch.setattr(gateway_windows, "Path", path_rules)
    cmd = gateway_windows._build_gateway_cmd_script(_PYTHON, _WORK, _WORK, profile)
    spec = json.loads(gateway_windows._build_gateway_launcher_spec(_PYTHON, _WORK, _WORK, profile))
    expected_tail = [*profile.split(), "gateway", "run"]
    assert f"{_PYTHON} -m hermes_cli.main {' '.join(expected_tail)}" in cmd.splitlines()
    assert spec == {
        "version": 1,
        "hermes_home": _WORK,
        "working_dir": _WORK,
        "env": {
            "HERMES_HOME": _WORK,
            "PYTHONIOENCODING": "utf-8",
            "HERMES_GATEWAY_DETACHED": "1",
            "HERMES_SUPERVISED_CHILD": "1",
            "VIRTUAL_ENV": _VENV,
        },
        "pythonpath": [rf"{_WORK}\hermes-agent"],
        "argv": [_PYTHON, "-m", "hermes_cli.main", *expected_tail],
    }


@pytest.fixture
def windows(store, monkeypatch):
    calls = []
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(gateway_windows, "_exec_schtasks", lambda args, **_k: calls.append(args) or (1, "", "not found"))
    monkeypatch.setattr(gateway_windows, "_start_or_report_running", lambda *a: calls.append(["start"]))
    monkeypatch.setenv("APPDATA", str(store.home / "AppData"))
    return SimpleNamespace(**vars(store), calls=calls)


@pytest.mark.parametrize("start_now", [False, True])
def test_install_refuses_without_the_alias_and_writes_nothing(windows, capsys, start_now):
    with pytest.raises(SystemExit) as exited:
        gateway_windows.install(start_now=start_now, start_on_login=True)

    assert exited.value.code == 1
    out = capsys.readouterr().out
    assert "✗ Gateway auto-start not installed." in out and "App execution aliases > Hermes" in out
    assert not list((windows.home / "gateway-service").glob("*.vbs"))
    assert not list((windows.home / "gateway-service").glob("*.launcher.json"))
    assert not any(call[0] in {"/Create", "/Delete"} for call in windows.calls)
    assert (["start"] in windows.calls) is start_now


def test_repairs_and_drift_report_the_missing_alias_without_raising(windows, monkeypatch, capsys):
    monkeypatch.setattr(gateway_windows, "scheduled_task_drift", lambda _name: ["launcher arguments differs"])
    monkeypatch.setattr(migrate_win, "foreign_task", lambda _home: None)
    monkeypatch.setattr(migrate_win, "task_state", lambda _name: "enabled")
    assert gateway_windows.reconcile_scheduled_task("Hermes_Gateway") is False
    assert "⚠ Windows starts this Microsoft Store install" in capsys.readouterr().out
    assert gateway_windows.launcher_script_drift() == []
    monkeypatch.setattr(gateway_windows, "is_task_registered", lambda: False)
    legacy = gateway_windows._legacy_startup_entry_path()
    legacy.parent.mkdir(parents=True)
    legacy.write_text("@echo off\r\n", encoding="utf-8")
    done, warnings = gateway_windows.reconcile_autostart_launchers()
    assert done == [] and "App execution aliases" in warnings[0]


