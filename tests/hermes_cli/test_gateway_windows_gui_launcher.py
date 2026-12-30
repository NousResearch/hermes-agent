"""Behavior tests for ``hermes_cli.gateway_windows_launcher`` and GUI-launcher upgrade paths."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import gateway_migrate_backends_windows as migrate_win
from hermes_cli import gateway_windows, gateway_windows_launcher as launcher, gateway_windows_shortcut


def _write_spec(path: Path, data: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return path


def _base_spec(home: Path, argv: list[str], **extra) -> dict:
    return {
        "version": 1,
        "hermes_home": str(home),
        "working_dir": str(home),
        "env": {"HERMES_HOME": str(home), "HERMES_GATEWAY_DETACHED": "1"},
        "pythonpath": [],
        "argv": argv,
        **extra,
    }


@pytest.mark.platforms("any")
def test_launcher_runs_under_isolated_mode_and_maps_exit_codes(tmp_path):
    """``python -I gateway_windows_launcher.py`` imports only stdlib and maps 78/owned-1 -> 0."""
    home = tmp_path / "home 方舟"
    home.mkdir()
    script = Path(launcher.__file__).resolve()
    for code, pid_exists, expected in ((0, False, 0), (3, False, 3), (1, False, 1), (1, True, 0), (78, False, 0)):
        pid = home / "gateway.pid"
        if pid_exists:
            pid.write_text("{}", encoding="utf-8")
        else:
            pid.unlink(missing_ok=True)
        stub = tmp_path / f"exit_{code}_{int(pid_exists)}.py"
        stub.write_text(f"import sys; sys.exit({code})\n", encoding="utf-8")
        spec = _write_spec(tmp_path / f"t_{code}_{int(pid_exists)}.launcher.json", _base_spec(home, [sys.executable, str(stub)]))
        res = subprocess.run([sys.executable, "-I", str(script), str(spec)], capture_output=True, text=True, timeout=30, check=False)
        assert res.returncode == expected, (code, pid_exists, res.stderr)


@pytest.mark.platforms("any")
def test_launcher_exits_zero_when_spec_or_requires_is_missing(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    assert launcher.main(["hermes-gateway.exe", str(tmp_path / "missing.launcher.json")]) == 0

    spec = _write_spec(
        tmp_path / "Hermes_Gateway.launcher.json",
        _base_spec(home, [sys.executable, "-c", "raise SystemExit(9)"], requires=str(tmp_path / "gone-alias.exe")),
    )
    assert launcher.main(["hermes-gateway.exe", str(spec)]) == 0
    assert launcher.main(["hermes-gateway.exe", "--startup", str(spec)]) == 0


@pytest.mark.platforms("any")
def test_launcher_prefers_packaged_sibling_cli_exe_and_sets_venv(tmp_path, monkeypatch):
    payload = tmp_path / "agent-payload"
    bin_dir = payload / "bin"
    venv_dir = payload / "venv"
    bin_dir.mkdir(parents=True)
    venv_dir.mkdir()
    gw_exe = bin_dir / "hermes-canary-gateway.exe"
    cli_exe = bin_dir / "hermes-canary.exe"
    gw_exe.write_bytes(b"")
    cli_exe.write_bytes(b"")
    alias = tmp_path / "WindowsApps" / "pfn" / "hermes-canary-gateway.exe"
    alias.parent.mkdir(parents=True)
    alias.write_bytes(b"")
    home = tmp_path / "home"
    home.mkdir()
    spec = _write_spec(
        tmp_path / "Hermes_Gateway.launcher.json",
        _base_spec(
            home,
            [r"C:\Users\Sam\AppData\Local\Microsoft\WindowsApps\pfn\hermes-canary.exe", "gateway", "run"],
            requires=str(alias),
        ),
    )
    seen: list[tuple] = []
    monkeypatch.setattr(launcher, "_spawn_hidden", lambda argv, cwd, env: seen.append((argv, cwd, env)) or 0)
    assert launcher.main([str(gw_exe), str(spec)]) == 0
    assert len(seen) == 1
    assert seen[0][0] == [str(cli_exe), "gateway", "run"]
    assert seen[0][2]["VIRTUAL_ENV"] == str(venv_dir)


@pytest.mark.platforms("any")
def test_startup_loop_relaunches_on_75_and_treats_ntstatus_decision_as_unknown(tmp_path, monkeypatch):
    """An NTSTATUS crash code (e.g. 0xC0000135) from ``relaunch-decision`` must not be misread as
    ``_WAIT_KNOWN + generation`` and spin for 2 hours."""
    home = tmp_path / "home"
    home.mkdir()
    spec = _write_spec(
        tmp_path / "Hermes_Gateway.launcher.json",
        _base_spec(home, [sys.executable, "-m", "hermes_cli.main", "gateway", "run"], restart_delay_ms=1, update_poll_ms=1),
    )
    sleeps: list[float] = []
    monkeypatch.setattr(launcher.time, "sleep", sleeps.append)

    decisions = iter([0xC0000135])
    runs = iter([75])
    monkeypatch.setattr(launcher, "_ask_decision", lambda *_a: next(decisions))
    monkeypatch.setattr(launcher, "_run_once", lambda *_a: next(runs))
    assert launcher.main(["pythonw.exe", "--startup", str(spec)]) == 75
    assert sleeps == []

    # Normal sequence: WAIT -> WAIT_KNOWN+2 -> LAUNCH -> exit 75 -> LAUNCH -> exit 0.
    phases: list[str] = []
    answers = iter([launcher._WAIT, launcher._WAIT_KNOWN + 2, launcher._LAUNCH, launcher._LAUNCH])
    runs2 = iter([75, 0])
    monkeypatch.setattr(launcher, "_ask_decision", lambda _s, _g, phase, _a0: phases.append(phase) or next(answers))
    monkeypatch.setattr(launcher, "_run_once", lambda *_a: next(runs2))
    assert launcher.main(["pythonw.exe", "--startup", str(spec)]) == 0
    assert phases == ["logon", "wait:", "wait:2", "relaunch"]


@pytest.mark.platforms("any")
def test_reconcile_removes_legacy_vbs_only_after_task_reregistration_succeeds(tmp_path, monkeypatch):
    home = tmp_path / "home"
    svc = home / "gateway-service"
    svc.mkdir(parents=True)
    cmd = svc / "Hermes_Gateway.cmd"
    vbs = svc / "Hermes_Gateway.vbs"
    decide = svc / "Hermes_Gateway.decide.vbs"
    vbs.write_text("legacy", encoding="utf-16")
    decide.write_text("legacy", encoding="utf-16")

    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(gateway_windows, "_assert_windows", lambda: None)
    monkeypatch.setattr(gateway_windows, "get_task_name", lambda: "Hermes_Gateway")
    monkeypatch.setattr(gateway_windows, "get_task_script_path", lambda: cmd)
    monkeypatch.setattr(gateway_windows, "scheduled_task_drift", lambda _n: ["launcher command differs"])
    monkeypatch.setattr(migrate_win, "foreign_task", lambda _home: None)
    monkeypatch.setattr(migrate_win, "task_state", lambda _name: "enabled")
    monkeypatch.setattr(gateway_windows, "_launcher_settings", lambda h=None: (sys.executable, str(home), str(home), ""))
    monkeypatch.setattr(gateway_windows, "_install_scheduled_task", lambda _n, _s: (False, "denied"))

    assert gateway_windows.reconcile_scheduled_task("Hermes_Gateway") is False
    assert vbs.exists() and decide.exists(), "legacy .vbs removed even though schtasks /Create failed"

    monkeypatch.setattr(gateway_windows, "_install_scheduled_task", lambda _n, _s: (True, "ok"))
    assert gateway_windows.reconcile_scheduled_task("Hermes_Gateway") is True
    assert not vbs.exists() and not decide.exists()
    assert gateway_windows.launcher_spec_path(cmd).is_file()


@pytest.mark.platforms("any")
def test_launcher_spec_parser_returns_frozen_model_and_rejects_malformed_consistently(tmp_path):
    """Execution, identity verification, and owner discovery share parse_launcher_spec."""
    from dataclasses import FrozenInstanceError
    from hermes_cli.gateway_runtime_service_identity import Unverified, launcher_spec_identity
    from hermes_cli.gateway_service_owner import service_definition_homes

    home = tmp_path / "home"
    valid = json.dumps(_base_spec(home, [sys.executable, "-m", "hermes_cli.main", "gateway", "run"], env={"HERMES_HOME": str(home), "HERMES_SUPERVISED_CHILD": "1"}))
    spec = launcher.parse_launcher_spec(valid)
    assert isinstance(spec, launcher.LauncherSpec) and spec.hermes_home == str(home)
    with pytest.raises(FrozenInstanceError):
        spec.hermes_home = "other"  # type: ignore[misc]
    assert launcher_spec_identity(valid.encode("utf-8"))[0] == str(home)
    assert service_definition_homes(valid) == [str(home)]

    for bad in (
        '{"version": 2}',
        '{"version": 1, "hermes_home": "C:\\\\x"}',
        '{"version": true, "hermes_home": "C:\\\\x", "working_dir": "C:\\\\x", "env": {}, "pythonpath": [], "argv": ["a"]}',
        '{"version": 1, "hermes_home": "C:\\\\x", "working_dir": "C:\\\\x", "env": {}, "pythonpath": [], "argv": ["a"], "extra": 1}',
    ):
        with pytest.raises(ValueError):
            launcher.parse_launcher_spec(bad)
        with pytest.raises(Unverified):
            launcher_spec_identity(bad.encode("utf-8"))
        assert service_definition_homes(bad) == []


@pytest.mark.platforms("any")
def test_verify_windows_task_flags_packaged_launcher_script_with_live_pythonw_as_stale(tmp_path, monkeypatch):
    """If a task's live source pythonw.exe was paired with a versioned WindowsApps
    gateway_windows_launcher.py, verification returns stale (StaleLauncherAction) rather than
    refusing with service_identity_unverified; an unrelated non-packaged script stays refused."""
    from hermes_cli import gateway_windows_store
    from hermes_cli.gateway_runtime_service_identity import Unverified, _verify_windows_exec_action
    from tests.hermes_cli.gateway_windows_store.packaged import FULL_NAME

    home = tmp_path / "home"
    home.mkdir()
    spec = _write_spec(
        home / "Hermes_Gateway.launcher.json",
        _base_spec(
            home,
            [sys.executable, "-m", "hermes_cli.main", "gateway", "run"],
            env={"HERMES_HOME": str(home), "HERMES_SUPERVISED_CHILD": "1"},
        ),
    )
    pyw = gateway_windows.gui_python_for(sys.executable)
    pf = tmp_path / "Program Files"
    monkeypatch.setenv("ProgramFiles", str(pf))
    packaged_py = pf / "WindowsApps" / FULL_NAME / "app" / "resources" / "agent-payload" / "repo" / "hermes_cli" / "gateway_windows_launcher.py"
    assert gateway_windows_store.is_packaged_program(str(packaged_py))
    _cfg, _argv, stale = _verify_windows_exec_action(pyw, f'-I "{packaged_py}" "{spec}"')
    assert stale is not None

    rogue_py = tmp_path / "evil" / "gateway_windows_launcher.py"
    rogue_py.parent.mkdir()
    rogue_py.write_text("# rogue\n", encoding="utf-8")
    with pytest.raises(Unverified):
        _verify_windows_exec_action(pyw, f'-I "{rogue_py}" "{spec}"')


@pytest.mark.platforms("any")
def test_write_shortcut_rejects_non_lnk(tmp_path):
    with pytest.raises(ValueError):
        gateway_windows_shortcut.write_shortcut(tmp_path / "bad.vbs", target="pythonw.exe")


@pytest.mark.platforms("windows")
def test_write_shortcut_round_trips_non_ascii_with_com(tmp_path):
    from hermes_cli.gateway_migrate_backends_windows import lnk_command

    target = Path(sys.executable)
    spec = tmp_path / "Usuário 方舟" / "Hermes_Gateway.launcher.json"
    spec.parent.mkdir(parents=True)
    spec.write_text("{}", encoding="utf-8")
    link = tmp_path / "Startup" / "Hermes_Gateway.lnk"
    gateway_windows_shortcut.write_shortcut(
        link,
        target=str(target),
        arguments=f'-I "C:\\x\\gateway_windows_launcher.py" --startup "{spec}"',
        working_dir=str(spec.parent),
        description="Hermes test shortcut",
    )
    assert link.is_file()
    parsed = lnk_command(link.read_bytes())
    assert parsed is not None
    assert Path(parsed[0]).resolve() == target.resolve()
    assert "--startup" in parsed and str(spec) in parsed
