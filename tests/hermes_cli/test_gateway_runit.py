"""Tests for the Void Linux / runit (``sv``) gateway service backend."""

from __future__ import annotations

import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

import hermes_cli.gateway as gateway_cli
import hermes_cli.gateway_runit as runit
from gateway import status as gw_status
from hermes_cli.service_manager import (
    RunitServiceManager,
    ServiceManager,
    detect_service_manager,
    get_service_manager,
)


def _patch_runit_dirs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    sys_sv = tmp_path / "etc" / "sv"
    sys_runsv = tmp_path / "var" / "service"
    user_home = tmp_path / "home" / "alice"
    hermes_home = user_home / ".hermes"
    sys_sv.mkdir(parents=True, exist_ok=True)
    sys_runsv.mkdir(parents=True, exist_ok=True)
    hermes_home.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(runit, "RUNIT_SYSTEM_SV_DIR", sys_sv)
    monkeypatch.setattr(runit, "RUNIT_SYSTEM_RUNSV_DIR", sys_runsv)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: user_home))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    monkeypatch.delenv("SVDIR", raising=False)
    monkeypatch.setattr(gateway_cli, "get_hermes_home", lambda: hermes_home)
    monkeypatch.setattr(gateway_cli, "get_service_name", lambda: "hermes-gateway")
    monkeypatch.setattr(gateway_cli, "get_python_path", lambda: "/opt/venv/bin/python")
    monkeypatch.setattr(gateway_cli, "_stable_service_working_dir", lambda: str(hermes_home))
    monkeypatch.setattr(gateway_cli, "_build_service_path_dirs", lambda: ["/opt/venv/bin"])
    monkeypatch.setattr(gateway_cli, "_build_user_local_paths", lambda home, existing: [])
    monkeypatch.setattr(gateway_cli, "_profile_arg", lambda hermes_home=None: "")
    return sys_sv, sys_runsv, user_home, hermes_home


class TestRunitDetection:
    def test_supports_runit_true_when_pid1_is_runit(self, monkeypatch):
        monkeypatch.setattr(gateway_cli, "is_linux", lambda: True)
        monkeypatch.setattr(gateway_cli, "is_termux", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_container", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_wsl", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)
        monkeypatch.setattr(runit.shutil, "which", lambda cmd: "/usr/bin/sv" if cmd == "sv" else None)
        monkeypatch.setattr(runit, "is_runit_pid1", lambda: True)

        assert runit.supports_runit_services() is True

    def test_supports_runit_false_when_systemd_active(self, monkeypatch):
        monkeypatch.setattr(gateway_cli, "is_linux", lambda: True)
        monkeypatch.setattr(gateway_cli, "is_termux", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: True)
        monkeypatch.setattr(runit.shutil, "which", lambda cmd: "/usr/bin/sv")
        monkeypatch.setattr(runit, "is_runit_pid1", lambda: True)

        assert runit.supports_runit_services() is False

    def test_supports_runit_false_without_sv_binary(self, monkeypatch):
        monkeypatch.setattr(gateway_cli, "is_linux", lambda: True)
        monkeypatch.setattr(gateway_cli, "is_termux", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)
        monkeypatch.setattr(runit.shutil, "which", lambda cmd: None)
        monkeypatch.setattr(runit, "is_runit_pid1", lambda: True)

        assert runit.supports_runit_services() is False

    def test_supports_runit_container_requires_pid1_and_var_service(self, monkeypatch, tmp_path):
        missing_var_service = tmp_path / "missing-var-service"
        monkeypatch.setattr(runit, "RUNIT_SYSTEM_RUNSV_DIR", missing_var_service)
        monkeypatch.setattr(gateway_cli, "is_linux", lambda: True)
        monkeypatch.setattr(gateway_cli, "is_termux", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_container", lambda: True)
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)
        monkeypatch.setattr(runit.shutil, "which", lambda cmd: "/usr/bin/sv")
        monkeypatch.setattr(runit, "is_runit_pid1", lambda: True)

        assert runit.supports_runit_services() is False
        missing_var_service.mkdir()
        assert runit.supports_runit_services() is True

    def test_get_user_svdir_honors_svdir_env(self, monkeypatch, tmp_path):
        custom = tmp_path / "my-sv"
        monkeypatch.setenv("SVDIR", str(custom))
        assert runit.get_user_svdir() == custom

    def test_get_user_svdir_ignores_system_var_service(self, monkeypatch, tmp_path):
        fake_home = tmp_path / "home" / "bob"
        monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
        monkeypatch.setenv("SVDIR", "/var/service")
        assert runit.get_user_svdir() == fake_home / "service"


class TestSvStatusParsing:
    @pytest.mark.parametrize(
        ("output", "expected"),
        [
            ("run: /var/service/hermes-gateway: (pid 1234) 42s; run: log: (pid 1235) 42s", ("run", 1234)),
            ("finish: /var/service/hermes-gateway: (pid 99) 1s", ("finish", 99)),
            ("down: /var/service/hermes-gateway: 12s, normally up", ("down", None)),
            ("fail: /var/service/hermes-gateway: unable to change to service directory", ("fail", None)),
            ("warning: /var/service/hermes-gateway: unable to open supervise/ok", ("fail", None)),
            ("", ("unknown", None)),
            ("unexpected text", ("unknown", None)),
        ],
    )
    def test_parse_sv_status(self, output, expected):
        assert runit.parse_sv_status(output) == expected


class TestRunitScriptGeneration:
    def test_user_run_and_log_scripts(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, _user_home, hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(gateway_cli, "_profile_arg", lambda hermes_home=None: "--profile coder")

        run_script = runit.generate_run_script(system=False)
        log_script = runit.generate_log_run_script(system=False)

        assert run_script.startswith("#!/bin/sh\nexec 2>&1\n")
        assert f"export HERMES_HOME={hermes_home}" in run_script
        assert "exec /opt/venv/bin/python -m hermes_cli.main --profile coder gateway run --replace" in run_script
        assert "chpst" not in run_script

        assert f"LOG_DIR={hermes_home}/logs/runit" in log_script
        assert 'exec svlogd -tt "$LOG_DIR"' in log_script

    def test_system_run_and_log_scripts_use_chpst(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, _user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        target_home = tmp_path / "home" / "bob"
        target_hermes = target_home / ".hermes"
        monkeypatch.setattr(
            gateway_cli,
            "_system_service_identity",
            lambda run_as_user=None: ("bob", "bobgrp", str(target_home), 1001),
        )
        monkeypatch.setattr(gateway_cli, "_hermes_home_for_target_user", lambda h: str(target_hermes))
        monkeypatch.setattr(gateway_cli, "_remap_path_for_user", lambda p, h: p)

        run_script = runit.generate_run_script(system=True, run_as_user="bob")
        log_script = runit.generate_log_run_script(system=True, run_as_user="bob")

        assert "export USER=bob" in run_script
        assert "export LOGNAME=bob" in run_script
        assert f"export HOME={target_home}" in run_script
        assert f"export HERMES_HOME={target_hermes}" in run_script
        assert "exec chpst -u bob:bobgrp /opt/venv/bin/python -m hermes_cli.main gateway run --replace" in run_script
        assert 'exec chpst -u bob:bobgrp svlogd -tt "$LOG_DIR"' in log_script

    def test_read_run_script_env_roundtrip_with_spaces(self, tmp_path):
        run_path = tmp_path / "run"
        run_path.write_text("#!/bin/sh\nexport HERMES_HOME='/tmp/my hermes home'\n", encoding="utf-8")
        assert runit.read_run_script_env(run_path, "HERMES_HOME") == "/tmp/my hermes home"


class TestRunitLifecycle:
    def test_install_user_creates_scripts_and_symlink(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)

        runit.install(force=False, system=False, enable_on_startup=True)

        svc_dir = user_home / ".config" / "runit" / "sv" / "hermes-gateway"
        enabled = user_home / "service" / "hermes-gateway"
        assert (svc_dir / "run").exists()
        assert (svc_dir / "log" / "run").exists()
        assert stat.S_IMODE((svc_dir / "run").stat().st_mode) == 0o755
        assert stat.S_IMODE((svc_dir / "log" / "run").stat().st_mode) == 0o755
        assert enabled.is_symlink()
        assert enabled.resolve() == svc_dir.resolve()
        assert not (svc_dir / "down").exists()
        assert (hermes_home / "logs" / "runit").is_dir()

    def test_install_disabled_writes_down_marker(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)

        runit.install(force=False, system=False, enable_on_startup=False)

        svc_dir = user_home / ".config" / "runit" / "sv" / "hermes-gateway"
        enabled = user_home / "service" / "hermes-gateway"
        assert (svc_dir / "down").exists()
        assert not enabled.exists()
        assert runit.is_installed(system=False) is True
        assert runit.is_start_on_boot_enabled(system=False) is False

    def test_install_refuses_foreign_hermes_home(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        svc_dir = user_home / ".config" / "runit" / "sv" / "hermes-gateway"
        svc_dir.mkdir(parents=True)
        (svc_dir / "run").write_text("#!/bin/sh\nexport HERMES_HOME=/other/install/.hermes\n", encoding="utf-8")

        with pytest.raises(SystemExit):
            runit.install(force=True, system=False)

    def test_sudo_default_root_home_allows_system_service_lifecycle(self, monkeypatch, tmp_path):
        sys_sv, sys_runsv, _user_home, alice_home = _patch_runit_dirs(monkeypatch, tmp_path)
        root_default = tmp_path / "root" / ".hermes"
        root_default.mkdir(parents=True)
        svc_dir = sys_sv / "hermes-gateway"
        svc_dir.mkdir(parents=True)
        (svc_dir / "run").write_text(
            f"#!/bin/sh\nexport USER=alice\nexport HERMES_HOME={alice_home}\n",
            encoding="utf-8",
        )
        enabled = sys_runsv / "hermes-gateway"
        enabled.symlink_to(svc_dir)

        monkeypatch.setattr(gateway_cli, "get_hermes_home", lambda: root_default)
        monkeypatch.setattr(gateway_cli, "_require_root_for_system_service", lambda action: None)
        monkeypatch.setattr("hermes_constants.account_default_hermes_home", lambda: root_default)

        assert runit.service_belongs_to_current_home(True, "start") is True
        assert runit.service_belongs_to_current_home(True, "stop") is True
        assert runit.service_belongs_to_current_home(True, "restart") is True
        assert runit.service_belongs_to_current_home(True, "uninstall") is True
        assert runit.service_belongs_to_current_home(True, "overwrite") is True

        # Non-default (foreign) home must still be refused even for system scope.
        other_home = tmp_path / "other" / ".hermes"
        other_home.mkdir(parents=True)
        monkeypatch.setattr(gateway_cli, "get_hermes_home", lambda: other_home)
        assert runit.service_belongs_to_current_home(True, "stop") is False

    def test_uninstall_py_skips_foreign_runit_service(self, monkeypatch, tmp_path):
        import hermes_cli.uninstall as uninstall_mod

        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        svc_dir = user_home / ".config" / "runit" / "sv" / "hermes-gateway"
        svc_dir.mkdir(parents=True)
        (svc_dir / "run").write_text("#!/bin/sh\nexport HERMES_HOME=/other/install/.hermes\n", encoding="utf-8")

        assert uninstall_mod._remove_runit_gateway() is False
        assert svc_dir.exists()

    def test_uninstall_py_removes_owned_user_runit_service(self, monkeypatch, tmp_path):
        import hermes_cli.uninstall as uninstall_mod

        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)
        monkeypatch.setattr(runit, "_run_sv", lambda args, **kw: SimpleNamespace(returncode=0, stdout="", stderr=""))

        assert uninstall_mod._remove_runit_gateway() is True
        assert not (user_home / ".config" / "runit" / "sv" / "hermes-gateway").exists()

    def test_uninstall_keep_running_writes_down_without_stopping(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        calls = []
        monkeypatch.setattr(runit, "_run_sv", lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""))

        assert runit.uninstall(system=False, stop=False) is True
        svc_dir = user_home / ".config" / "runit" / "sv" / "hermes-gateway"
        enabled = user_home / "service" / "hermes-gateway"
        assert (svc_dir / "down").exists()
        assert enabled.is_symlink()
        assert calls == []

    def test_uninstall_removes_symlink_and_service_dir(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        calls = []
        monkeypatch.setattr(runit, "_run_sv", lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""))

        assert runit.uninstall(system=False, stop=True) is True
        svc_dir = user_home / ".config" / "runit" / "sv" / "hermes-gateway"
        enabled = user_home / "service" / "hermes-gateway"
        assert not enabled.exists() and not enabled.is_symlink()
        assert not svc_dir.exists()
        assert any("stop" in cmd for cmd in calls)

    def test_start_waits_for_supervision_and_invokes_sv_start(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        calls = []
        monkeypatch.setattr(runit, "_wait_for_supervision", lambda path, timeout=10.0: True)
        monkeypatch.setattr(runit, "_run_sv", lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""))

        runit.start(system=False)
        enabled = user_home / "service" / "hermes-gateway"
        assert calls == [["-w", "30", "start", str(enabled)]]

    def test_start_exits_when_user_runsvdir_not_running(self, monkeypatch, tmp_path, capsys):
        _sys_sv, _sys_runsv, _user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: False)
        runit.install(system=False, enable_on_startup=True)

        with pytest.raises(SystemExit):
            runit.start(system=False)
        assert "runsvdir" in capsys.readouterr().out

    def test_stop_writes_planned_marker_and_handles_timeout(self, monkeypatch, tmp_path, capsys):
        _sys_sv, _sys_runsv, _user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        markers = []
        monkeypatch.setattr(gw_status, "get_running_pid", lambda cleanup_stale=True: 4242)
        monkeypatch.setattr(gw_status, "write_planned_stop_marker", lambda pid: markers.append(pid) or True)

        def fake_sv(args, **kw):
            raise subprocess.TimeoutExpired(["sv", *args], kw.get("timeout"))

        monkeypatch.setattr(runit, "_run_sv", fake_sv)
        runit.stop(system=False)

        assert markers == [4242]
        assert "still stopping" in capsys.readouterr().out

    def test_restart_prefers_graceful_sigusr1_then_pid_change(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, _user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        calls = []
        monkeypatch.setattr(gw_status, "get_running_pid", lambda: 111)
        monkeypatch.setattr(gateway_cli, "_graceful_restart_via_sigusr1", lambda pid, timeout: pid == 111)
        monkeypatch.setattr(runit, "_wait_for_pid_change", lambda path, old_pid, timeout=15.0: 222)
        monkeypatch.setattr(runit, "_run_sv", lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""))

        runit.restart(system=False)
        assert not any("restart" in cmd for cmd in calls)

    def test_restart_falls_back_to_sv_restart(self, monkeypatch, tmp_path):
        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        calls = []
        monkeypatch.setattr(gw_status, "get_running_pid", lambda: 111)
        monkeypatch.setattr(gateway_cli, "_graceful_restart_via_sigusr1", lambda pid, timeout: False)
        monkeypatch.setattr(runit, "_run_sv", lambda args, **kw: calls.append(args) or SimpleNamespace(returncode=0, stdout="", stderr=""))

        runit.restart(system=False)
        enabled = user_home / "service" / "hermes-gateway"
        assert any(cmd[-2:] == ["restart", str(enabled)] for cmd in calls)

    def test_status_deep_shows_current_log_tail(self, monkeypatch, tmp_path, capsys):
        _sys_sv, _sys_runsv, _user_home, hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        runit.install(system=False, enable_on_startup=True)

        log_file = hermes_home / "logs" / "runit" / "current"
        log_file.write_text("\n".join(f"line-{i}" for i in range(30)) + "\n", encoding="utf-8")
        monkeypatch.setattr(
            runit,
            "_run_sv",
            lambda args, **kw: SimpleNamespace(
                returncode=0,
                stdout="run: hermes-gateway: (pid 555) 10s",
                stderr="",
            ),
        )
        monkeypatch.setattr(gateway_cli, "_runtime_health_lines", list)

        runit.status(deep=True, system=False, full=False)
        out = capsys.readouterr().out
        assert "running (PID 555)" in out
        assert "line-29" in out
        assert "line-0" not in out


class TestRunitIntegration:
    def test_service_manager_detects_and_returns_runit(self, monkeypatch):
        monkeypatch.setattr("hermes_cli.service_manager._s6_running", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_windows", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_macos", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_runit_services", lambda: True)

        assert detect_service_manager() == "runit"
        mgr = get_service_manager()
        assert isinstance(mgr, RunitServiceManager)
        assert isinstance(mgr, ServiceManager)
        assert mgr.kind == "runit"
        assert mgr.supports_runtime_registration() is False

    def test_gateway_facade_routes_to_runit(self, monkeypatch, tmp_path):
        _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(gateway_cli, "is_linux", lambda: True)
        monkeypatch.setattr(gateway_cli, "is_macos", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_windows", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_container", lambda: False)
        monkeypatch.setattr(gateway_cli, "is_termux", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)
        monkeypatch.setattr(gateway_cli, "supports_runit_services", lambda: True)
        monkeypatch.setattr(gateway_cli, "find_gateway_pids", lambda: [777])
        monkeypatch.setattr(runit, "is_installed", lambda system=None: True)
        monkeypatch.setattr(runit, "probe_service_running", lambda system=False: (False, True, 777))

        assert gateway_cli._service_backend() == "runit"
        assert gateway_cli._installed_service_kind_for(lambda: False) == "runit"
        snap = gateway_cli.get_gateway_runtime_snapshot()
        assert snap.manager == "runit (user)"
        assert snap.service_installed is True
        assert snap.service_running is True
        assert snap.service_scope == "user"
        assert snap.gateway_pids == (777,)

    def test_setup_service_enabled_and_disable_login(self, monkeypatch, tmp_path):
        from hermes_cli import gateway_setup_service as setup_svc

        _sys_sv, _sys_runsv, user_home, _hermes_home = _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(runit, "is_user_runsvdir_running", lambda svdir=None: True)
        monkeypatch.setattr(gateway_cli, "_service_mgmt_blocked", lambda: False)
        monkeypatch.setattr(gateway_cli, "_service_backend", lambda windows=True: "runit")
        monkeypatch.setattr(gateway_cli, "_refuse_from_inside_gateway", lambda verb, reason: None)

        runit.install(system=False, enable_on_startup=True)
        assert setup_svc.service_enabled("runit") is True

        setup_svc.disable_login_service(SimpleNamespace(system=False))
        assert setup_svc.service_enabled("runit") is False
        assert (user_home / ".config" / "runit" / "sv" / "hermes-gateway" / "down").exists()

    def test_wizard_install_service_defaults_to_user_scope(self, monkeypatch):
        import hermes_cli.gateway_setup_wizard as wizard

        calls = []
        fake_runit = SimpleNamespace(install=lambda **kw: calls.append(("install", kw)))
        monkeypatch.setattr(gateway_cli, "is_wsl", lambda: False)
        monkeypatch.setattr(gateway_cli, "prompt_yes_no", lambda question, default=True: True)
        monkeypatch.setattr(gateway_cli, "_gw_runit", lambda: fake_runit)
        monkeypatch.setattr(gateway_cli, "_setup_service_action", lambda action, **kw: calls.append((action, kw)))
        monkeypatch.setattr(gateway_cli, "supports_systemd_services", lambda: False)

        wizard._wizard_install_service("runit")

        assert calls[0] == ("install", {"force": False, "system": False, "enable_on_startup": True})
        assert calls[1] == ("start", {"failed_label": "Start failed", "system": False})

    def test_cmd_install_dispatches_runit_and_honors_flags(self, monkeypatch, tmp_path):
        _patch_runit_dirs(monkeypatch, tmp_path)
        calls = []
        fake_runit = SimpleNamespace(
            install=lambda **kw: calls.append(("install", kw)),
            start=lambda **kw: calls.append(("start", kw)),
        )
        monkeypatch.setattr(gateway_cli, "is_managed", lambda: False)
        monkeypatch.setattr(gateway_cli, "_guard_named_profile_under_multiplexer", lambda force=False: None)
        monkeypatch.setattr(gateway_cli, "_service_mgmt_blocked", lambda: False)
        monkeypatch.setattr(gateway_cli, "_service_backend", lambda: "runit")
        monkeypatch.setattr(gateway_cli, "_gw_runit", lambda: fake_runit)
        monkeypatch.setattr("hermes_cli.gateway_setup_service.record_installed_choice", lambda backend, args: None)

        args = SimpleNamespace(
            if_missing=False,
            force=False,
            system=False,
            run_as_user=None,
            start_now=False,
            start_on_login=True,
        )
        gateway_cli._cmd_install(args)
        assert calls == [("install", {"force": False, "system": False, "run_as_user": None, "enable_on_startup": True})]

    def test_container_snapshot_reports_runit_when_active(self, monkeypatch, tmp_path):
        _patch_runit_dirs(monkeypatch, tmp_path)
        monkeypatch.setattr(gateway_cli, "is_linux", lambda: True)
        monkeypatch.setattr("hermes_constants.is_container", lambda: True)
        monkeypatch.setattr(gateway_cli, "is_termux", lambda: False)
        monkeypatch.setattr(gateway_cli, "find_gateway_pids", lambda: [901])
        monkeypatch.setattr(gateway_cli, "_s6_gateway_snapshot", lambda pids: None)
        monkeypatch.setattr(gateway_cli, "supports_runit_services", lambda: True)
        monkeypatch.setattr(runit, "is_installed", lambda system=None: True)
        monkeypatch.setattr(runit, "probe_service_running", lambda system=False: (True, True, 901))

        snap = gateway_cli.get_gateway_runtime_snapshot(system=True)
        assert snap.manager == "runit (system)"
        assert snap.service_installed is True
        assert snap.service_running is True
        assert snap.service_scope == "system"
        assert snap.gateway_pids == (901,)
