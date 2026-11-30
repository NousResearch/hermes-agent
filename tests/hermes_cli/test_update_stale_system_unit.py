"""#151375: a non-root ``hermes update`` must not restart a system unit that launches the old runtime."""
import getpass
from types import SimpleNamespace

import pytest

from hermes_cli import gateway as gateway_mod
from hermes_cli import update_cmd_fleet as fleet

LEGACY_EXEC = "ExecStart=/home/u/.hermes/hermes-agent/venv/bin/python -m hermes_cli.main gateway run --replace"


def _restart_installed_unit(tmp_path, monkeypatch, edit):
    """Run the update's per-unit restart against an installed system unit (systemctl recorded)."""
    monkeypatch.setattr(gateway_mod, "_SYSTEM_UNIT_DIR", tmp_path)
    home = str(tmp_path / "hermes-home")
    monkeypatch.setattr(gateway_mod, "_hermes_home_for_target_user", lambda _home_dir: home)
    monkeypatch.setattr(gateway_mod, "get_python_path", lambda: "/opt/hermes/env/bin/python")
    monkeypatch.setattr(gateway_mod, "PROJECT_ROOT", tmp_path / "checkout")
    generated = gateway_mod.generate_systemd_unit(system=True, run_as_user=getpass.getuser())
    svc = gateway_mod.get_service_name()
    (tmp_path / f"{svc}.service").write_text("\n".join(map(edit, generated.splitlines())) + "\n", encoding="utf-8")

    calls = []

    def recorded_systemctl(argv, **_kwargs):
        calls.append(argv)
        out = "active\n" if "is-active" in argv else ("0\n" if "show" in argv else "")
        return SimpleNamespace(returncode=0, stdout=out, stderr="")

    monkeypatch.setattr(fleet, "_systemctl", recorded_systemctl)
    monkeypatch.setattr(fleet, "_systemd_unit_owned_by_update", lambda *_a, **_k: True)
    monkeypatch.setattr(fleet, "_needs_sudo", lambda scope: scope == "system")  # non-root updater
    monkeypatch.setattr(fleet, "_sudo_noninteractive_ok", lambda _probe: True)  # passwordless sudo
    restarted, failed = [], []
    fleet._restart_one_systemd_gateway_unit(
        svc, scope="system", scope_cmd=["systemctl"], drain_budget=1.0, _manage_cmd_cache={},
        restarted_services=restarted, failed_or_stale_units=failed)
    mutating = [c for c in calls if {"restart", "start", "reset-failed"} & set(c)]
    return svc, restarted, failed, mutating


@pytest.mark.platforms("linux")
def test_stale_exec_start_is_left_running_and_reported(tmp_path, monkeypatch, capsys):
    svc, restarted, failed, mutating = _restart_installed_unit(
        tmp_path, monkeypatch, lambda line: LEGACY_EXEC if line.startswith("ExecStart=") else line)

    assert (restarted, failed, mutating) == ([], [svc], [])
    assert "sudo hermes gateway restart --system" in capsys.readouterr().out


@pytest.mark.platforms("linux")
def test_drift_outside_exec_start_still_restarts(tmp_path, monkeypatch):
    svc, restarted, failed, mutating = _restart_installed_unit(
        tmp_path, monkeypatch, lambda line: line.replace("RestartSec=5", "RestartSec=30"))

    assert (restarted, failed) == ([svc], [])
    assert mutating
