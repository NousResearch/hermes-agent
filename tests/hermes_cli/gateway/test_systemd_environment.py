"""System unit comparisons must be independent of the shell checking status (#178037)."""

import pytest

from hermes_cli import gateway as gateway_cli


@pytest.mark.platforms("linux", "macos")
@pytest.mark.parametrize("installed_ld", ["", "/opt/rocm/lib"])
def test_system_unit_status_ignores_shell_paths_but_checks_managed_dirs(tmp_path, monkeypatch, installed_ld):
    unit = tmp_path / "hermes-gateway.service"
    monkeypatch.setattr(gateway_cli, "get_systemd_unit_path", lambda system=False: unit)
    monkeypatch.setattr(gateway_cli, "_system_service_identity", lambda user: ("alice", "staff", str(tmp_path), 1001))
    monkeypatch.setattr(gateway_cli, "_build_service_path_dirs", lambda: ["/opt/hermes/node/bin"])
    monkeypatch.setattr(gateway_cli, "is_wsl", lambda: True)
    monkeypatch.setattr(gateway_cli.shutil, "which", lambda name: None)
    monkeypatch.setenv("LD_LIBRARY_PATH", installed_ld)
    installed = gateway_cli.generate_systemd_unit(system=True, run_as_user="alice")
    unit.write_text(installed, encoding="utf-8")

    monkeypatch.setenv("LD_LIBRARY_PATH", "/opt/rocm/lib:/opt/rocm-wsl/lib")
    assert gateway_cli.systemd_unit_is_current(system=True)
    powershell = "/mnt/c/WINDOWS/System32/WindowsPowerShell/v1.0/powershell.exe"
    monkeypatch.setattr(gateway_cli.shutil, "which", lambda name: powershell if name == "powershell.exe" else None)
    assert gateway_cli.systemd_unit_is_current(system=True)
    assert unit.read_text(encoding="utf-8") == installed

    # Reverse the direction: the installer saw PowerShell and the status caller does not.
    rich = gateway_cli.generate_systemd_unit(system=True, run_as_user="alice")
    assert "WindowsPowerShell/v1.0" in rich and "/opt/rocm-wsl/lib" in rich
    unit.write_text(rich, encoding="utf-8")
    monkeypatch.setattr(gateway_cli.shutil, "which", lambda name: None)
    monkeypatch.setenv("LD_LIBRARY_PATH", installed_ld)
    assert gateway_cli.systemd_unit_is_current(system=True)

    for missing in ("/opt/hermes/node/bin:", "/usr/local/sbin:", "ExecStart="):
        unit.write_text(installed.replace(missing, ""), encoding="utf-8")
        assert not gateway_cli.systemd_unit_is_current(system=True)
