"""Tests for tests/install/e2e-assets/windows-old-gateway-stop.ps1.

An OLD without the package-update drain (#168133) has its gateway stopped once its app has quit
for the update: through OLD's CLI alias, or, when that launch does not finish, by PID and
creation time. An OLD with the drain keeps its gateway so the leg exercises the drain. Runs the
real script on Windows PowerShell 5.1 against a fake installed package, with the process table
and Stop-Process shadowed like the sibling windows-stale-processes tests.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("windows")

SCRIPT = Path(__file__).resolve().parents[3] / "tests" / "install" / "e2e-assets" / "windows-old-gateway-stop.ps1"

MANIFEST = """<?xml version="1.0" encoding="utf-8"?>
<Package xmlns="http://schemas.microsoft.com/appx/manifest/foundation/windows10"
         xmlns:uap5="http://schemas.microsoft.com/appx/manifest/uap/windows10/5">
  <Applications>
    <Application Id="Hermes" Executable="app\\Hermes Agent.exe">
      <Extensions>
        <uap5:Extension Category="windows.appExecutionAlias" Executable="app\\resources\\agent-payload\\bin\\hermes-acp.exe">
          <uap5:AppExecutionAlias><uap5:ExecutionAlias Alias="hermes-acp.cmd" /></uap5:AppExecutionAlias>
        </uap5:Extension>
        <uap5:Extension Category="windows.appExecutionAlias" Executable="app\\resources\\agent-payload\\bin\\hermes.exe">
          <uap5:AppExecutionAlias><uap5:ExecutionAlias Alias="hermes.cmd" /></uap5:AppExecutionAlias>
        </uap5:Extension>
      </Extensions>
    </Application>
  </Applications>
</Package>
"""


class Fixture:
    def __init__(self, tmp_path: Path, *, has_drain: bool = False, gateway: bool = True, cli_hangs: bool = False):
        self.tmp = tmp_path
        self.package = tmp_path / "pkg"
        cli = self.package / "app" / "resources" / "agent-payload" / "hermes-agent" / "hermes_cli"
        cli.mkdir(parents=True)
        if has_drain:
            (cli / "windows_package_update_gateways.py").write_text("", encoding="utf-8")
        self.processes = tmp_path / "processes.json"
        python = self.package / "app" / "resources" / "agent-payload" / "tools" / "python" / "python.exe"
        if gateway:
            self.processes.write_text(json.dumps([
                {"ProcessId": 4242, "ParentProcessId": 1, "Name": "python.exe", "CreationDate": "2026-12-12T05:57:50Z",
                 "ExecutablePath": str(python), "CommandLine": "python.exe -m hermes_cli.main gateway run --quiet"},
                {"ProcessId": 77, "ParentProcessId": 1, "Name": "python.exe", "CreationDate": "2026-12-12T05:00:00Z",
                 "ExecutablePath": str(tmp_path / "pkg_sibling" / "python.exe"), "CommandLine": "python.exe"},
            ]), encoding="utf-8")
        self.calls = tmp_path / "calls.txt"
        self.killed = tmp_path / "killed.txt"
        aliases = tmp_path / "aliases"
        aliases.mkdir()
        body = "@ping -n 30 127.0.0.1 >nul\n" if cli_hangs else f'@del "{self.processes}"\n'
        (aliases / "hermes.cmd").write_text(f'@echo %*>>"{self.calls}"\n{body}@exit /b 0\n', encoding="utf-8")
        (aliases / "hermes-acp.cmd").write_text("@exit /b 9\n", encoding="utf-8")
        self.stamp = tmp_path / "stamp.json"
        self.stamp.write_text(json.dumps({"tag": "v1.0.0", "runtime": {
            "repoDir": "hermes-agent", "commands": {"hermes": "bin/hermes.exe"}}}), encoding="utf-8")
        self.manifest = tmp_path / "AppxManifest.xml"
        self.manifest.write_text(MANIFEST, encoding="utf-8")
        self.proof = tmp_path / "proof"

    def run(self, mode: str, *, pid_reused: bool = False):
        powershell = shutil.which("powershell")
        assert powershell, "Windows PowerShell is required on Windows hosts"
        reuse = "$true" if pid_reused else "$false"
        command = (
            "$global:cim = 0\n"
            "function Get-CimInstance { param([string]$ClassName)\n"
            f"    $global:cim++\n"
            f"    if (-not (Test-Path -LiteralPath '{self.processes}')) {{ return @() }}\n"
            f"    $rows = @(Get-Content -Raw -LiteralPath '{self.processes}' | ConvertFrom-Json)\n"
            f"    if ({reuse} -and $global:cim -gt 1) {{ foreach ($r in $rows) {{ $r.CreationDate = '2026-12-12T06:00:00Z' }} }}\n"
            "    $rows }\n"
            "function Stop-Process { param([int]$Id, [switch]$Force)\n"
            f"    Add-Content -LiteralPath '{self.killed}' -Value $Id; Remove-Item -LiteralPath '{self.processes}' }}\n"
            "$ErrorActionPreference = 'Stop'\n"
            f"$r = & '{SCRIPT}' -Mode {mode} -OldInstallLocation '{self.package}' -AliasDir '{self.tmp / 'aliases'}' "
            f"-CliTimeoutSeconds 3 -GoneTimeoutSeconds 2 -Manifest ([xml](Get-Content -Raw -LiteralPath '{self.manifest}')) "
            f"-Stamp (Get-Content -Raw -LiteralPath '{self.stamp}' | ConvertFrom-Json) -ProofDir '{self.proof}'\n"
            "Write-Output \"RESULT=$r\"\n"
        )
        result = subprocess.run(
            [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, check=False,
        )
        self.output = result.stdout + result.stderr
        return result

    def lines(self, path: Path) -> list[str]:
        return path.read_text(encoding="utf-8").split() if path.exists() else []

    def report(self, name: str) -> dict:
        return json.loads((self.proof / name).read_text(encoding="utf-8-sig"))


@pytest.mark.parametrize("has_drain", [False, True])
def test_check_reads_the_drain_from_olds_installed_tree(tmp_path, has_drain):
    fx = Fixture(tmp_path, has_drain=has_drain)
    result = fx.run("Check")

    assert result.returncode == 0, fx.output
    assert f"RESULT={has_drain}" in result.stdout
    assert fx.report("old-gateway.json")["hasDrain"] is has_drain
    assert fx.lines(fx.calls) == [] and fx.lines(fx.killed) == []


def test_stop_runs_olds_cli_alias_once_the_app_has_quit(tmp_path):
    fx = Fixture(tmp_path)
    result = fx.run("Stop")

    assert result.returncode == 0, fx.output
    assert "RESULT=cli" in result.stdout
    assert fx.lines(fx.calls) == ["gateway", "stop"]
    assert fx.lines(fx.killed) == []
    stop = fx.report("old-gateway-stop.json")
    assert stop["path"] == "cli" and Path(stop["cli"]).name == "hermes.cmd"
    assert [g["ProcessId"] for g in stop["gateways"]] == [4242]


def test_a_cli_that_does_not_finish_falls_back_to_killing_that_gateway(tmp_path):
    fx = Fixture(tmp_path, cli_hangs=True)
    result = fx.run("Stop")

    assert result.returncode == 0, fx.output
    assert "RESULT=kill" in result.stdout
    assert "::warning title=OLD gateway killed::" in fx.output and "did not finish within 3s" in fx.output
    assert fx.lines(fx.killed) == ["4242"]
    stop = fx.report("old-gateway-stop.json")
    assert stop["path"] == "kill" and stop["cliTimedOut"] is True
    assert [k["ProcessId"] for k in stop["killed"]] == [4242]


def test_a_reused_pid_is_not_killed_and_the_stop_fails(tmp_path):
    fx = Fixture(tmp_path, cli_hangs=True)
    result = fx.run("Stop", pid_reused=True)

    assert result.returncode != 0
    assert fx.lines(fx.killed) == []
    assert "still runs after the kill stop" in fx.output


def test_no_gateway_left_means_nothing_is_run(tmp_path):
    fx = Fixture(tmp_path, gateway=False)
    result = fx.run("Stop")

    assert result.returncode == 0, fx.output
    assert "RESULT=none" in result.stdout
    assert fx.lines(fx.calls) == [] and fx.lines(fx.killed) == []
