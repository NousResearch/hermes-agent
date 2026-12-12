"""Tests for tests/install/e2e-assets/windows-old-gateway-stop.ps1.

The Windows packaged-update leg stops OLD's background gateway before Update now only when the
installed OLD lacks the package-update drain (#168133); an OLD that has it must keep its gateway
running so the leg exercises the drain. Runs the real script on Windows PowerShell 5.1 against a
fake installed package whose manifest names a CLI alias that records how it was run.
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


def _package(tmp_path: Path, *, has_drain: bool, stop_exit: int = 0, hang: bool = False) -> Path:
    cli = tmp_path / "pkg" / "app" / "resources" / "agent-payload" / "hermes-agent" / "hermes_cli"
    cli.mkdir(parents=True)
    if has_drain:
        (cli / "windows_package_update_gateways.py").write_text("", encoding="utf-8")
    aliases = tmp_path / "aliases"
    aliases.mkdir()
    calls = tmp_path / "calls.txt"
    wait = "@ping -n 30 127.0.0.1 >nul\n" if hang else ""
    (aliases / "hermes.cmd").write_text(f'@echo %*>>"{calls}"\n{wait}@exit /b {stop_exit}\n', encoding="utf-8")
    (aliases / "hermes-acp.cmd").write_text("@exit /b 9\n", encoding="utf-8")
    return tmp_path / "pkg"


def _run(tmp_path: Path, package: Path, *, timeout_seconds: int = 60):
    powershell = shutil.which("powershell")
    assert powershell, "Windows PowerShell is required on Windows hosts"
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"tag": "v1.0.2", "runtime": {
        "repoDir": "hermes-agent", "commands": {"hermes": "bin/hermes.exe"}}}), encoding="utf-8")
    manifest = tmp_path / "AppxManifest.xml"
    manifest.write_text(MANIFEST, encoding="utf-8")
    proof = tmp_path / "proof"
    command = (
        "$ErrorActionPreference = 'Stop'; "
        f"& '{SCRIPT}' -OldInstallLocation '{package}' -AliasDir '{tmp_path / 'aliases'}' "
        f"-StopTimeoutSeconds {timeout_seconds} -Manifest ([xml](Get-Content -Raw -LiteralPath '{manifest}')) "
        f"-Stamp (Get-Content -Raw -LiteralPath '{stamp}' | ConvertFrom-Json) -ProofDir '{proof}'"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, check=False,
    )
    calls = tmp_path / "calls.txt"
    report = json.loads((proof / "old-gateway.json").read_text(encoding="utf-8-sig"))
    return result, (calls.read_text(encoding="utf-8").split() if calls.exists() else []), report


def test_old_without_the_drain_has_its_gateway_stopped_through_its_cli_alias(tmp_path):
    result, calls, report = _run(tmp_path, _package(tmp_path, has_drain=False))

    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == ["gateway", "stop"]
    assert "::notice title=OLD gateway stopped before the update::" in result.stdout
    assert Path(report["cli"]).name == "hermes.cmd"
    assert report["hasDrain"] is False and report["stopped"] is True and report["exitCode"] == 0


def test_old_with_the_drain_keeps_its_gateway_for_the_update(tmp_path):
    result, calls, report = _run(tmp_path, _package(tmp_path, has_drain=True))

    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == []
    assert report["hasDrain"] is True and report["stopped"] is False


def test_a_failed_stop_fails_the_leg_and_records_the_exit_code(tmp_path):
    result, calls, report = _run(tmp_path, _package(tmp_path, has_drain=False, stop_exit=3))

    assert result.returncode != 0
    assert "gateway stop exited 3" in result.stdout + result.stderr
    assert calls == ["gateway", "stop"]
    assert report["stopped"] is False and report["exitCode"] == 3


def test_a_stuck_stop_fails_within_its_bound_and_names_what_still_runs(tmp_path):
    result, calls, report = _run(tmp_path, _package(tmp_path, has_drain=False, hang=True), timeout_seconds=3)

    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert calls == ["gateway", "stop"]
    assert "did not finish within 3s" in combined
    assert "still running:" in combined and "PING.EXE" in combined.upper()
    assert report["timedOut"] is True and report["stopped"] is False
