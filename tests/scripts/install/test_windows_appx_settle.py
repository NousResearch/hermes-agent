"""Tests for tests/install/e2e-assets/windows-appx-settle.ps1.

After the update the leg launches NEW by path for its chat. An AppX deployment the update set off
(App Installer re-registering itself) can refuse that launch with "Access is denied", so the leg
waits for deployments to settle and retries only that refusal. Runs the real functions on
Windows PowerShell 5.1 with Get-Process, Get-AppxPackage and Get-WinEvent shadowed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("windows")

HELPER = Path(__file__).resolve().parents[3] / "tests" / "install" / "e2e-assets" / "windows-appx-settle.ps1"


def _run(tmp_path: Path, body: str):
    powershell = shutil.which("powershell")
    assert powershell, "Windows PowerShell is required on Windows hosts"
    script = tmp_path / "case.ps1"
    script.write_text(f"$ErrorActionPreference = 'Stop'\n. '{HELPER}'\n$receipt = '{tmp_path / 'receipt.json'}'\n{body}\n", encoding="utf-8")
    return subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False,
    )


SHADOWS = """
$global:reads = 0
function Get-Process { param($Name, $ErrorAction) $global:reads++; if ($global:reads -le $global:busyReads) { [pscustomobject]@{ Id = 1 } } }
function Get-AppxPackage { param($Name) [pscustomobject]@{ Version = $global:version } }
function Get-WinEvent { param($LogName, $MaxEvents, $ErrorAction) [pscustomobject]@{ TimeCreated = (& $global:eventTime) } }
$global:version = '1.30.320.0'
"""


def test_settle_waits_out_app_installer_then_reports_idle(tmp_path):
    result = _run(tmp_path, SHADOWS + """
$global:busyReads = 3
$global:eventTime = { [datetime]'2026-12-12T00:00:00' }
$idle = Wait-AppxDeploymentsIdle -TimeoutSec 20 -QuietSec 1
Write-Output "IDLE=$idle READS=$global:reads"
""")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IDLE=True" in result.stdout
    reads = int(result.stdout.split("READS=")[1].split()[0])
    assert reads >= 5  # three busy reads, then two quiet ones
    assert "deployments idle after" in result.stdout


def test_settle_gives_up_bounded_while_deployments_keep_logging(tmp_path):
    result = _run(tmp_path, SHADOWS + """
$global:busyReads = 0
$global:eventTime = { Get-Date }
$idle = Wait-AppxDeploymentsIdle -TimeoutSec 3 -QuietSec 1
Write-Output "IDLE=$idle"
""")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "IDLE=False" in result.stdout
    assert "::warning title=AppX deployments still active::" in result.stdout


RETRY = """
$global:calls = 0
$global:settles = 0
$action = {
    $global:calls++
    $text = $global:failures[$global:calls - 1]
    if ($text) { Set-Content -LiteralPath $receipt -Value $text; throw 'Node failed: desktop-smoke.ts' }
    Set-Content -LiteralPath $receipt -Value '{"status":"passed"}'
}
try { Invoke-WithAccessDeniedRetry -Action $action -ReceiptPath $receipt -BackoffSec @(0, 0) -Settle { $global:settles++ }; Write-Output 'OK' }
catch { Write-Output "THREW=$($_.Exception.Message)" }
Write-Output "CALLS=$global:calls SETTLES=$global:settles"
"""


def test_a_denied_launch_is_retried_after_a_settle(tmp_path):
    result = _run(tmp_path, "$global:failures = @('{\"error\":\"[pid=4180][err] Access is denied.\"}')\n" + RETRY)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "OK" in result.stdout and "CALLS=2 SETTLES=1" in result.stdout
    assert "::warning title=NEW launch denied::attempt 1" in result.stdout


def test_any_other_failure_is_not_retried(tmp_path):
    result = _run(tmp_path, "$global:failures = @('{\"error\":\"chat never became ready\"}')\n" + RETRY)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "THREW=Node failed: desktop-smoke.ts" in result.stdout
    assert "CALLS=1 SETTLES=0" in result.stdout


def test_retries_are_bounded(tmp_path):
    denied = '{"error":"Access is denied."}'
    result = _run(tmp_path, f"$global:failures = @('{denied}', '{denied}', '{denied}', '{denied}')\n" + RETRY)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "THREW=Node failed" in result.stdout
    assert "CALLS=3 SETTLES=2" in result.stdout
