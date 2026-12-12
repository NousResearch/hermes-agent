"""Tests for tests/install/e2e-assets/windows-old-gateway-stop.ps1.

The Windows packaged-update leg stops OLD's background gateway before Update now only when the
installed OLD lacks the package-update drain (#168133); an OLD that has it must keep its gateway
running so the leg exercises the drain. Runs the real script on Windows PowerShell 5.1 against a
fake installed package whose `hermes_cli.main` records how it was run.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("windows")

SCRIPT = Path(__file__).resolve().parents[3] / "tests" / "install" / "e2e-assets" / "windows-old-gateway-stop.ps1"


def _package(tmp_path: Path, *, has_drain: bool, stop_exit: int = 0, hang: bool = False) -> Path:
    payload = tmp_path / "pkg" / "app" / "resources" / "agent-payload"
    cli = payload / "hermes-agent" / "hermes_cli"
    cli.mkdir(parents=True)
    (payload / "site").mkdir()
    (cli / "__init__.py").write_text("", encoding="utf-8")
    if has_drain:
        (cli / "windows_package_update_gateways.py").write_text("", encoding="utf-8")
    calls = tmp_path / "calls.txt"
    (cli / "main.py").write_text(
        "import os, sys, time\n"
        "def main():\n"
        f"    with open({str(calls)!r}, 'a', encoding='utf-8') as f:\n"
        "        f.write(' '.join(sys.argv[1:]) + '|' + os.environ['PYTHONPATH'] + '\\n')\n"
        f"    if {hang!r}:\n"
        "        time.sleep(600)\n"
        f"    return {stop_exit}\n",
        encoding="utf-8",
    )
    tools = payload / "tools"
    tools.mkdir()
    (tools / "python.cmd").write_text(f'@"{sys.executable}" %*\n@exit /b %ERRORLEVEL%\n', encoding="utf-8")
    return tmp_path / "pkg"


def _run(tmp_path: Path, package: Path, *, timeout_seconds: int = 60):
    powershell = shutil.which("powershell")
    assert powershell, "Windows PowerShell is required on Windows hosts"
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"tag": "v1.0.2", "runtime": {
        "repoDir": "hermes-agent", "sitePackages": "site", "storePython": "tools/python.cmd"}}), encoding="utf-8")
    proof = tmp_path / "proof"
    command = (
        "$ErrorActionPreference = 'Stop'; "
        f"& '{SCRIPT}' -OldInstallLocation '{package}' -StopTimeoutSeconds {timeout_seconds} "
        f"-Stamp (Get-Content -Raw -LiteralPath '{stamp}' | ConvertFrom-Json) -ProofDir '{proof}'"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180, check=False,
    )
    calls = tmp_path / "calls.txt"
    report = json.loads((proof / "old-gateway.json").read_text(encoding="utf-8-sig"))
    return result, (calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []), report


def test_old_without_the_drain_has_its_gateway_stopped_by_its_own_cli(tmp_path):
    package = _package(tmp_path, has_drain=False)
    result, calls, report = _run(tmp_path, package)

    assert result.returncode == 0, result.stdout + result.stderr
    [call] = calls
    argv, python_path = call.split("|")
    assert argv == "gateway stop"
    assert Path(python_path.split(os.pathsep)[0]) == package / "app" / "resources" / "agent-payload" / "hermes-agent"
    assert "::notice title=OLD gateway stopped before the update::" in result.stdout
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
    assert len(calls) == 1
    assert report["stopped"] is False and report["exitCode"] == 3


def test_a_stuck_stop_fails_within_its_bound_and_prints_where_it_hung(tmp_path):
    result, calls, report = _run(tmp_path, _package(tmp_path, has_drain=False, hang=True), timeout_seconds=3)

    combined = result.stdout + result.stderr
    assert result.returncode != 0
    assert len(calls) == 1
    assert "did not finish within 3s" in combined
    assert "in main" in combined  # the stuck CLI's own stack
    assert report["timedOut"] is True and report["stopped"] is False
