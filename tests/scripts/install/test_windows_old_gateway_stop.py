"""Tests for tests/install/e2e-assets/windows-old-gateway-stop.ps1.

The Windows packaged-update leg stops OLD's background gateway before Update now only when the
installed OLD lacks the package-update drain (#168133); an OLD that has it must keep its gateway
running so the leg exercises the drain. Runs the real script on Windows PowerShell 5.1 against a
fake installed package whose `hermes` command records its arguments.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("windows")

SCRIPT = Path(__file__).resolve().parents[3] / "tests" / "install" / "e2e-assets" / "windows-old-gateway-stop.ps1"


def _package(tmp_path: Path, *, has_drain: bool, stop_exit: int = 0) -> Path:
    payload = tmp_path / "pkg" / "app" / "resources" / "agent-payload"
    cli = payload / "hermes-agent" / "hermes_cli"
    cli.mkdir(parents=True)
    if has_drain:
        (cli / "windows_package_update_gateways.py").write_text("", encoding="utf-8")
    bin_dir = payload / "bin"
    bin_dir.mkdir()
    calls = tmp_path / "calls.txt"
    (bin_dir / "hermes.ps1").write_text(
        f"Add-Content -LiteralPath '{calls}' -Value ($args -join ' ')\nexit {stop_exit}\n", encoding="utf-8"
    )
    return tmp_path / "pkg"


def _run(tmp_path: Path, package: Path):
    powershell = shutil.which("powershell")
    assert powershell, "Windows PowerShell is required on Windows hosts"
    stamp = tmp_path / "stamp.json"
    stamp.write_text(json.dumps({"tag": "v1.0.2", "runtime": {
        "repoDir": "hermes-agent", "commands": {"hermes": "bin/hermes.ps1"}}}), encoding="utf-8")
    proof = tmp_path / "proof"
    command = (
        "$ErrorActionPreference = 'Stop'; "
        f"& '{SCRIPT}' -OldInstallLocation '{package}' "
        f"-Stamp (Get-Content -Raw -LiteralPath '{stamp}' | ConvertFrom-Json) -ProofDir '{proof}'"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", command],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False,
    )
    calls = tmp_path / "calls.txt"
    report = json.loads((proof / "old-gateway.json").read_text(encoding="utf-8-sig"))
    return result, (calls.read_text(encoding="utf-8").splitlines() if calls.exists() else []), report


def test_old_without_the_drain_has_its_gateway_stopped_by_its_own_cli(tmp_path):
    result, calls, report = _run(tmp_path, _package(tmp_path, has_drain=False))

    assert result.returncode == 0, result.stdout + result.stderr
    assert calls == ["gateway stop"]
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
    assert calls == ["gateway stop"]
    assert report["stopped"] is False and report["exitCode"] == 3
