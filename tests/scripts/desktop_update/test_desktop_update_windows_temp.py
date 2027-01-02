"""The Windows Desktop hand-off survives a TEMP it cannot write to.

Regression for #173062: Add-Type compiles the hand-off's Win32 helpers through csc,
which writes its sources to TMP/TEMP. A TEMP the user cannot write to failed that
compile and aborted every Desktop update.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


pytestmark = pytest.mark.platforms("windows")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
WINDOWS_UPDATE_PS1 = REPO_ROOT / "scripts" / "desktop-update" / "windows.ps1"
EVERYONE = "*S-1-1-0"


@pytest.fixture
def unwritable_dir(tmp_path: Path):
    """A directory nobody may write to; the deny ACE is lifted again for cleanup."""
    made: list[Path] = []

    def make(path: Path) -> Path:
        path.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["icacls", str(path), "/deny", f"{EVERYONE}:(OI)(CI)(W,AD,WD)"],
            capture_output=True, check=True, timeout=30,
        )
        made.append(path)
        with pytest.raises(PermissionError):
            (path / "probe.txt").write_text("x", encoding="utf-8")
        return path

    yield make
    for path in made:
        subprocess.run(
            ["icacls", str(path), "/remove:d", EVERYONE],
            capture_output=True, timeout=30, check=False,
        )


def _run_self_test(
    tmp_path: Path, temp_dir: Path
) -> subprocess.CompletedProcess[str]:
    powershell = shutil.which("powershell.exe")
    assert powershell, "Windows updater tests require Windows PowerShell."
    install_root = tmp_path / "checkout"
    install_root.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["HERMES_HOME"] = str(tmp_path / "home")
    env["TEMP"] = str(temp_dir)
    env["TMP"] = str(temp_dir)
    return subprocess.run(
        [
            powershell, "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(WINDOWS_UPDATE_PS1), "-InstallRoot", str(install_root),
            "-SelfTestWorkingDirectory", "-NoUi",
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
        check=False,
    )


def test_handoff_runs_from_hermes_scratch_when_temp_is_not_writable(
    tmp_path: Path, unwritable_dir
) -> None:
    result = _run_self_test(tmp_path, unwritable_dir(tmp_path / "locked-temp"))

    assert result.returncode == 0, result.stdout
    assert "WORKING-DIRECTORY SELF-TEST: PASS" in result.stdout
    assert str(tmp_path / "home" / "cache" / "scratch") in result.stdout


def test_handoff_names_the_fix_when_no_temp_is_writable(
    tmp_path: Path, unwritable_dir
) -> None:
    unwritable_dir(tmp_path / "home" / "cache" / "scratch")

    result = _run_self_test(tmp_path, unwritable_dir(tmp_path / "locked-temp"))

    assert result.returncode == 3, result.stdout
    # The relaunched Desktop shows the user this message.
    report = json.loads((tmp_path / "home" / ".hermes-update-result.json").read_text(encoding="utf-8"))
    assert report["ok"] is False
    assert "Point the TEMP and TMP user environment variables at a writable directory" in report["message"]
