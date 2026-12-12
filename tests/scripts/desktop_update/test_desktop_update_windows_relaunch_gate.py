"""Windows relaunch skew gate on the real ``windows.ps1`` hand-off script.

Parity with ``scripts/desktop-update/posix.sh::linux_gate`` (regression for #151379):
``hermes update`` only rebuilds ``<InstallRoot>\\apps\\desktop\\release\\win*-unpacked\\``.
When ``-RelaunchExe`` points outside that tree (e.g. a legacy NSIS/MSI install under
``%LOCALAPPDATA%\\Programs\\Hermes`` or ``%ProgramFiles%\\Hermes``, a prefix-collision
sibling like ``win-unpacked-evil``, or a ``..`` traversal escaping ``win-unpacked``),
``windows.ps1`` must record a manual ``relaunch: skew:`` follow-up, avoid a duplicate
``verify`` warning, never emit plain ``Update complete.``, and refuse to silently
relaunch the stale executable.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess

import pytest

from tests.installation_launcher_fixture import publish_fixture_launcher
from tests.scripts.desktop_update.windows_handoff_support import POWERSHELL

pytestmark = pytest.mark.platforms("windows")

ROOT = Path(__file__).resolve().parent.parent.parent.parent
SCRIPT = ROOT / "scripts/desktop-update/windows.ps1"

CLI = """
import sys
from pathlib import Path

def main():
    if '--version' in sys.argv:
        print('Install directory: ' + str(Path(__file__).resolve().parents[1]))
        return 0
    if '--help' in sys.argv:
        print('--keep-stash')
        return 0
    if sys.argv[1:2] == ['update']:
        print('Update complete!', flush=True)
    return 0

if __name__ == '__main__':
    sys.exit(main())
"""

# Stay alive after recording the PID so Start-DesktopRelaunch's WMI rung accepts the
# launch on its first attempt (matching RELAUNCHED_DESKTOP in test_desktop_update_windows_release_holders.py).
MARKER_DESKTOP = """
using System; using System.IO; using System.Threading;
public static class MarkerDesktop {
    public static int Main() {
        File.AppendAllText(Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "relaunched.txt"),
            System.Diagnostics.Process.GetCurrentProcess().Id + Environment.NewLine);
        Thread.Sleep(120000);
        return 0;
    }
}
"""


def _kill_launched_pids(launches: Path) -> None:
    if not launches.is_file():
        return
    for line in launches.read_text(encoding="utf-8-sig").splitlines():
        pid = line.strip()
        if pid.isdigit():
            subprocess.run(["taskkill", "/T", "/F", "/PID", pid], capture_output=True, check=False)


def _compile_marker_exe(tmp_path: Path, target: Path) -> Path:
    source = tmp_path / "marker_desktop.cs"
    if not source.exists():
        source.write_text(MARKER_DESKTOP, encoding="utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            POWERSHELL,
            "-NoProfile",
            "-Command",
            f"Add-Type -Path '{source}' -OutputAssembly '{target}' -OutputType WindowsApplication",
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )
    return target


def _run_handoff(
    tmp_path: Path,
    install: Path,
    relaunch_exe: str,
    *,
    verify_source: str,
) -> tuple[int, str, dict | None, Path]:
    publish_fixture_launcher(install, CLI)
    (install / "hermes_cli/desktop_update_verify.py").write_text(verify_source, encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    proc = subprocess.run(
        [
            POWERSHELL,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(SCRIPT),
            "-InstallRoot",
            str(install),
            "-NoUi",
            "-NoGateway",
            "-RelaunchExe",
            relaunch_exe,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=150,
        check=False,
        env={
            **os.environ,
            "HERMES_HOME": str(home),
            "HERMES_RUNTIME_DIR": str(tmp_path / "empty-store"),
            "PYTHONIOENCODING": "utf-8",
        },
    )
    result_path = home / ".hermes-update-result.json"
    result = json.loads(result_path.read_text(encoding="utf-8-sig")) if result_path.is_file() else None
    return proc.returncode, proc.stdout + proc.stderr, result, home


@pytest.mark.parametrize(
    "case",
    ["external-no-rebuilt", "external-with-rebuilt", "prefix-evil", "traversal-escape"],
)
def test_skewed_relaunch_exe_skips_relaunch_and_records_single_manual_followup(
    tmp_path: Path, case: str
) -> None:
    install = tmp_path / "checkout"
    rebuilt = install / "apps" / "desktop" / "release" / "win-unpacked" / "Hermes.exe"
    if case == "external-with-rebuilt":
        rebuilt.parent.mkdir(parents=True, exist_ok=True)
        rebuilt.write_bytes(b"MZ")

    if case in {"external-no-rebuilt", "external-with-rebuilt"}:
        stale_exe = _compile_marker_exe(tmp_path, tmp_path / "Programs" / "Hermes" / "Hermes.exe")
        relaunch_arg = str(stale_exe)
    elif case == "prefix-evil":
        stale_exe = _compile_marker_exe(
            tmp_path, install / "apps" / "desktop" / "release" / "win-unpacked-evil" / "Hermes.exe"
        )
        relaunch_arg = str(stale_exe)
    else:
        stale_exe = _compile_marker_exe(
            tmp_path, install / "apps" / "desktop" / "release" / "win-unpacked-evil" / "Hermes.exe"
        )
        (install / "apps" / "desktop" / "release" / "win-unpacked").mkdir(parents=True, exist_ok=True)
        relaunch_arg = str(
            install / "apps" / "desktop" / "release" / "win-unpacked" / ".." / "win-unpacked-evil" / "Hermes.exe"
        )

    launches = stale_exe.parent / "relaunched.txt"
    try:
        # Deliberately fail verify if it were called: skew must short-circuit verify without a duplicate warning.
        code, out, result, home = _run_handoff(
            tmp_path, install, relaunch_arg, verify_source="raise SystemExit(9)\n"
        )
        assert code == 0, out
        assert result is not None, out
        assert (result["ok"], result["exit_code"], result["manual"]) == (True, 0, True), result
        assert result["message"].startswith("Hermes was updated, but"), result
        assert result["message"] != "Update complete.", result
        assert [w.split(":")[0] for w in result["warnings"]] == ["relaunch"], result
        assert "skew:" in result["warnings"][0], result
        if case == "external-with-rebuilt":
            assert str(rebuilt) in result["message"], result
        else:
            assert "Update or reinstall" in result["message"], result
        assert not launches.exists(), "stale external Desktop must never be relaunched"
        log = (home / "logs" / "desktop-update-handoff.log").read_text(encoding="utf-8-sig")
        assert "relaunch skipped:" in log, log
    finally:
        _kill_launched_pids(launches)


@pytest.mark.parametrize("unpacked_dir", ["win-unpacked", "win-arm64-unpacked"])
def test_checkout_unpacked_relaunch_exe_passes_skew_gate_and_reaches_verify(
    tmp_path: Path, unpacked_dir: str
) -> None:
    install = tmp_path / "checkout"
    # Distinct exe name so the explorer relaunch rung cannot match another parallel test's Hermes.exe.
    relaunch = install / "apps" / "desktop" / "release" / unpacked_dir / "HermesSkewGateTest.exe"
    _compile_marker_exe(tmp_path, relaunch)
    argv_log = tmp_path / "verify-argv.json"
    verify_script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"Path({str(argv_log)!r}).write_text(json.dumps(sys.argv[1:]), encoding='utf-8')\n"
    )
    launches = relaunch.parent / "relaunched.txt"
    try:
        code, out, result, _home = _run_handoff(tmp_path, install, str(relaunch), verify_source=verify_script)
        assert code == 0, out
        assert result is not None, out
        assert (result["ok"], result["exit_code"], result["manual"]) == (True, 0, False), result
        assert result["message"] == "Update complete.", result
        assert result["warnings"] == [], result
        assert argv_log.is_file(), out
        assert json.loads(argv_log.read_text(encoding="utf-8-sig")) == ["--relaunch-exe", str(relaunch)]
        assert launches.is_file() and launches.read_text(encoding="utf-8-sig").strip(), out
    finally:
        _kill_launched_pids(launches)
