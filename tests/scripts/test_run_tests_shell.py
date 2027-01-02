"""The canonical shell must run tests and propagate a failing test's status."""
from pathlib import Path
import json
import os
import subprocess
import sys

import pytest


@pytest.mark.platforms("posix")
def test_shell_runner_executes_tests_and_propagates_failure(tmp_path):
    case = tmp_path / "test_runner_canary.py"
    marker = tmp_path / "executed"
    case.write_text(
        "from pathlib import Path\nimport os\n"
        "def test_canary():\n"
        f"    Path({str(marker)!r}).write_text('executed')\n"
        "    assert os.environ['PATHEXT'] == '.COM;.EXE;.BAT;.CMD'\n"
        "    assert os.environ['ProgramFiles(x86)'] == 'Program Files (x86)'\n"
        "    assert os.environ['COMSPEC'] == 'cmd.exe'\n"
        "    assert os.environ['SYSTEMDRIVE'] == 'C:'\n"
        "    assert False, 'runner failure propagation canary'\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["bash", str(root / "scripts/run_tests.sh"), "-j", "1", str(case)],
        cwd=tmp_path, capture_output=True, text=True, timeout=180,
        env={**os.environ, "HERMES_PYTHON": sys.executable, "HERMES_TEST_FILE_RETRIES": "0",
             # Git for Windows' bash uppercases these names; vswhere discovery and cmd.exe need them.
             "PATHEXT": ".COM;.EXE;.BAT;.CMD", "PROGRAMFILES(X86)": "Program Files (x86)",
             "COMSPEC": "cmd.exe", "SYSTEMDRIVE": "C:"},
             check=False,
    )
    assert marker.read_text(encoding="utf-8") == "executed", result.stdout + result.stderr
    assert result.returncode != 0, result.stdout + result.stderr
    assert "runner failure propagation canary" in result.stdout + result.stderr


@pytest.mark.platforms("posix")
def test_shell_runner_forwards_the_upgrade_suite_ref_knobs(tmp_path):
    """tests/e2e/core/upgrade reads its start, install and object-store refs inside the runner's
    `env -i`; a dropped one silently runs the default refs instead (#150040)."""
    knobs = {"HERMES_E2E_UPGRADE_BASE": "v0.23.0", "HERMES_E2E_N1_REF": "v0.22.7",
             "HERMES_E2E_INSTALL_REF": "0123abcd", "HERMES_E2E_GIT_OBJECTS": str(tmp_path / "objects"),
             "HERMES_E2E_KEEP_ROOT": "1"}
    case = tmp_path / "test_upgrade_knobs_canary.py"
    case.write_text(
        "import os\n"
        "def test_canary():\n"
        f"    expected = {knobs!r}\n"
        "    assert {k: os.environ.get(k) for k in expected} == expected\n",
        encoding="utf-8",
    )
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["bash", str(root / "scripts/run_tests.sh"), "-j", "1", str(case)],
        cwd=tmp_path, capture_output=True, text=True, timeout=180,
        env={**os.environ, "HERMES_PYTHON": sys.executable, "HERMES_TEST_FILE_RETRIES": "0", **knobs},
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.platforms("windows")
def test_tests_never_get_the_windows_directory_as_their_temp_dir(tmp_path):
    """Git for Windows' ``/tmp`` is a ``usertemp`` mount that the first MSYS process of a
    session resolves once, with GetTempPathW. A session begun by a process without TMP,
    TEMP and USERPROFILE maps it to the Windows directory, which the runner handed to every
    test and every native child (GetTempPath2W, Rust's ``temp_dir()``): a user cannot write
    there, an administrator litters it. A shell whose TEMP/TMP name the Windows directory
    delivers that same value without having to start a fresh MSYS session."""
    # Imported here so the POSIX canary above, the runner check the Termux lane runs,
    # keeps importing nothing beyond the stdlib and pytest.
    from tests.pm.activation_support import bash, child_env, posix

    report = tmp_path / "seen.json"
    case = tmp_path / "test_temp_probe.py"
    case.write_text(
        "import ctypes, json, os, tempfile\n"
        "def test_probe():\n"
        "    native = ctypes.create_unicode_buffer(32768)\n"
        "    ctypes.windll.kernel32.GetTempPathW(len(native), native)\n"
        "    seen = {'TEMP': os.environ.get('TEMP', ''), 'TMP': os.environ.get('TMP', ''),\n"
        "            'GetTempPathW': native.value}\n"
        "    try:\n"
        "        tempfile.TemporaryFile(dir=native.value).close()\n"
        "        seen['writable'] = True\n"
        "    except OSError:\n"
        "        seen['writable'] = False\n"
        f"    with open({str(report)!r}, 'w', encoding='utf-8') as out:\n"
        "        json.dump(seen, out)\n",
        encoding="utf-8",
    )
    env = child_env()
    env.pop("__HERMES_ACTIVATED", None)
    windows_dir = env.get("SYSTEMROOT") or env["SystemRoot"]
    env.update({"HERMES_PYTHON": sys.executable, "HERMES_TEST_FILE_RETRIES": "0",
                "TEMP": windows_dir, "TMP": windows_dir})
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [bash(), posix(root / "scripts" / "run_tests.sh"), "-j", "1", posix(case)],
        cwd=tmp_path, capture_output=True, text=True, timeout=300, env=env, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    seen = json.loads(report.read_text(encoding="utf-8"))
    windows = os.path.normcase(windows_dir.rstrip("\\"))
    for name in ("TEMP", "TMP", "GetTempPathW"):
        assert os.path.normcase(seen[name].rstrip("\\")) != windows, seen
    assert seen["writable"], seen
