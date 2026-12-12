"""The canonical shell must run tests and propagate a failing test's status."""
from pathlib import Path
import os
import shutil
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


@pytest.mark.platforms("posix")
def test_posix_temp_vars_do_not_defeat_the_tmpfs_scratch_arm(tmp_path):
    """Hermes gateway/worker shells export TEMP/TMP to a root-disk scratch dir.
    CPython's tempfile.gettempdir() consults TMPDIR, TEMP, TMP in that order and the
    runner's `env -i` strips TMPDIR, so forwarding the pair through the Windows
    passthrough on POSIX hijacked temp resolution onto the root disk and silently
    defeated scripts/suite_scratch.py's tmpfs arm (t_37713c97: GB-class scratch churn
    on the root disk, plus launch refusals below the disk floor that wrapper scripts
    misread as test failures). The pair must reach the child only on Windows-like
    hosts; on POSIX, scratch selection must resolve as if the shell never exported
    them — landing on the tmpfs whenever the host has a roomy one."""
    hijack = Path("/var/tmp") / f"hermes-temp-hijack-canary-{os.getpid()}"
    hijack.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    case = tmp_path / "test_temp_hijack_canary.py"
    case.write_text(
        "import os\n"
        "import sys\n"
        "import tempfile\n"
        "from pathlib import Path\n"
        "\n"
        f"HIJACK = {str(hijack)!r}\n"
        f"SCRIPTS = {str(root / 'scripts')!r}\n"
        "\n"
        "def test_temp_pair_does_not_reach_scratch_selection():\n"
        "    assert 'TEMP' not in os.environ, 'TEMP leaked through env -i'\n"
        "    assert 'TMP' not in os.environ, 'TMP leaked through env -i'\n"
        "    assert tempfile.gettempdir() != HIJACK\n"
        "    sys.path.insert(0, SCRIPTS)\n"
        "    try:\n"
        "        import suite_scratch\n"
        "    finally:\n"
        "        sys.path.remove(SCRIPTS)\n"
        "    chosen = suite_scratch.scratch_root()\n"
        "    assert Path(HIJACK) not in chosen.parents\n"
        "    if suite_scratch.tmpfs_scratch_ok():\n"
        "        # A roomy tmpfs exists on this host: the tmpfs arm must win.\n"
        "        assert chosen == Path(tempfile.gettempdir()) / suite_scratch.root_name()\n",
        encoding="utf-8",
    )
    try:
        result = subprocess.run(
            ["bash", str(root / "scripts/run_tests.sh"), "-j", "1", str(case)],
            cwd=tmp_path, capture_output=True, text=True, timeout=180,
            # The Hermes worker-shell shape: TEMP/TMP exported to a disk-backed
            # dir — exactly what POSIX scratch selection must ignore.
            env={**os.environ, "HERMES_PYTHON": sys.executable, "HERMES_TEST_FILE_RETRIES": "0",
                 "TEMP": str(hijack), "TMP": str(hijack)},
            check=False,
        )
    finally:
        shutil.rmtree(hijack, ignore_errors=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.platforms("posix")
def test_shell_runner_forwards_the_scratch_operator_knobs(tmp_path):
    """scripts/suite_scratch.py documents HERMES_TEST_SCRATCH_ROOT / _POLICY /
    _MIN_FREE_MB as host-operator overrides; the runner's `env -i` allowlist omitted
    them, so the documented override was a silent no-op through the sanctioned
    entrypoint (t_37713c97)."""
    knobs = {"HERMES_TEST_SCRATCH_ROOT": str(tmp_path / "scratch"),
             "HERMES_TEST_SCRATCH_POLICY": "disk",
             "HERMES_TEST_SCRATCH_MIN_FREE_MB": "1"}
    case = tmp_path / "test_scratch_knobs_canary.py"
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
