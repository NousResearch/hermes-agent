"""The background-service choice Hermes-Setup passes to install.sh and install.ps1.

install.sh: sources the installer with ``--manifest`` (definitions only) and runs one stage against
a fake ``hermes`` that records its argv. install.ps1: runs ``-Stage gateway`` against a fake
installation launcher whose runtime command records its argv.
"""
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
INSTALL_SH = REPO_ROOT / "scripts" / "install.sh"
INSTALL_PS1 = REPO_ROOT / "scripts" / "install.ps1"
INSTALL = "gateway install --if-missing --start-on-login --no-start-now"
STATUS = "gateway service-status --json"


def _run_stage(tmp_path: Path, stage: str, *flags: str, hermes_exit: int = 0,
               enabled: bool = True) -> tuple[subprocess.CompletedProcess, list]:
    install = tmp_path / "install"
    bin_dir = install / ".hermes" / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "argv.log"
    fake = bin_dir / "hermes"
    status = json.dumps({"enabled": enabled}, separators=(",", ":"))
    fake.write_text(f'#!/bin/sh\necho "$*" >> {shlex.quote(str(log))}\n'
                    f'case "$*" in "{STATUS}") echo {shlex.quote(status)}; exit 0 ;; esac\n'
                    f'exit {hermes_exit}\n', encoding="utf-8")
    fake.chmod(0o700)
    args = " ".join(shlex.quote(f) for f in (*flags, "--json", "--manifest"))
    script = f"source {shlex.quote(INSTALL_SH.as_posix())} {args} >/dev/null\nrun_stage {stage}\n"
    env = dict(os.environ, HOME=tmp_path.as_posix(), HERMES_HOME=(tmp_path / "home").as_posix(),
               HERMES_INSTALL_DIR=install.as_posix())
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True,
                            timeout=60, check=False, stdin=subprocess.DEVNULL)
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return result, calls


def _frame(result: subprocess.CompletedProcess) -> dict:
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.mark.platforms("posix")
def test_plain_non_interactive_never_installs(tmp_path):
    result, calls = _run_stage(tmp_path, "gateway", "--non-interactive")
    assert result.returncode == 0, result.stderr
    assert calls == []


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("flag", ["--install-gateway-service", "-InstallGatewayService"])
def test_opt_in_installs_best_effort_even_non_interactive(tmp_path, flag):
    result, calls = _run_stage(tmp_path, "gateway", "--non-interactive", flag)
    assert result.returncode == 0, result.stderr
    assert calls == [INSTALL, STATUS]
    assert _frame(result) == {"ok": True, "stage": "gateway", "skipped": False}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("hermes_exit, enabled", [(1, True), (0, False)])
def test_opt_in_that_leaves_login_start_off_says_so_without_failing(tmp_path, hermes_exit, enabled):
    """A failed install, or one that exits 0 on a host with no login service, still finishes the
    install, but the gateway frame's reason tells Hermes-Setup that login start is not on."""
    result, calls = _run_stage(tmp_path, "gateway", "--non-interactive", "--install-gateway-service",
                               hermes_exit=hermes_exit, enabled=enabled)
    assert result.returncode == 0, result.stderr
    assert calls == ([INSTALL] if hermes_exit else [INSTALL, STATUS])
    assert "hermes gateway install" in result.stdout
    assert _frame(result) == {"ok": True, "stage": "gateway", "skipped": False,
                              "reason": "gateway service not enabled"}


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("flag", ["--no-gateway-service", "-NoGatewayService"])
def test_opt_out_records_decline(tmp_path, flag):
    result, calls = _run_stage(tmp_path, "gateway", "--non-interactive", flag)
    assert result.returncode == 0, result.stderr
    assert calls == ["gateway install --decline"]


@pytest.mark.platforms("posix")
def test_opt_out_is_saved_before_interactive_setup_runs(tmp_path):
    """Setup asks the service question unless a choice is saved, so the opt-out must be saved by
    the setup stage, before ``hermes setup`` (here skipped: the test has no terminal)."""
    result, calls = _run_stage(tmp_path, "setup", "--no-gateway-service")
    assert result.returncode == 0, result.stderr
    assert calls == ["gateway install --decline"]


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("flag, enabled, expected, reason", [
    ("-InstallGatewayService", True, [INSTALL, STATUS], None),
    ("-InstallGatewayService", False, [INSTALL, STATUS], "gateway service not enabled"),
    ("-NoGatewayService", True, ["gateway install --decline"], None),
])
def test_install_ps1_gateway_stage_runs_the_service_choice(tmp_path, pinned_git_store, flag, enabled,
                                                           expected, reason):
    powershell = shutil.which("powershell")
    assert powershell
    install = tmp_path / "install"
    (install / ".hermes" / "bin").mkdir(parents=True)
    helpers = install / "scripts" / "desktop-update"
    helpers.mkdir(parents=True)
    shutil.copy(REPO_ROOT / "scripts" / "desktop-update" / "runtime.ps1", helpers / "runtime.ps1")
    log = tmp_path / "argv.log"
    fake = tmp_path / "fake_hermes.py"
    fake.write_text(
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        f"with open({str(log)!r}, 'a', encoding='utf-8') as stream: stream.write(' '.join(args) + '\\n')\n"
        f"if args[:2] == ['gateway', 'service-status']: print(json.dumps({{'enabled': {enabled!r}}}))\n",
        encoding="utf-8")
    # The launcher's only job here: answer the runtime-command probe with the fake.
    (install / ".hermes" / "bin" / "hermes.cmd").write_text(
        "@echo off\r\necho " + json.dumps([sys.executable, str(fake)]) + "\r\n", encoding="utf-8")
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
         "-File", str(INSTALL_PS1), "-Stage", "gateway", "-Json", "-NonInteractive", flag,
         "-HermesHome", str(tmp_path / "home"), "-InstallDir", str(install)],
        env=dict(os.environ, HERMES_RUNTIME_DIR=str(pinned_git_store)),
        capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stderr + result.stdout
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    assert calls == expected
    frame = json.loads(result.stdout.strip().splitlines()[-1])
    assert (frame["ok"], frame["stage"], frame["skipped"], frame.get("reason")) == (True, "gateway", False, reason)
