"""install.sh's gateway stage: the background-service choice Hermes-Setup passes.

Sources the installer with ``--manifest`` (definitions only) and runs ``run_stage gateway``
against a fake ``hermes`` that only records its argv.
"""
import os
from pathlib import Path
import shlex
import subprocess

import pytest

pytestmark = pytest.mark.platforms("posix")
INSTALL_SH = Path(__file__).resolve().parents[2] / "scripts" / "install.sh"
INSTALL_PS1 = Path(__file__).resolve().parents[2] / "scripts" / "install.ps1"


def _run_gateway_stage(tmp_path: Path, *flags: str, hermes_exit: int = 0) -> tuple[subprocess.CompletedProcess, list]:
    install = tmp_path / "install"
    bin_dir = install / ".hermes" / "bin"
    bin_dir.mkdir(parents=True)
    log = tmp_path / "argv.log"
    fake = bin_dir / "hermes"
    fake.write_text(f'#!/bin/sh\necho "$*" >> {shlex.quote(str(log))}\nexit {hermes_exit}\n', encoding="utf-8")
    fake.chmod(0o700)
    args = " ".join(shlex.quote(f) for f in (*flags, "--manifest"))
    script = f"source {shlex.quote(INSTALL_SH.as_posix())} {args} >/dev/null\nrun_stage gateway\n"
    env = dict(os.environ, HOME=tmp_path.as_posix(), HERMES_HOME=(tmp_path / "home").as_posix(),
               HERMES_INSTALL_DIR=install.as_posix())
    result = subprocess.run(["bash", "-c", script], env=env, capture_output=True, text=True,
                            timeout=60, check=False, stdin=subprocess.DEVNULL)
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return result, calls


def test_plain_non_interactive_never_installs(tmp_path):
    result, calls = _run_gateway_stage(tmp_path, "--non-interactive")
    assert result.returncode == 0, result.stderr
    assert calls == []


@pytest.mark.parametrize("flag", ["--install-gateway-service", "-InstallGatewayService"])
def test_opt_in_installs_best_effort_even_non_interactive(tmp_path, flag):
    result, calls = _run_gateway_stage(tmp_path, "--non-interactive", flag)
    assert result.returncode == 0, result.stderr
    assert calls == ["gateway install --if-missing --start-on-login --no-start-now"]


def test_opt_in_failure_never_fails_the_install(tmp_path):
    result, calls = _run_gateway_stage(tmp_path, "--non-interactive", "--install-gateway-service", hermes_exit=1)
    assert result.returncode == 0, result.stderr
    assert calls == ["gateway install --if-missing --start-on-login --no-start-now"]
    assert "hermes gateway install" in result.stdout


@pytest.mark.parametrize("flag", ["--no-gateway-service", "-NoGatewayService"])
def test_opt_out_records_decline(tmp_path, flag):
    result, calls = _run_gateway_stage(tmp_path, "--non-interactive", flag)
    assert result.returncode == 0, result.stderr
    assert calls == ["gateway install --decline"]


def test_install_ps1_mirrors_the_flags():
    text = INSTALL_PS1.read_text(encoding="utf-8-sig")
    assert "[switch]$InstallGatewayService" in text and "[switch]$NoGatewayService" in text
    assert "@('gateway', 'install', '--if-missing', '--start-on-login', '--no-start-now')" in text
    assert "@('gateway', 'install', '--decline')" in text
