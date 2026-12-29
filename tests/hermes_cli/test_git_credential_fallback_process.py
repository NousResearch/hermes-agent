"""Process contracts for Git attempts made by the gateway and CLI."""

import os
import subprocess
import sys
import time

import pytest

from hermes_cli import git_credentials
from hermes_cli._subprocess_compat import pid_exists_stdlib


@pytest.mark.platforms("any")
@pytest.mark.parametrize("check", [False, True])
def test_completed_attempt_preserves_output_and_exit_status(check):
    argv = [sys.executable, "-c", "import sys; print('out'); print('err', file=sys.stderr); sys.exit(3)"]

    def attempt():
        return git_credentials.run_git_with_credential_fallback(
            argv, "", env=dict(os.environ), capture_output=True, text=True, timeout=30, check=check)

    if check:
        with pytest.raises(subprocess.CalledProcessError) as error:
            attempt()
        result = error.value
    else:
        result = attempt()
        assert isinstance(result, subprocess.CompletedProcess)
    assert (result.returncode, result.stdout, result.stderr) == (3, "out\n", "err\n")


@pytest.mark.platforms("any")
def test_timeout_kills_pipe_holder_after_intermediate_launcher_exits(tmp_path):
    # The launcher exits before the timeout, breaking the ancestry taskkill /T needs.
    child = "import time; print('holding', flush=True); time.sleep(60)"
    launcher = (
        "import subprocess, sys; from pathlib import Path; "
        f"p = subprocess.Popen([sys.executable, '-c', {child!r}], "
        "stdout=sys.stdout, stderr=sys.stderr); "
        "Path(sys.argv[1]).write_text(str(p.pid))"
    )
    parent = (
        "import subprocess, sys, time; "
        f"subprocess.run([sys.executable, '-c', {launcher!r}, sys.argv[1]], "
        "stdout=sys.stdout, stderr=sys.stderr, check=True); "
        "print('ready', flush=True); time.sleep(60)"
    )
    pid_file = tmp_path / "child.pid"
    argv = [sys.executable, "-c", parent, str(pid_file)]
    started = time.monotonic()
    with pytest.raises(subprocess.TimeoutExpired) as error:
        git_credentials.run_git_with_credential_fallback(
            argv, "", env=dict(os.environ), capture_output=True, timeout=3)
    assert time.monotonic() - started < 30
    assert b"ready" in error.value.output
    assert b"holding" in error.value.output
    pid = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while pid_exists_stdlib(pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert not pid_exists_stdlib(pid), f"pipe holder {pid} survived timeout"


@pytest.mark.platforms("any")
def test_attempt_hides_console_window(monkeypatch):
    from hermes_cli.local_runtime import processes

    captured = {}

    def record_spawn(argv, **kwargs):
        captured.update(kwargs)
        raise FileNotFoundError

    monkeypatch.setattr(git_credentials, "windows_hide_flags", lambda: 0x08000000)
    monkeypatch.setattr(processes, "spawn_server", record_spawn)
    with pytest.raises(FileNotFoundError):
        git_credentials.run_git_with_credential_fallback(["git"], "", env={}, capture_output=True, timeout=10)
    assert captured["creationflags"] & 0x08000000
