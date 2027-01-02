"""Bootstrap contract for an unmanaged macOS gateway's one-off osascript job.

Local Network Privacy attributes a process to its responsible app; a gateway left running after the
app that started it quits becomes responsible for itself and macOS refuses its LAN connects (a model
server on another machine answers ``No route to host``). A launchd-spawned osascript stays the
responsible code for the job's whole life (#71206).
"""
from __future__ import annotations

import json
import os
import plistlib
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_cli import gateway_launchd_runtime as launchd_runtime
from hermes_cli.gateway_launchd_runtime import GatewayJob, start_gateway_job


@pytest.mark.platforms("macos")
def test_gateway_job_bootstrap_contract_and_effective_child_environment(tmp_path, monkeypatch):
    """Fake launchctl and run the captured wrapper directly; no host job or launchd ancestry."""
    child = (
        "import json, os; "
        "print(json.dumps({'xpc': os.getenv('XPC_SERVICE_NAME'), 'marker': os.getenv('PROBE_MARKER')}))"
    )
    command = [sys.executable, "-I", "-c", child]
    env = {"PROBE_MARKER": "env-carried", "XPC_SERVICE_NAME": "caller-service"}
    log_path = tmp_path / "gateway stdio.log"
    domain = f"gui/{os.getuid()}"
    captured = {}
    calls = []
    states = iter(["\tpid = 1234\n", "\tlast exit code = 0\n"])

    def run(argv, **kwargs):
        calls.append(argv)
        if argv == ["launchctl", "list"]:
            stdout = "PID\tStatus\tLabel\n"
        elif argv[:2] == ["launchctl", "bootstrap"]:
            assert len(argv) == 4
            assert argv[2] == domain
            plist_path = Path(argv[3])
            assert plist_path.parent == tmp_path
            assert plist_path.stat().st_mode & 0o777 == 0o600
            captured["path"] = plist_path
            captured["definition"] = plistlib.loads(plist_path.read_bytes())
            stdout = ""
        elif argv == ["launchctl", "print", f"{domain}/{captured['definition']['Label']}"]:
            stdout = next(states)
        elif argv == ["pgrep", "-P", "1234"]:
            stdout = "5678\n"
        else:
            raise AssertionError(f"unexpected process invocation: {argv}")
        return subprocess.CompletedProcess(argv, 0, stdout, "")

    with monkeypatch.context() as controller:
        controller.setattr(launchd_runtime.subprocess, "run", run)
        job = start_gateway_job(command, env=env, cwd=tmp_path, log_path=log_path)
        assert job is not None
        assert job.poll() is None
        assert job.pid == 5678  # Report the gateway child, not osascript's PID.
        job._checked = 0.0
        assert job.poll() == 0
        assert job.poll() == 0  # The exit stays cached without another launchctl query.
    definition = captured["definition"]
    assert definition["Label"].startswith("com.nousresearch.hermes.runtime.")
    assert job.target == f"{domain}/{definition['Label']}"
    assert definition["WorkingDirectory"] == str(tmp_path)
    assert definition["EnvironmentVariables"] == env
    assert definition["RunAtLoad"] is True
    assert not definition.get("KeepAlive")
    assert definition["ProgramArguments"][0] == "/usr/bin/osascript"
    assert not captured["path"].exists(), "the plist holding the launch env must not stay on disk"
    assert calls == [
        ["launchctl", "list"],
        ["launchctl", "bootstrap", domain, str(captured["path"])],
        ["launchctl", "print", job.target],
        ["pgrep", "-P", "1234"],
        ["launchctl", "print", job.target],
    ]

    # /restart must see an unsupervised child even when the caller supplied a service name.
    subprocess.run(
        definition["ProgramArguments"], env=definition["EnvironmentVariables"],
        cwd=definition["WorkingDirectory"], stdin=subprocess.DEVNULL, check=True, timeout=10,
    )
    assert json.loads(log_path.read_text(encoding="utf-8")) == {"xpc": "0", "marker": "env-carried"}


def test_a_job_keeps_reporting_its_exit_past_the_spawn_deadline_once_the_ensure_moves_it(monkeypatch):
    """A slow start the ensure keeps waiting on must still surface the job's exit (runtime_exited)."""
    import time
    calls = []

    def launchctl(*args, timeout):
        calls.append(timeout)
        return None if timeout <= 0 else subprocess.CompletedProcess(args, 0, "\tlast exit code = 1\n", "")
    monkeypatch.setattr(launchd_runtime, "_launchctl", launchctl)
    job = GatewayJob("gui/501/probe", deadline=time.monotonic() - 1)
    assert job.poll() is None
    job.extend_deadline(time.monotonic() + 60)
    job._checked = 0.0
    assert job.poll() == 1
