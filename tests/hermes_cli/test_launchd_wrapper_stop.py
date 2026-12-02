"""A launchd stop or restart takes the gateway down with its osascript wrapper.

Regression for #162613: launchd signals only the job's own PID, the osascript Local Network wrapper
(``gateway_launchd.launchd_program_arguments``), and counts the job stopped once that PID exits. A
wrapper that died on SIGTERM, or was SIGKILLed past ``ExitTimeOut``, left the gateway reparented to
launchd beside the job's next instance; restarts piled them up until the machine ran out of memory.
"""

import os
import signal
import subprocess
import sys

import pytest

from hermes_cli.gateway_launchd import launchd_program_arguments
from tests.waiting import wait_until


@pytest.mark.platforms("macos")
def test_wrapper_relays_sigterm_and_outlives_the_draining_gateway(tmp_path):
    started, terminated, release = tmp_path / "started", tmp_path / "terminated", tmp_path / "release"
    gateway = [sys.executable, "-c", (
        "import pathlib, signal, sys, time\n"
        f"terminated, release = pathlib.Path({str(terminated)!r}), pathlib.Path({str(release)!r})\n"
        "signal.signal(signal.SIGTERM, lambda *_: terminated.touch())\n"
        f"pathlib.Path({str(started)!r}).touch()\n"
        "while not release.exists():\n    time.sleep(0.05)\n"
        "sys.exit(42 if terminated.exists() else 1)\n"
    )]
    # A fresh session makes the wrapper its own group leader, as launchd does.
    wrapper = subprocess.Popen(
        launchd_program_arguments(gateway, tmp_path / "stdout.log", tmp_path / "stderr.log"),
        start_new_session=True,
    )
    try:
        wait_until(started.exists, what="gateway started")
        os.kill(wrapper.pid, signal.SIGTERM)  # launchctl bootout / kickstart -k
        wait_until(terminated.exists, what="SIGTERM relayed to the gateway")
        assert wrapper.poll() is None  # launchd still tracks the job while the gateway drains
        release.touch()
        assert wrapper.wait(timeout=10) == 42
    finally:
        release.touch()
        if wrapper.poll() is None:
            os.killpg(wrapper.pid, signal.SIGKILL)
            wrapper.wait()


@pytest.mark.platforms("macos")
def test_gateway_dies_with_a_wrapper_killed_past_exit_timeout(tmp_path):
    started = tmp_path / "started"
    gateway = [sys.executable, "-c", (
        "import os, pathlib, signal, time\n"
        "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
        f"pathlib.Path({str(started)!r}).write_text(str(os.getpid()))\n"
        "while True:\n    time.sleep(1)\n"
    ), "--external-supervisor"]
    command = [sys.executable, "-m", "hermes_cli.stderr_timestamp", "--error-log", str(tmp_path / "stderr.log"),
               "--", *gateway]
    wrapper = subprocess.Popen(
        launchd_program_arguments(command, tmp_path / "stdout.log", tmp_path / "stderr.log"),
        start_new_session=True,
    )

    def gateway_exited() -> bool:
        try:
            os.kill(int(started.read_text()), 0)
        except ProcessLookupError:
            return True
        return False

    try:
        wait_until(lambda: started.exists() and started.read_text(), what="gateway started")
        wrapper.kill()  # launchd's SIGKILL once ExitTimeOut has passed
        wrapper.wait()
        wait_until(gateway_exited, what="gateway killed with its wrapper")
    finally:
        try:
            os.killpg(wrapper.pid, signal.SIGKILL)  # the group outlives the wrapper on a red run
        except ProcessLookupError:
            pass
