"""The detached restart watcher's ``wait_for_exit`` flag, executed for real.

The Windows post-update relaunch arms the watcher without the wait once the paused gateway's identity
is proven gone: on Windows the watcher cannot read a start time, so its wait is on PID existence
alone, and a bystander that inherited the PID held the relaunch for the whole 120 s deadline. The
default path must still hold while the old PID lives (a busy gateway's work is never respawned
over), so both flags are driven against a live old process: the same rendered program, only the
flag differing.
"""

import subprocess
import sys

import pytest

from hermes_cli.gateway_restart_watcher import watcher_source
from tests.waiting import wait_until


def _run_watcher(tmp_path, old_pid, wait_for_exit, timeout):
    """Run the rendered watcher to completion (returns its marker) or raise ``TimeoutExpired``."""
    marker = tmp_path / f"respawned-{wait_for_exit}"
    source = watcher_source(old_pid, respawn_cwd=str(tmp_path), respawn_env_overlay={},
                            timeout_s=30, project_root=str(tmp_path), wait_for_exit=wait_for_exit)
    compile(source, "<watcher>", "exec")
    argv = [sys.executable, "-c", source, str(old_pid), sys.executable, "-c",
            f"from pathlib import Path; Path({str(marker)!r}).touch()"]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    assert result.returncode == 0, result.stderr
    wait_until(marker.exists, timeout=15, what="watcher respawned the gateway command")
    return marker


@pytest.fixture
def old_gateway():
    """A live stand-in for the gateway being replaced: runs until killed."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    try:
        yield proc
    finally:
        proc.kill()
        proc.wait(timeout=30)


@pytest.mark.platforms("any")
def test_watcher_without_the_wait_respawns_while_the_old_pid_is_still_alive(tmp_path, old_gateway):
    marker = _run_watcher(tmp_path, old_gateway.pid, wait_for_exit=False, timeout=15)
    assert marker.exists()
    assert old_gateway.poll() is None, "the bypass was tested against a dead old pid"


@pytest.mark.platforms("any")
def test_watcher_with_the_wait_holds_while_the_old_pid_is_still_alive(tmp_path, old_gateway):
    with pytest.raises(subprocess.TimeoutExpired):
        _run_watcher(tmp_path, old_gateway.pid, wait_for_exit=True, timeout=3)
    assert old_gateway.poll() is None
    assert not (tmp_path / "respawned-True").exists(), "the watcher respawned over the live old gateway"


@pytest.mark.platforms("any")
def test_the_flag_is_a_python_literal_not_json(tmp_path):
    """json's ``true``/``false`` are no Python names: the rendered program must compile for both values."""
    for flag in (True, False):
        source = watcher_source(1, respawn_cwd="", respawn_env_overlay={}, timeout_s=30,
                                project_root=str(tmp_path), wait_for_exit=flag)
        assert f"if {flag}:" in source
