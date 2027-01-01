"""Gateway fault logging with missing stderr (#71671) or a hidden Windows console (#174433)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest


_REPO = Path(__file__).resolve().parents[2]
_INSTALL = """
import sys
from types import SimpleNamespace
sys.path.insert(0, sys.argv[2])
from gateway.run_startup import GatewayStartupMixin
runner = object.__new__(GatewayStartupMixin)
runner.config = SimpleNamespace(log_dir=sys.argv[1])
runner._start_install_faulthandler()
"""


@pytest.mark.platforms("windows")
@pytest.mark.parametrize("detached, blocked", [(True, False), (False, False), (True, True)])
def test_windows_fatal_trace_destination(tmp_path, detached, blocked):
    """A detached gateway can lose valid stderr with its hidden console (#174433)."""
    logs = tmp_path / "logs"
    if blocked:
        logs.write_text("not a directory", encoding="utf-8")
    # Exercise the installed handler in a child. CPython's test helper suppresses Windows error dialogs.
    script = _INSTALL + "import faulthandler\nfaulthandler._sigabrt()\n"
    result = subprocess.run(
        [sys.executable, "-c", script, str(logs), str(_REPO)],
        env={**os.environ, "HERMES_GATEWAY_DETACHED": "1" if detached else "0"},
        capture_output=True, timeout=60, check=False,
    )
    assert result.returncode == 3, result.stderr
    marker = b"Fatal Python error: Aborted"
    log = logs / "gateway_faulthandler.log"
    if detached and not blocked:
        assert log.is_file() and marker in log.read_bytes(), "Missing detached gateway fault trace"
        assert marker not in result.stderr
    else:
        assert marker in result.stderr


_SIGUSR2_CHILD = _INSTALL + """
import time
print("ready", flush=True)
time.sleep(30)
"""


@pytest.mark.platforms("posix")
def test_sigusr2_stack_dump_leaves_the_gateway_running(tmp_path):
    """#110437 — SIGUSR2 must dump stacks to the log and return; chaining to the
    signal's default disposition (terminate) killed the process being inspected."""
    child = subprocess.Popen(
        [sys.executable, "-c", _SIGUSR2_CHILD, str(tmp_path), str(_REPO)],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        child.send_signal(signal.SIGUSR2)
        time.sleep(0.5)
        assert child.poll() is None, f"gateway died on SIGUSR2 (rc={child.returncode})"
    finally:
        child.kill()
        child.wait()
    dump = (tmp_path / "gateway_faulthandler.log").read_text(encoding="utf-8")
    assert "Thread 0x" in dump or "Current thread" in dump
