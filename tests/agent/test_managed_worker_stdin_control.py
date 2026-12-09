"""A managed worker's control pipe never reaches a child it starts without ``stdin=`` (#152551).

The owner keeps the worker's stdin pipe open for the whole run, so a child holding a copy of it
blocks instead of seeing EOF. On Windows that child was ``git rev-parse HEAD`` from the version
probe, and the worker hung before its first model call. The worker now reads control frames from a
private duplicate and leaves NUL as its standard input; the test keeps the writer open the same way.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.platforms("any")

REPO_ROOT = Path(__file__).resolve().parents[2]

# Runs the real ``main()``; only the turn itself is replaced by a probe that starts a child the way
# ``version_info._run_git`` did on main (no ``stdin=``) and then reads one control frame.
_WORKER = textwrap.dedent("""
    import subprocess, sys
    import agent.managed_worker as mw

    def probe_turn(frame, channel, *control):
        try:
            child = subprocess.run(
                [sys.executable, "-c", "import sys; sys.stdout.write(repr(sys.stdin.read()))"],
                capture_output=True, text=True, timeout=10)
            seen = child.stdout
        except subprocess.TimeoutExpired:
            seen = "TIMEOUT"
        channel.send("probe", child=seen)
        channel.send("probe", control=mw.read_frame(control[0] if control else sys.stdin.buffer))

    mw.validate_bootstrap = lambda frame: frame
    mw.execute = probe_turn
    raise SystemExit(mw.main())
""")


def _frame(stream) -> dict:
    line = stream.readline()
    assert line, "the worker closed its channel"
    return json.loads(line)


def test_child_without_stdin_sees_nul_while_the_control_pipe_stays_open(tmp_path: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT), "HERMES_HOME": str(tmp_path / "home")}
    proc = subprocess.Popen([sys.executable, "-c", _WORKER], cwd=REPO_ROOT, env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    try:
        assert _frame(proc.stdout)["type"] == "hello"
        proc.stdin.write(b'{"type": "bootstrap"}\n')
        proc.stdin.flush()
        # Writer still open: a child holding the control pipe blocks until its timeout.
        assert _frame(proc.stdout) == {"type": "probe", "child": "''"}

        proc.stdin.write(b'{"type": "stop"}\n')
        proc.stdin.flush()
        assert _frame(proc.stdout) == {"type": "probe", "control": {"type": "stop"}}

        proc.stdin.close()
        assert proc.wait(timeout=60) == 0, proc.stderr.read().decode(errors="replace")[-3000:]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
