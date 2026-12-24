"""``process_manage wait`` returns as soon as the process exits, not when its window runs out.

Each command prints its own wall-clock exit stamp as its last act, so the lag is measured from
the real exit. A slow login-shell startup on a busy runner cannot hide a wait that sleeps past the
exit, and the test needs no polling sleep of its own. The bounds sit far below the 30s window: a
wait that sleeps until the window runs out, or that polls on a coarse interval, fails them.
"""

import json
import os
import shlex
import signal
import sys
import time
from contextlib import suppress

import pytest

from terminal_backends.process_registry import ProcessRegistry

# Long enough that a wait sleeping until its window runs out is unmistakable.
_WINDOW = 30
# Lag from the real exit to wait() returning. Measured locally at a few ms (about 0.6s when an
# orphaned grandchild holds the pipe); the 2s floor follows the tests/AGENTS.md rule for busy runners.
_MAX_LAG = 2.0
_STAMP = f"{shlex.quote(sys.executable)} -c 'import time; print(\"EXIT_AT\", repr(time.time()))'"


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / ".hermes"))
    return ProcessRegistry()


@pytest.fixture
def workdir(tmp_path):
    path = tmp_path / "work"
    path.mkdir()
    return str(path)


def _exit_lag(result: dict, returned_at: float) -> float:
    stamps = [ln.split()[1] for ln in result.get("output", "").splitlines() if ln.startswith("EXIT_AT ")]
    assert stamps, f"no exit stamp in the output: {result.get('output')!r}"
    return returned_at - float(stamps[-1])


def _wait_on(registry, workdir: str, command: str, wait=None) -> tuple[dict, float]:
    """Run *command* (which ends by printing its exit stamp) in the background and wait on it;
    return the result and the seconds from the process's exit to the wait returning."""
    session = registry.spawn_local(command, cwd=workdir, task_id="t-wait-prompt")
    try:
        result = (wait or registry.wait)(session.id, _WINDOW)
        returned_at = time.time()
    finally:
        registry.kill_process(session.id)
        # An orphaned grandchild outlives the session; it shares the session's process group.
        with suppress(OSError):
            os.killpg(session.pid, signal.SIGKILL)
    return result, _exit_lag(result, returned_at)


@pytest.mark.platforms("posix")
class TestWaitReturnsOnExit:
    def test_short_process_wait_returns_promptly_after_exit(self, registry, workdir):
        result, lag = _wait_on(registry, workdir, f"sleep 0.3; echo done; {_STAMP}")
        assert result["status"] == "exited"
        assert result["exit_code"] == 0
        assert "done" in result["output"]
        assert lag < _MAX_LAG, f"wait returned {lag:.2f}s after the process exited"

    def test_nonzero_exit_wakes_wait_promptly(self, registry, workdir):
        result, lag = _wait_on(registry, workdir, f"sleep 0.5; {_STAMP}; exit 3")
        assert result["status"] == "exited"
        assert result["exit_code"] == 3
        assert lag < _MAX_LAG, f"wait returned {lag:.2f}s after the process exited"

    def test_already_exited_process_returns_immediately(self, registry, workdir):
        session = registry.spawn_local("echo quick", cwd=workdir, task_id="t-wait-prompt")
        assert session._completion_event.wait(15), "the process never finished"
        started = time.monotonic()
        result = registry.wait(session.id, timeout=_WINDOW)
        assert result["status"] == "exited"
        assert time.monotonic() - started < _MAX_LAG

    def test_orphaned_grandchild_holding_the_pipe_does_not_hold_the_wait(self, registry, workdir):
        # The direct child exits at once, but a backgrounded grandchild keeps stdout open, so EOF
        # never arrives; the reader's orphaned-pipe guard must still let the wait return.
        result, lag = _wait_on(registry, workdir, f"(sleep 30 &) ; echo orphan; {_STAMP}")
        assert result["status"] == "exited"
        assert "orphan" in result["output"]
        assert lag < _MAX_LAG, f"wait returned {lag:.2f}s after the direct child exited"

    def test_process_manage_tool_wait_returns_promptly_after_exit(self, registry, workdir, monkeypatch):
        """The model-facing path (access check + wait/poll policy) adds no sleep of its own."""
        import tools.process_manage_tool as tool
        import tools.process_registry_access as access
        import tools.process_registry_wait_policy as policy

        monkeypatch.setattr(tool, "process_registry", registry)
        monkeypatch.setattr(access, "resolve_actionable", lambda sid, task_id: (True, sid))
        monkeypatch.setattr("terminal_backends.process_registry.process_registry", registry)
        monkeypatch.setattr(policy, "_enabled", lambda: True)

        def _tool_wait(sid, timeout):
            return json.loads(tool._handle_process(
                {"action": "wait", "session_id": sid, "timeout": timeout}, task_id="t-wait-prompt"))

        result, lag = _wait_on(registry, workdir, f"sleep 0.3; echo via-tool; {_STAMP}", wait=_tool_wait)
        assert result["status"] == "exited"
        assert "via-tool" in result["output"]
        assert lag < _MAX_LAG, f"process_manage wait returned {lag:.2f}s after the process exited"
