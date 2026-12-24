"""A process a command leaves running (``server &``) keeps a working stdout (#175821)."""

import threading

import pytest

import terminal_backends.process_registry as pr
from terminal_backends import leftover_pipe
from terminal_backends.local import LocalEnvironment
from tests.waiting import wait_until

pytestmark = pytest.mark.platforms("linux", "macos")


@pytest.fixture
def leave_running(tmp_path, monkeypatch):
    """Run ``<body> &`` as a finished background command; returns its session."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    registry, sessions = pr.ProcessRegistry(), []

    def start(body: str) -> pr.ProcessSession:
        session = registry.spawn_local(f"({body}) & echo started", cwd=str(tmp_path))
        sessions.append(session)
        assert session._completion_event.wait(30), "the leftover process held back the completion"
        assert session.exit_code == 0 and "started" in session.output_buffer
        return session

    yield start
    (tmp_path / "go").touch()  # ends every leftover loop
    for session in sessions:
        wait_until(lambda: session.process.stdout.closed, timeout=30, what="the leftover's pipe is released")


@pytest.mark.parametrize("mode", ["background", "foreground"])
def test_leftover_process_still_writes_after_the_command_returned(leave_running, tmp_path, mode):
    # More than a pipe buffer, so an open pipe nobody reads fails too.
    body = "while [ ! -e go ]; do sleep 0.1; done; head -c 300000 /dev/zero && echo ok > survived"
    if mode == "background":
        leave_running(body)
    else:
        env = LocalEnvironment(cwd=str(tmp_path))
        assert env.execute(f"({body}) & echo started")["output"].strip() == "started"
    (tmp_path / "go").touch()
    wait_until(lambda: (tmp_path / "survived").exists(), timeout=30, what="the leftover's write succeeds")


def test_drained_pipes_are_capped_and_the_slot_returns(leave_running, tmp_path, monkeypatch):
    monkeypatch.setattr(leftover_pipe, "_slots", threading.BoundedSemaphore(1))
    held = "while [ ! -e go ]; do sleep 0.1; done"
    first, over_cap = leave_running(held), leave_running(held)
    assert not first.process.stdout.closed
    assert over_cap.process.stdout.closed
    (tmp_path / "go").touch()
    wait_until(lambda: first.process.stdout.closed, timeout=30, what="the first leftover releases its pipe")
    (tmp_path / "go").unlink()
    assert not leave_running(held).process.stdout.closed
