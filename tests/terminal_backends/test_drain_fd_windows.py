"""Windows stdout drain: bounded when a grandchild keeps the pipe's write handle open.

``select()`` cannot poll pipe fds on Windows, so the drain used a blocking
``os.read`` loop that waited for true EOF — a backgrounded grandchild that
inherited the write end kept the terminal tool hung for its whole lifetime.
The ``PeekNamedPipe`` drain mirrors the POSIX ``select`` loop's post-exit bound.
"""

import codecs
import os
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from terminal_backends import environment_output
from terminal_backends.environment_output import _BoundedOutputCollector, _drain_fd_windows


@pytest.mark.platforms("windows")
def test_drain_fd_windows_returns_promptly_when_writer_remains_open():
    """Data already in the pipe is captured; the drain stops shortly after the
    process reports exit even though the write end is still open."""
    r, w = os.pipe()
    try:
        os.write(w, b"hello from child process\n")
        proc = MagicMock()
        proc.poll.return_value = 0  # bash exited; ``w`` (the grandchild's copy) is still open

        output = _BoundedOutputCollector(1000)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")

        t0 = time.monotonic()
        _drain_fd_windows(proc, r, output, decoder)
        elapsed = time.monotonic() - t0

        assert "hello from child process" in output.render()
        assert elapsed < 2.0, f"drain hung for {elapsed:.2f}s instead of bounding after exit"
    finally:
        os.close(r)
        os.close(w)


@pytest.mark.platforms("windows")
def test_local_environment_returns_while_background_grandchild_holds_pipe(tmp_path):
    """End-to-end on Git Bash: ``execute()`` returns promptly with the marker while a
    backgrounded grandchild still holds the stdout pipe (issues #105865 / #67362)."""
    from terminal_backends.local import LocalEnvironment

    env = LocalEnvironment(cwd=str(tmp_path))
    try:
        marker = "windows_drain_e2e_marker"
        cmd = f'python -c "import time; time.sleep(30)" & echo {marker}'
        t0 = time.monotonic()
        result = env.execute(cmd, timeout=15)
        elapsed = time.monotonic() - t0

        assert elapsed < 10.0, f"LocalEnvironment.execute hung for {elapsed:.2f}s on Windows"
        assert result["returncode"] == 0
        assert marker in result["output"]
    finally:
        env.cleanup()


@pytest.mark.platforms("windows")
@pytest.mark.parametrize(("writes", "exit_after", "expected"), [
    pytest.param([], 2, [100, 100, 100, 100], id="quiet_command-guard"),
    pytest.param([0], None, [5, 10, 20, 40, 80, 100, 100], id="quiet_after_output"),
    pytest.param([0, 3, 4], None, [5, 10, 20, 5, 5, 10, 20, 40], id="more_output"),
    pytest.param([0, 3], 2, [5, 10, 90, 100, 100], id="output_then_exit"),
    pytest.param([0], 2, [5, 10, 90, 100, 100], id="output_then_quiet_exit"),
    pytest.param([0], 0, [100, 100], id="exit_right_after_output"),
    pytest.param([0, 2], 0, [100, 100, 100, 100], id="child_prints_after_exit"),
    pytest.param([3], 2, [100, 100, 100, 100, 100], id="child_prints_after_quiet_exit-guard"),
])
def test_pauses_after_an_empty_look(monkeypatch, writes, exit_after, expected):
    """The reader's waits in ms. ``w`` stays open, as when a background child holds the pipe.

    *writes* and *exit_after* count the waits before output arrives or the command exits. A command still
    printing is looked at again within milliseconds. After the exit a short last pause is completed to
    100 ms, once, and the last looks are 100 ms apart as before. Only then is the pipe reported as held.
    """
    pauses, stop = [], threading.Event()
    r, w = os.pipe()

    def _pause(seconds):
        pauses.append(round(seconds * 1000))
        if len(pauses) in writes:
            os.write(w, b"x")
        if len(pauses) >= (len(expected) if exit_after is None else 20):
            stop.set()

    if 0 in writes:
        os.write(w, b"x")
    proc = SimpleNamespace(poll=lambda: 0 if exit_after is not None and len(pauses) >= exit_after else None)
    monkeypatch.setattr(environment_output, "time", SimpleNamespace(sleep=_pause))
    output = _BoundedOutputCollector(1000)
    try:
        _drain_fd_windows(proc, r, output, codecs.getincrementaldecoder("utf-8")("replace"), stop)
        assert (pauses, output.render()) == (expected, "x" * len(writes))
        assert output.pipe_held is (exit_after is not None)
    finally:
        os.close(r)
        os.close(w)
