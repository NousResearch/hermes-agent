"""A ``hermes`` command piped into a reader that exits early must still finish successfully.

``hermes cron list | head`` is an everyday invocation (every supervisor probe does it). ``head``
closes the pipe after its lines; CPython ignores SIGPIPE on POSIX, so the next ``print()`` — or the
interpreter's shutdown flush — raises ``BrokenPipeError``. The command then exits **120** with a
traceback even though it did its work and printed what it could.

On ``origin/main`` the piped command exits 120 with ``BrokenPipeError`` in stderr. On this head
``hermes_cli.stdio.guard_stdout`` wraps stdout so the first failed write only turns the stream
quiet: the command completes, the exit status is 0, and no traceback reaches stderr.
"""
import io
import subprocess
import sys

import pytest

import hermes_cli.stdio as stdio_mod


class _ExplodingStream:
    """A stream whose reader has gone: every write and flush raises ``BrokenPipeError``."""

    def __init__(self):
        self.writes = 0
        self.flushes = 0

    def write(self, data):
        self.writes += 1
        raise BrokenPipeError(32, "Broken pipe")

    def flush(self):
        self.flushes += 1
        raise BrokenPipeError(32, "Broken pipe")


def test_a_dead_reader_turns_the_stream_quiet_instead_of_raising():
    """On ``origin/main`` a ``BrokenPipeError`` escapes from ``write``/``flush``. Head: the first
    failed write is swallowed and every later one is dropped without touching the original — a
    command that keeps printing must not keep raising."""
    stream_cls = getattr(stdio_mod, "_PipeTolerantStream", None)
    assert stream_cls is not None, "head must expose _PipeTolerantStream"

    original = _ExplodingStream()
    stream = stream_cls(original)

    assert stream.write("first line\n") == len("first line\n")
    assert stream.broken is True
    assert stream.write("second line\n") == len("second line\n")
    assert stream.flush() is None

    # Exactly one attempt reached the dead reader; the rest never did.
    assert original.writes == 1
    assert original.flushes == 0


def test_guard_stdout_is_idempotent():
    """On ``origin/main`` ``guard_stdout`` does not exist. Head: wrapping twice must not stack
    wrappers (a nested wrapper would re-raise through the inner one's quiet state)."""
    guard = getattr(stdio_mod, "guard_stdout", None)
    assert guard is not None, "head must expose guard_stdout"
    stream_cls = stdio_mod._PipeTolerantStream

    real = sys.stdout
    try:
        sys.stdout = io.StringIO()
        assert guard() is True
        assert isinstance(sys.stdout, stream_cls)
        assert guard() is False
    finally:
        sys.stdout = real


_DRIVER = r"""
import sys

import hermes_cli.main as main_mod

sys.argv = ["hermes", "cron", "list"]
main_mod.main()
"""


@pytest.mark.platforms("posix")
def test_cron_list_piped_into_a_closed_reader_exits_zero(tmp_path):
    """``hermes cron list | head``: the reader closes at once. On ``origin/main`` this exits 120
    with ``BrokenPipeError`` in stderr; on this head the command completes and exits 0."""
    env_home = tmp_path / "home"
    env_home.mkdir()
    proc = subprocess.Popen(
        [sys.executable, "-c", _DRIVER],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={"HERMES_HOME": str(env_home), "PATH": "/usr/bin:/bin", "HOME": str(tmp_path)},
    )
    try:
        assert proc.stdout is not None
        proc.stdout.close()  # the reader is gone before the command prints anything
        _, stderr = proc.communicate(timeout=180)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()

    assert proc.returncode == 0, f"exit {proc.returncode}; stderr: {stderr[:800]}"
    assert "BrokenPipeError" not in stderr
