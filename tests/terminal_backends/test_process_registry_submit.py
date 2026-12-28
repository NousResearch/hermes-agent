"""submit_stdin presses Enter the way the child's input expects it: CR on a POSIX PTY, LF on a pipe."""

import os
import select
import sys
import time
from unittest.mock import MagicMock

import pytest

from terminal_backends.process_registry import ProcessRegistry, ProcessSession


@pytest.fixture()
def registry():
    return ProcessRegistry()


def _make_session() -> ProcessSession:
    return ProcessSession(id="proc_submit", command="cat", task_id="t1", started_at=time.time())


@pytest.mark.platforms("posix")
def test_submit_stdin_pty_mode_sends_cr(registry):
    """PTY Enter is \\r — what a real keyboard sends. Raw-mode TUIs bind
    Enter to \\r and ignore \\n; canonical-mode children still see \\n via
    the tty driver's ICRNL mapping.
    """
    pty = MagicMock()
    s = _make_session()
    s._pty = pty
    registry._running[s.id] = s

    result = registry.submit_stdin(s.id, "hello")

    pty.write.assert_called_once_with(b"hello\r")
    assert result["status"] == "ok"


def test_submit_stdin_pipe_mode_sends_newline(registry):
    proc = MagicMock()
    proc.stdin = MagicMock()
    s = _make_session()
    s.process = proc
    registry._running[s.id] = s

    result = registry.submit_stdin(s.id, "hello")

    proc.stdin.write.assert_called_once_with("hello\n")
    assert result["status"] == "ok"


# What a line holds besides its newline: Linux n_tty's 4,096-byte buffer, macOS's MAX_CANON of 1,024.
LINE_LIMIT = 4095 if sys.platform == "linux" else 1023


@pytest.fixture()
def terminal(registry):
    """A real terminal as a session: ``(submit, read what the program got, its fd)``."""
    import pty  # POSIX only

    master, slave = pty.openpty()
    s = _make_session()
    s._pty = MagicMock(fd=master)
    s._pty.write.side_effect = lambda data: os.write(master, data)
    registry._running[s.id] = s

    def got() -> bytes:
        return os.read(slave, 65536) if select.select([slave], [], [], 0)[0] else b""

    yield registry, s.id, got, slave
    os.close(master)
    os.close(slave)


@pytest.mark.platforms("posix")
def test_a_line_the_terminal_would_cut_is_refused_before_any_of_it_is_sent(terminal):
    registry, sid, got, _ = terminal
    limit = LINE_LIMIT

    refused = registry.submit_stdin(sid, "x" * (limit + 1))
    assert refused["status"] == "error" and f"{limit:,} bytes" in refused["error"] and "file" in refused["error"]
    assert got() == b""
    assert registry.submit_stdin(sid, "x" * limit)["status"] == "ok"  # the longest line that arrives whole
    assert got() == b"x" * limit + b"\n"

    # Bytes typed earlier on the same line count; characters are measured as the bytes they become.
    assert registry.write_stdin(sid, "é" * (limit // 2))["status"] == "ok"
    assert registry.write_stdin(sid, "zz")["status"] == "error"
    assert registry.submit_stdin(sid)["status"] == "ok"
    assert got() == "é".encode() * (limit // 2) + b"\n"


@pytest.mark.platforms("posix")
def test_a_long_paste_of_short_lines_and_a_raw_terminal_take_any_length(terminal):
    import tty

    registry, sid, got, slave = terminal
    limit = LINE_LIMIT
    half = limit // 2 + 1  # two of these are over the limit together, neither is alone
    assert registry.submit_stdin(sid, "a" * (half - 2) + "\n" + "b" * (limit - half))["status"] == "ok"
    assert got() + got() == b"a" * (half - 2) + b"\n" + b"b" * (limit - half) + b"\n"

    tty.setraw(slave)
    assert registry.write_stdin(sid, "r" * (limit + 500))["status"] == "ok"
    registry._running[sid]._pty.write.assert_called_with(b"r" * (limit + 500))
