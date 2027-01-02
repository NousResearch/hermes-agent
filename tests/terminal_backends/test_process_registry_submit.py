"""submit_stdin presses Enter the way the child's input expects it: CR on a POSIX PTY, LF on a pipe."""

import os
import select
import sys
import time
from concurrent.futures import ThreadPoolExecutor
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
LINE_LIMIT = 4095 if sys.platform in ("linux", "android") else 1023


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
    import termios
    import tty

    registry, sid, _, slave = terminal
    attrs = termios.tcgetattr(slave)
    attrs[3] &= ~termios.ECHO  # nothing here reads the echo
    termios.tcsetattr(slave, termios.TCSANOW, attrs)

    def arrives(text: str) -> bytes:
        """What the program reads while *text* is written: macOS holds a write back until some of it was read."""
        with ThreadPoolExecutor(1) as pool:
            sent, got = pool.submit(registry.write_stdin, sid, text), b""
            while len(got) < len(text) and select.select([slave], [], [], 10)[0]:
                got += os.read(slave, 65536)
            assert sent.result()["status"] == "ok"
        return got

    paste = ("a" * (LINE_LIMIT // 2) + "\n") * 3  # over the limit together, no line is alone
    assert arrives(paste) == paste.encode()

    tty.setraw(slave)
    assert arrives("r" * (LINE_LIMIT + 500)) == b"r" * (LINE_LIMIT + 500)


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("system, answer", [("android", 255), ("freebsd15", None), ("freebsd15", -1)])
def test_a_misleading_or_missing_answer_for_the_line_limit_refuses_nothing_that_fits(terminal, monkeypatch, system, answer):
    def fpathconf(fd, name):
        if answer is None:
            raise OSError("not supported")
        return answer

    registry, sid, got, _ = terminal
    monkeypatch.setattr("tools.process_registry_stdin.os_family", lambda: system)
    monkeypatch.setattr(os, "fpathconf", fpathconf)
    assert registry.submit_stdin(sid, "x" * 300)["status"] == "ok"
    assert got() == b"x" * 300 + b"\n"
