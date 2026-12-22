"""A PTY child's last output survives its exit.

The PTY reader looped ``while pty.isalive()``: when the child wrote its last output and exited while
the reader was still busy with the previous chunk (watch patterns, live streaming), the loop ended at
the exit and the bytes still in the PTY buffer were never read. The reader now takes what is already
buffered after the exit, without waiting on a slave a detached descendant may keep open.
"""

import os
import sys
import time

import pytest

import terminal_backends.process_registry as module
from terminal_backends.fd_wait import pty_chunks
from terminal_backends.process_registry import ProcessRegistry

pytestmark = pytest.mark.platforms("posix")


class _ExitedPty:
    """A PTY whose child is already reaped; ``fd`` is a pipe holding what the child left buffered."""

    def __init__(self, fd):
        self.fd = fd

    def isalive(self):
        return False

    def read(self, size):
        data = os.read(self.fd, size)
        if not data:
            raise EOFError
        return data


def test_buffered_output_after_exit_is_read():
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"final line one\nfinal line two\n")
    os.close(write_fd)
    try:
        assert b"".join(pty_chunks(_ExitedPty(read_fd), size=8)) == b"final line one\nfinal line two\n"
    finally:
        os.close(read_fd)


def test_drain_stops_at_its_cap_when_a_descendant_keeps_writing():
    # A descendant that keeps writing keeps the buffer readable (the write end stays open, so there is
    # no EOF): the cap ends the drain. The pipe is filled to whatever capacity this OS gives it, so the
    # buffer never runs dry before the cap, with no writer thread to race the reader.
    read_fd, write_fd = os.pipe()
    os.set_blocking(write_fd, False)
    buffered = 0
    try:
        while True:
            try:
                buffered += os.write(write_fd, b"x" * 1024)
            except BlockingIOError:
                break
        cap = buffered // 2
        started = time.monotonic()
        drained = sum(len(chunk) for chunk in pty_chunks(_ExitedPty(read_fd), size=1024, drain_max=cap))
        assert cap <= drained < cap + 1024 < buffered
        assert time.monotonic() - started < 2
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_drain_does_not_wait_on_a_slave_held_open():
    # A detached descendant keeps the slave open and writes nothing: the drain returns at once.
    read_fd, write_fd = os.pipe()
    os.write(write_fd, b"tail")
    try:
        started = time.monotonic()
        assert list(pty_chunks(_ExitedPty(read_fd))) == [b"tail"]
        assert time.monotonic() - started < 2
    finally:
        os.close(read_fd)
        os.close(write_fd)


def test_slow_consumer_keeps_the_last_output(tmp_path, monkeypatch):
    pytest.importorskip("ptyprocess")
    monkeypatch.setattr(module, "_is_supervised_gateway_process", lambda: False)
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    registry = ProcessRegistry()
    # Each chunk takes a while to hand on, so the child finishes writing and exits mid-stream.
    monkeypatch.setattr(registry, "_emit_output", lambda *_args, **_kwargs: time.sleep(0.05))  # health: allow HX013 -- a slow consumer is the condition under test
    script = tmp_path / "emit.py"
    script.write_text("import sys\nsys.stdout.write('L' * 20000)\nsys.stdout.write('END')\n", encoding="utf-8")
    session = registry.spawn_local(f"{sys.executable} {script}; printf DONE", cwd=str(tmp_path), use_pty=True)
    assert session._completion_event.wait(30)
    assert session.output_buffer.endswith("ENDDONE")
    assert session.output_buffer.count("L") == 20000


def test_the_reader_bounds_its_post_exit_drain(tmp_path, monkeypatch):
    pytest.importorskip("ptyprocess")
    monkeypatch.setattr(module, "_is_supervised_gateway_process", lambda: False)
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    cap = 16 * 1024
    monkeypatch.setattr(module, "_FINAL_DRAIN_MAX_CHARS", cap)
    seen, after_exit = [], []

    def spy(pty, *args, **kwargs):
        seen.append(kwargs.get("drain_max"))
        for chunk in pty_chunks(pty, *args, **kwargs):
            if not pty.isalive():
                after_exit.append(len(chunk))
            yield chunk

    monkeypatch.setattr(module, "pty_chunks", spy)
    stop = tmp_path / "stop"
    # The shell exits at once; a descendant that ignores the hangup keeps writing to the terminal
    # until the reader lets go of it (its writes then fail) or the test's stop file appears.
    command = (f"(trap '' HUP; while [ ! -e {stop} ]; do printf '%01024d' 0 || exit; done) & "
               "sleep 0.2; printf DONE")
    session = ProcessRegistry().spawn_local(command, cwd=str(tmp_path), use_pty=True)
    try:
        assert session._completion_event.wait(30)
    finally:
        stop.touch()
    assert seen == [cap]
    assert sum(after_exit) < cap + 2 * 4096
    assert "DONE" in session.output_buffer
