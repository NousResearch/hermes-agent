"""The caller's standard input and browser, for a plugin CLI action in either plugin host."""

import io
import os
import stat
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from urllib.parse import urlsplit

# Ctrl-C reaches the main thread, so the reading thread looks for it between waits.
_POLL_SECS = 0.1
_CHUNK_BYTES = 65536
_CTRL_D = b"\x04"
# The plugin, maybe in another process, names the limit; this process holds the input.
MAX_READ_BYTES = 1_048_576


def _too_long(max_bytes: int) -> ValueError:
    return ValueError(f"Input is longer than {max_bytes} bytes")


def read_input(raw: bool, max_bytes: int, interrupted: threading.Event) -> str:
    """Standard input to its end; "" once *interrupted* is set."""
    if type(max_bytes) is not int or not 1 <= max_bytes <= MAX_READ_BYTES:
        raise ValueError(f"max_bytes must be between 1 and {MAX_READ_BYTES}")
    if sys.stdin is None:
        return ""
    if sys.stdin.isatty() and os.name == "posix":
        return _read_terminal(sys.stdin.fileno(), raw, max_bytes, interrupted)
    fd = _waiting_fd()
    try:
        with nullcontext() if fd is None else _ending_on_interrupt(fd, interrupted):
            # The text layer: an earlier prompt may already have buffered part of the pipe there.
            text = sys.stdin.read(max_bytes + 1)
    except UnicodeDecodeError:
        if interrupted.is_set():  # cut inside a character
            return ""
        raise
    if interrupted.is_set():
        return ""
    if len(text.encode("utf-8", "surrogatepass")) > max_bytes:
        raise _too_long(max_bytes)
    return text


def _waiting_fd() -> int | None:
    """Standard input's descriptor, when a read of it can wait and ``select`` can watch it."""
    if os.name != "posix":
        return None
    try:
        fd = sys.stdin.fileno()
    except (AttributeError, io.UnsupportedOperation):
        return None
    mode = os.fstat(fd).st_mode
    return fd if stat.S_ISFIFO(mode) or stat.S_ISSOCK(mode) or stat.S_ISCHR(mode) else None


@contextmanager
def _ending_on_interrupt(fd: int, interrupted: threading.Event) -> Iterator[None]:
    """Feed *fd* through a pipe of our own, so Ctrl-C can end a read that already waits on it.

    Nothing wakes a thread blocked in ``read``, and it would keep the stream locked for the next prompt
    and at exit. Reading the descriptor directly would lose what an earlier prompt left in ``sys.stdin``.
    """
    from agent.memory_provider import spawn_context_thread

    source, inheritable, done = os.dup(fd), os.get_inheritable(fd), threading.Event()
    inner, outer = os.pipe()
    os.dup2(inner, fd, inheritable)
    os.close(inner)
    relay = spawn_context_thread(_relay, args=(source, outer, interrupted, done), name="plugin-cli-input")
    relay.start()
    try:
        yield
    finally:
        done.set()
        os.dup2(source, fd, inheritable)
        relay.join()
        os.close(source)


def _relay(source: int, outer: int, interrupted: threading.Event, done: threading.Event) -> None:
    """Copy *source* to *outer* until its end, Ctrl-C or *done*; closing *outer* ends the read."""
    import select

    pending = b""
    try:
        while not (interrupted.is_set() or done.is_set()):
            if not pending:
                if not select.select([source], [], [], _POLL_SECS)[0]:
                    continue
                pending = os.read(source, _CHUNK_BYTES)
                if not pending:
                    return
            if select.select([], [outer], [], _POLL_SECS)[1]:
                pending = pending[os.write(outer, pending[:select.PIPE_BUF]):]
    except BrokenPipeError:  # the reader has enough
        return
    finally:
        os.close(outer)


@contextmanager
def _unbuffered_lines(fd: int) -> Iterator[None]:
    """Line mode off, so the terminal does not cut a long pasted line. Leaving drops unread input."""
    import termios

    saved = termios.tcgetattr(fd)
    changed = termios.tcgetattr(fd)
    changed[3] &= ~(termios.ICANON | termios.ECHO)
    changed[6][termios.VMIN], changed[6][termios.VTIME] = 1, 0
    try:
        termios.tcsetattr(fd, termios.TCSANOW, changed)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSAFLUSH, saved)


def _read_terminal(fd: int, raw: bool, max_bytes: int, interrupted: threading.Event) -> str:
    if not raw:
        data = _read_until_end(fd, max_bytes, interrupted, b"")
    else:
        with _unbuffered_lines(fd):
            data = _read_until_end(fd, max_bytes, interrupted, _CTRL_D)
    if data is None:
        return ""
    if len(data) > max_bytes:
        raise _too_long(max_bytes)
    return data.decode("utf-8", "replace").replace("\r", "\n")


def _read_until_end(fd: int, max_bytes: int, interrupted: threading.Event, end: bytes) -> bytes | None:
    """Bytes up to end of file or *end*, None on Ctrl-C.

    Input past the limit is still read to its end: the rest of a paste must not reach the next prompt
    or the shell as typed commands. Only enough of it is kept to show that it is too long.
    """
    import select

    data = bytearray()
    while not interrupted.is_set():
        if not select.select([fd], [], [], _POLL_SECS)[0]:
            continue
        chunk = os.read(fd, _CHUNK_BYTES)
        body, found, _ = chunk.partition(end) if end else (chunk, b"", b"")
        data += body[:max_bytes + 1 - len(data)]
        if found or not chunk:
            return bytes(data)
    return None


def open_browser(url: str) -> bool:
    """Open a web page in a local graphical browser; False for any other address or terminal."""
    import webbrowser

    from hermes_cli.auth_device_flow import _can_open_graphical_browser, _is_remote_session

    if not _is_web_page(url) or _is_remote_session() or not _can_open_graphical_browser():
        return False
    try:
        return bool(webbrowser.open(url))
    except (webbrowser.Error, OSError):
        return False


def _is_web_page(url: object) -> bool:
    # urlsplit drops tabs and newlines, so what it approves would not be what the browser gets.
    if not isinstance(url, str) or not url.isprintable() or " " in url:
        return False
    try:
        parts = urlsplit(url)
        return parts.scheme in {"http", "https"} and bool(parts.hostname)
    except ValueError:
        return False
