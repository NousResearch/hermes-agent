"""How many EOFs end a PTY reader's input once the agent closes it (POSIX canonical mode).

At the start of a line one EOF (Ctrl-D) makes the reader's ``read()`` return 0. After a partial
line it only hands the pending bytes to the reader, which then reads again and blocks, so a
second EOF is what reports end of input. Whether the last write ended the line depends on the
terminal's own settings (``ICRNL`` makes a CR end it), so they are read at close time; in raw
mode the EOF character is plain data and is never doubled.
"""

try:
    import termios
except ImportError:  # Windows: pywinpty has no line discipline here and never records a write
    termios = None


def record_pty_write(pty, raw: bytes) -> None:
    """Remember the last byte written to a POSIX PTY (an empty write changes nothing)."""
    if raw:
        pty._hermes_last_byte = raw[-1:]


def send_pty_eof(pty) -> None:
    """End the reader's input: one EOF, plus one more when the pending line is unterminated."""
    pty.sendeof()
    if _pending_partial_line(pty):
        pty.sendeof()


def _pending_partial_line(pty) -> bool:
    last = getattr(pty, "_hermes_last_byte", b"")
    if termios is None or not last or last == b"\n":
        return False
    try:
        iflag, _oflag, _cflag, lflag, *_rest = termios.tcgetattr(pty.fd)
    except (termios.error, OSError, AttributeError, ValueError):
        return False  # unknown line settings: keep the single EOF that main always sent
    if not lflag & termios.ICANON:
        return False
    return not (last == b"\r" and iflag & termios.ICRNL)
