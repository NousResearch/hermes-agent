"""A background process's stdin: why it has none (phrased as the fix the agent can act on), and how
many EOFs end a PTY reader's input once the agent closes it.

PTY EOF (POSIX canonical mode): at the start of a line one EOF (Ctrl-D) makes the reader's
``read()`` return 0. After a partial line it only hands the pending bytes to the reader, which then
reads again and blocks, so a second EOF is what reports end of input. Whether a line is pending
depends on the edits and the terminal's own settings (erase/kill characters, ``ICRNL``/``IGNCR``), so
each write is replayed through the settings in force when it is sent; in raw mode the EOF character
is plain data and is never doubled.

In canonical mode the kernel keeps only so much of one line and drops the rest without a word, so a write
that would make a longer line is refused before any of it is sent.
"""
import importlib.util
import os
import sys
import threading
import weakref
from dataclasses import dataclass, field

from hermes_platform.host.facts import os_family

try:
    import termios
except ImportError:  # Windows: pywinpty has no line discipline here and never records a write
    termios = None

_NON_INTERACTIVE = "Pass input non-interactively instead (arguments, a here-doc, or `printf ... | cmd`)."


def _pty_available() -> bool:
    return importlib.util.find_spec("winpty" if sys.platform == "win32" else "ptyprocess") is not None


def _no_pty_reason(session) -> str:
    """Why a pty=true relaunch of this local pipe-mode session would not help, or "" when it would.

    ``spawn_local`` records a pty=true request that fell back to pipe mode, so the advice never
    repeats a request that already failed: an installed PTY library is not proof a PTY spawns."""
    if session.pty_fallback:
        return f"pty=true was requested but {session.pty_fallback}, so it runs without stdin"
    if session.output_log:
        return "background processes here run in an isolated worker that cannot give them a pseudo-terminal"
    if not _pty_available():
        return "the PTY library (ptyprocess/pywinpty) is not installed"
    return ""


def already_exited_error(session) -> str:
    """An exited pipe-mode process had no stdin; if it read stdin it got EOF at once. Say so, or the agent
    retries blind."""
    if session.process is None or session.process.stdin is not None:
        return "Process has already finished"
    if reason := _no_pty_reason(session):
        return (f"Process has already finished. It ran without stdin ({reason}), so if it read stdin, it "
                f"got end-of-file at once. {_NON_INTERACTIVE}")
    return ("Process has already finished. It was started without stdin (terminal background=true without "
            "pty=true), so if it read stdin, it got end-of-file at once. Relaunch it with "
            "terminal(background=true, pty=true) to send input.")


def stdin_unavailable_error(session) -> str:
    """Error for process_manage write/submit on a session without a stdin pipe or PTY.

    A local pipe-mode spawn connects stdin to /dev/null by design, so only a PTY relaunch can take
    input, and only where ``spawn_local`` can give one; a non-local backend has no live stdin."""
    if session.process is None:
        return ("Process stdin not available: it runs on a non-local terminal backend (or was recovered "
                f"after a restart), which has no live stdin. {_NON_INTERACTIVE}")
    if reason := _no_pty_reason(session):
        return f"This process has no stdin: {reason}. Relaunching with pty=true would not help. {_NON_INTERACTIVE}"
    return ("This process was started without stdin (terminal background=true without pty=true). "
            "Relaunch it with terminal(background=true, pty=true) to send input.")


@dataclass
class _PtyInput:
    """What the agent has typed into one PTY: ``line`` is the pending edit buffer (``None`` once the
    settings were unreadable: close then sends one EOF), ``lnext`` a literal-next waiting for its
    byte. ``lock`` covers writing a chunk and replaying it, and deciding and sending EOFs: the
    reader thread's query replies and write_stdin otherwise record in a different order than the
    terminal received them."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    line: bytearray | None = field(default_factory=bytearray)
    lnext: bool = False


# Keyed by the PTY object, not stored on it: the PTY is a foreign object (ptyprocess, a test fake).
_inputs: "weakref.WeakKeyDictionary[object, _PtyInput]" = weakref.WeakKeyDictionary()
_inputs_guard = threading.Lock()


def _input(pty) -> _PtyInput:
    with _inputs_guard:
        return _inputs.setdefault(pty, _PtyInput())


def _line_attrs(pty):
    """The PTY's termios attributes, or ``None`` when unreadable (closed fd, no fd)."""
    if termios is None:
        return None
    try:
        return termios.tcgetattr(pty.fd)
    except (termios.error, OSError, AttributeError, ValueError, TypeError):
        return None


def write_pty(pty, raw: bytes) -> None:
    """Write ``raw`` to a POSIX PTY and replay it through the line discipline (see _record_write)."""
    state = _input(pty)
    with state.lock:
        _refuse_cut_line(state, pty, raw)
        pty.write(raw)
        _record_write(state, pty, raw)


def _refuse_cut_line(state: _PtyInput, pty, raw: bytes) -> None:
    """Raise ValueError when *raw* would make a line longer than the terminal keeps."""
    attrs = _line_attrs(pty)
    if termios is None or attrs is None or not attrs[3] & termios.ICANON or state.line is None:
        return
    limit = _line_limit(pty.fd)
    if limit <= 0 or len(state.line) + len(raw) <= limit:
        return
    _, longest = _canonical_feed(bytearray(state.line), raw, attrs, state.lnext)
    if longest > limit:
        typed = f", with the {len(state.line):,} bytes already typed on it," if state.line else ""
        raise ValueError(
            f"Nothing was sent: this input{typed} makes a line of {longest:,} bytes, and the process reads its terminal "
            f"line by line, where a line holds at most {limit:,} bytes and the rest would be lost. Write the text to a "
            "file and give the program that file (an argument, or relaunch it without pty as `cmd < file`), or send "
            "shorter lines.")


def _line_limit(fd: int) -> int:
    """Bytes one canonical-mode line holds besides its newline, 0 or less when the system does not say. Linux and
    Android answer ``PC_MAX_CANON`` with 255, the POSIX minimum, while n_tty keeps 4,096; macOS answers with its real
    1,024."""
    if os_family().startswith(("linux", "android")):
        return 4095
    try:
        return os.fpathconf(fd, "PC_MAX_CANON") - 1
    except (OSError, ValueError):  # FreeBSD has no answer for a PTY
        return 0


def _record_write(state: _PtyInput, pty, raw: bytes) -> None:
    """Replay a write through the line discipline the PTY has now, keeping its pending edit buffer
    and a pending literal-next (Ctrl-V quotes the next byte, even one in a later write).

    The last byte alone does not say whether a line is pending: an erased character leaves the buffer
    empty, and ``IGNCR`` drops a trailing CR."""
    if not raw or termios is None:
        return
    attrs = _line_attrs(pty)
    line, literal = state.line, state.lnext
    if attrs is None:
        line, literal = None, False
    elif not attrs[3] & termios.ICANON:
        line, literal = bytearray(), False  # raw mode: every byte is readable at once, nothing pends
    elif line is not None:
        literal, _ = _canonical_feed(line, raw, attrs, literal)
    state.line, state.lnext = line, literal


def _cc(cc, index_name: str) -> int | None:
    index = getattr(termios, index_name, None)
    value = cc[index] if index is not None and index < len(cc) else None
    value = value[0] if isinstance(value, bytes) else value
    return value or None  # 0 is _POSIX_VDISABLE


def _canonical_feed(line: bytearray, raw: bytes, attrs, literal: bool) -> tuple[bool, int]:
    """Apply ``raw`` to ``line`` as POSIX canonical input processing would (n_tty's order); returns
    whether a literal-next is still waiting for its byte, and the longest the line got."""
    t = termios
    longest = len(line)
    if t is None:
        return False, longest
    iflag, lflag = attrs[0], attrs[3]
    actions = _control_actions(t, iflag, lflag, attrs[6])
    utf8 = bool(iflag & getattr(t, "IUTF8", 0))
    for c in raw:
        if iflag & t.ISTRIP:
            c &= 0x7F
        if literal:  # the byte after LNEXT is data, unmapped
            literal = False
            line.append(c)
            longest = max(longest, len(line))
            continue
        mapped = _map_cr_nl(t, iflag, c)
        action = "skip" if mapped is None else actions.get(mapped, "add")
        if action == "lnext":
            literal = True
        else:
            _EDITS[action](line, mapped, utf8)
        longest = max(longest, len(line))
    return literal, longest


def _control_actions(t, iflag: int, lflag: int, cc) -> dict[int, str]:
    """Control byte -> edit; later rows win, as n_tty checks flow and signal characters first."""
    rows = [("VEOF", "end"), ("VEOL", "end"), ("VKILL", "kill"), ("VERASE", "erase")]
    if lflag & t.IEXTEN:
        rows += [("VEOL2", "end"), ("VWERASE", "werase"), ("VLNEXT", "lnext")]
    if lflag & t.ISIG:  # the signal flushes the pending line unless NOFLSH
        rows += [(name, "skip" if lflag & t.NOFLSH else "kill") for name in ("VINTR", "VQUIT", "VSUSP")]
    if iflag & t.IXON:
        rows += [("VSTART", "skip"), ("VSTOP", "skip")]
    actions = {10: "end"}
    for name, action in rows:
        if (value := _cc(cc, name)) is not None:
            actions[value] = action
    return actions


def _map_cr_nl(t, iflag: int, c: int) -> int | None:
    if c == 13 and iflag & t.IGNCR:
        return None
    if c == 13 and iflag & t.ICRNL:
        return 10
    return 13 if c == 10 and iflag & t.INLCR else c


def _erase_char(line: bytearray, _c, utf8: bool) -> None:
    while utf8 and line and line[-1] & 0xC0 == 0x80:  # IUTF8: erase the whole character
        line.pop()
    if line:
        line.pop()


def _erase_word_linux(line: bytearray, _c, utf8: bool) -> None:
    """n_tty's eraser(WERASE): erase back over non-word characters, then the word; letters, digits
    and '_' make a word (the kernel's Latin-1 ``isalnum``), so punctuation is a boundary."""
    seen_word = False
    while line:
        start = len(line) - 1
        while utf8 and start > 0 and line[start] & 0xC0 == 0x80:
            start -= 1
        if utf8 and line[start] & 0xC0 == 0x80:
            return  # n_tty never erases part of a character
        c = line[start]
        if c < 0x80 and (chr(c).isalnum() or c == 0x5F) or c >= 0xC0 and c not in (0xD7, 0xF7):
            seen_word = True
        elif seen_word:
            return
        del line[start:]


def _erase_word_bsd(line: bytearray, _c, _utf8) -> None:
    """BSD/macOS ttyinput(VWERASE) without ALTWERASE: erase back over blanks, then to the previous
    space or tab."""
    while line and line[-1] in b" \t":
        line.pop()
    while line and line[-1] not in b" \t":
        line.pop()


_EDITS = {
    "add": lambda line, c, _utf8: line.append(c),
    "end": lambda line, _c, _utf8: line.clear(),  # the line is handed to the reader
    "kill": lambda line, _c, _utf8: line.clear(),
    "skip": lambda _line, _c, _utf8: None,
    "erase": _erase_char,
    "werase": lambda line, c, utf8: (_erase_word_linux if os_family().startswith(("linux", "android")) else _erase_word_bsd)(
        line, c, utf8),
}


def send_pty_eof(pty) -> None:
    """End the reader's input with as many EOFs as the edit buffer needs: a pending literal-next
    takes the first one as data, a non-empty line takes one to be handed over, and one more then
    reports end of input."""
    state = _input(pty)
    with state.lock:
        for _ in range(_eofs_needed(state, pty)):
            pty.sendeof()
        if state.line is not None:
            state.line, state.lnext = bytearray(), False  # the EOFs handed everything over


def _eofs_needed(state: _PtyInput, pty) -> int:
    if termios is None or (not state.line and not state.lnext):
        return 1  # nothing pending, or unknown settings: the single EOF that main always sent
    attrs = _line_attrs(pty)
    if attrs is None or not attrs[3] & termios.ICANON:
        return 1
    return 3 if state.lnext else 2
