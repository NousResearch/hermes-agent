"""Secret input prompts with masked typing feedback."""

from __future__ import annotations

import getpass
import os
import sys
from collections.abc import Callable


_BACKSPACE_CHARS = {"\b", "\x7f"}
_ENTER_CHARS = {"\r", "\n"}
_EOF_CHARS = {"\x04", "\x1a", ""}  # "" == stream closed


def _collect_masked_input(
    read_char: Callable[[], str], write: Callable[[str], object], prompt: str, *, mask: str = "*",
) -> str:
    """Read one secret line while writing a mask character per typed char."""
    value: list[str] = []
    write(prompt)
    while True:
        ch = read_char()
        if ch in _ENTER_CHARS:
            write("\r\n")
            return "".join(value)
        if ch == "\x03":
            write("\r\n")
            raise KeyboardInterrupt
        if ch in _EOF_CHARS:
            write("\r\n")
            raise EOFError
        if ch in _BACKSPACE_CHARS:
            if value:
                value.pop()
                write("\b \b")
            continue
        if ch == "\x1b":
            # Terminals send escape-prefixed navigation/delete sequences; they must not become
            # secret text.
            continue
        value.append(ch)
        if mask:
            write(mask)


def masked_secret_prompt(prompt: str, *, mask: str = "*") -> str:
    """Prompt for a secret while showing masked typing feedback.

    Falls back to ``getpass.getpass`` when stdin/stdout are not interactive or when raw terminal
    handling is unavailable.
    """
    if not _stream_is_tty(sys.stdin) or not _stream_is_tty(sys.stdout):
        return getpass.getpass(prompt)
    masked = _masked_secret_prompt_windows if os.name == "nt" else _masked_secret_prompt_posix
    try:
        return masked(prompt, mask=mask)
    except (KeyboardInterrupt, EOFError):
        raise
    except Exception:
        return getpass.getpass(prompt)


STDIN_SECRET = "-"


def resolve_secret_arg(value: str | None, prompt: str | None = None) -> str:
    """Resolve a secret-taking CLI flag without forcing the secret onto the command line.

    ``-`` reads the first line of stdin (``--key - < keyfile``, ``pass show x | hermes …``), so
    the value never shows in ``ps`` or shell history. A literal value is still accepted for
    scripts. With no value and a ``prompt``, an interactive terminal gets a masked prompt; off
    a terminal the result is ``""`` and the caller reports the missing secret. ``-`` with
    nothing piped in ends the command: read as "omitted", it would prompt, or store a new secret.
    """
    value = (value or "").strip()
    if value == STDIN_SECRET:
        # A terminal echoes what is typed, so it gets the masked prompt. A key file may start with a BOM.
        piped = (_ask_masked(prompt or "Secret: ") if _stream_is_tty(sys.stdin)
                 else sys.stdin.readline().lstrip("\ufeff").strip())
        if not piped:
            raise SystemExit("Nothing to read on stdin for '-'; no secret was changed.")
        return piped
    if value or not prompt or not _stream_is_tty(sys.stdin):
        return value
    return _ask_masked(prompt)


def _ask_masked(prompt: str) -> str:
    try:
        return masked_secret_prompt(prompt).strip()
    except (EOFError, KeyboardInterrupt):
        raise SystemExit("\nCancelled; no secret was changed.") from None


def _stream_is_tty(stream) -> bool:
    try:
        return bool(stream.isatty())
    except Exception:
        return False


def _write(text: str) -> None:
    sys.stdout.write(text)
    sys.stdout.flush()


def _masked_secret_prompt_windows(prompt: str, *, mask: str) -> str:
    import msvcrt

    def read_char() -> str:
        ch = msvcrt.getwch()
        if ch in {"\x00", "\xe0"}:
            msvcrt.getwch()
            return "\x1b"
        return ch

    return _collect_masked_input(read_char, _write, prompt, mask=mask)


def _posix_key_reader(read: Callable[[], str]) -> Callable[[], str]:
    """Collapse each terminal key sequence read one char at a time into a single ESC.

    A raw POSIX terminal sends arrow, Home/End, Delete and function keys as ESC ``[`` params
    final-byte (CSI) or ESC ``O`` byte (SS3); the collector only drops the ESC, so the tail
    (``[A``) would be typed, masked, into the secret. Windows' ``getwch`` already folds them.
    """
    pending: list[str] = []

    def take() -> str:
        return pending.pop() if pending else read()

    def end_on_non_sequence(ch: str) -> bool:
        # Ctrl-C, Enter, EOF or text after a truncated sequence ends it and is still read as itself.
        if " " <= ch <= "~":
            return False
        pending.append(ch)
        return True

    def read_key() -> str:
        if (ch := take()) != "\x1b":
            return ch
        follow = take()
        if follow == "[":
            # Parameter/intermediate bytes (0x20-0x3F) run until a final byte in @..~;
            # the Linux console sends F1-F5 as ESC [ [ A..E, so a second "[" opens the same key.
            tail = take()
            if tail == "[":
                tail = take()
            while not end_on_non_sequence(tail) and not "@" <= tail <= "~":
                tail = take()
        elif follow == "O":
            end_on_non_sequence(take())
        else:
            # A lone Escape press: whatever was typed next (another ESC included) is still input.
            pending.append(follow)
        return "\x1b"

    return read_key


def _masked_secret_prompt_posix(prompt: str, *, mask: str) -> str:
    import termios
    import tty
    fd = sys.stdin.fileno()
    old_attrs = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        return _collect_masked_input(_posix_key_reader(lambda: sys.stdin.read(1)), _write, prompt, mask=mask)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attrs)
