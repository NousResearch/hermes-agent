"""Keys typed between launching the classic CLI and its prompt taking the terminal.

They wait in the tty queue, which the startup terminal probes read too, for their replies. The probes hand
over what they read (:func:`keep_typeahead`), and the prompt's first read (:func:`replay_on_start`) puts
everything typed so far in the input box.

One rule decides whether it is also sent (:func:`_one_finished_line`): only a single finished line that was
read in one piece. After a probe has taken half a line, the kernel has nothing left to erase and drops a
Backspace or Ctrl+U without a trace, so a line in two pieces may hold text the user already deleted.
Everything else waits in the box for the user's own Enter.
"""

from __future__ import annotations

import re
from contextlib import suppress

from hermes_cli.bang_shell import is_bang_command

# What the startup probes asked for: OSC 11 (background colour), DA1 and XTSMGRAPHICS.
_PROBE_REPLY_RE = re.compile(rb"\x1b\]11;[^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[\?[0-9;]*[cS]")
# Escape sequences left out of a draft: replies to any other query (OSC, DCS, APC, CSI), whole or an OSC/CSI
# still arriving, and arrow and function keys. A lone Esc is dropped as a control character.
_ESCAPE_RE = re.compile(
    r"\x1b(?:[\]PX^_][^\x07\x1b\r\n]*(?:\x07|\x1b\\)|\][^\x07\x1b\r\n]*\x1b?$|\[[0-?]*[ -/]*(?:[@-~]|$)|O[A-DFHMP-S])")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f\ud800-\udfff]")
_EDIT_KEYS = {"\x7f": r".?\Z", "\x08": r".?\Z", "\x15": r".*\Z", "\x17": r"\S*[^\S\n]*\Z"}
# In line mode the kernel cuts a line at 1024 (macOS) or 4096 (Linux) bytes and says nothing.
_LINE_MODE_LIMIT = 1023

_kept: list[bytes] = []  # one entry per probe
_draft_only = False


def keep_typeahead(raw: bytes) -> None:
    """Keep *raw*, bytes a startup probe read from the tty: the user's keys are among the replies."""
    _kept.append(raw)


def end_probe(fd: int, line_mode: list, read: bytes) -> None:
    """Put the tty back in *line_mode* and keep what the probe *read*. Call it in the probe's ``finally``.

    A key that lands after the probe's last read and before line mode is back is already queued as finished
    input, where a later Backspace or Ctrl+U cannot reach it. Read it here as a piece of its own, so text
    typed after it can never be sent as one piece with it.
    """
    import os
    import select
    import termios

    with suppress(termios.error, OSError):  # the tty is gone: nothing to restore or read
        termios.tcsetattr(fd, termios.TCSANOW, line_mode)  # no flush: the user may already be typing
    keep_typeahead(read)
    with suppress(OSError, ValueError):
        # A later read can be a new canonical line, after an erase we never saw.
        while select.select([fd], [], [], 0)[0] and (chunk := os.read(fd, 4096)):
            keep_typeahead(chunk)


def keep_as_draft() -> None:
    """Never send this start's type-ahead: it may have been meant as the answer to a startup question, or a
    ``-q`` message is already running and Enter would interrupt it."""
    global _draft_only
    _draft_only = True


def ask_startup_question(prompt: str = "") -> str:
    """``input()`` for a question asked before the prompt exists."""
    keep_as_draft()
    return input(prompt)


def replay_on_start(app) -> None:
    """``Application.run(pre_run=...)`` hook: replay the type-ahead as soon as the terminal is in raw mode."""
    # pre_run comes before raw mode, where an unfinished line cannot be read yet. A callback queued now runs
    # after raw mode is on and before the prompt's own first read, so no key can overtake these.
    app.loop.call_soon(_replay, app)


def _one_finished_line(probed: list[bytes], waiting: bytes) -> str | None:
    """The message in *probed* (one entry per probe) or *waiting* (read by the prompt) when it is certain what
    the user finished typing: plain text and one Enter, in one piece. Never a ``!`` line: it runs a command."""
    typed = [piece for piece in (*(_PROBE_REPLY_RE.sub(b"", p) for p in probed), waiting) if piece]
    if len(typed) != 1 or typed[0][-1:] not in (b"\r", b"\n") or len(typed[0]) > _LINE_MODE_LIMIT:
        return None
    line = typed[0][:-1].decode("utf-8", "surrogateescape")
    if _CONTROL_RE.search(line) or not line.strip() or is_bang_command(line):
        return None
    return line


def _draft(typed: str) -> str:
    """*typed* as the input box would show it: line breaks kept, editing keys applied, the rest dropped."""
    text = ""
    for key in _ESCAPE_RE.sub("", typed).replace("\r", "\n"):
        if key in _EDIT_KEYS:
            text = re.sub(_EDIT_KEYS[key], "", text, count=1)
        elif key in "\n\t" or not _CONTROL_RE.match(key):
            text += key
    return text.strip("\n")


def _replay(app) -> None:
    reader = getattr(app.input, "stdin_reader", None)  # POSIX only: the Windows console queues key events
    if reader is None or not app.is_running:
        return
    # Through the reader's own decoder: a probe may have stopped reading in the middle of a character.
    kept, rest = _kept.copy(), ""
    _kept.clear()
    typed = "".join(map(reader._stdin_decoder.decode, kept))
    while chunk := reader.read():
        rest += chunk
    line = None if _draft_only else _one_finished_line(kept, rest.encode("utf-8", "surrogateescape"))
    if line is not None:
        app.input.vt100_parser.feed(line + "\r")
        app.key_processor.feed_multiple(app.input.read_keys())
        app.key_processor.process_keys()
    elif draft := _draft(typed + rest):
        app.current_buffer.insert_text(draft)
        app.invalidate()
