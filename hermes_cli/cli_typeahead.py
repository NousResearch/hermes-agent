"""Keys typed between launching the classic CLI and its prompt taking the terminal.

They wait in the tty queue while the terminal is still in line mode, where the kernel turns Enter
(``\\r``) into ``\\n``, which the prompt would read as Ctrl+J (a line break). The startup terminal probes
read the same queue for their replies. So the probes hand back what was not a reply
(:func:`keep_typeahead`), and the prompt's first read (:func:`replay_on_start`) replays everything typed
so far through the normal key bindings, with Enter restored. The burst rules in ``cli_enter_burst`` then
apply unchanged: ``text`` + Enter submits once, a multi-line paste stays a draft.
"""

from __future__ import annotations

import re

# Replies to the startup probes: OSC 11 (background colour), DA1 and XTSMGRAPHICS; the last form is one still
# arriving. Any other escape sequence is a key the user pressed.
_PROBE_REPLY_RE = re.compile(
    r"\x1b\]11;[^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[\?[0-9;]*[cS]|\x1b(?:\][^\x07\x1b]*\x1b?|\[\?[0-9;]*)$")
# In line mode the kernel cuts a line at 1024 (macOS) or 4096 (Linux) bytes and says nothing.
_LINE_MODE_LIMIT = 1023

_kept = b""
_draft_only = False


def keep_typeahead(raw: bytes) -> None:
    """Keep *raw*, bytes a startup probe read from the tty: the user's keys are among the replies."""
    global _kept
    _kept += raw


def keep_as_draft() -> None:
    """Put this start's type-ahead in the input box without its Enter: it may have been meant as the answer
    to a startup question, or a ``-q`` message is already running and Enter would interrupt it."""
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


def _replay(app) -> None:
    global _kept
    kept, _kept = _kept, b""
    reader = getattr(app.input, "stdin_reader", None)  # POSIX only: the Windows console queues key events
    if reader is None or not app.is_running:
        return
    # One stream through the reader's own decoder: a probe may have stopped reading in the middle of a
    # character or of a late reply, whose other half is still in the tty.
    typed = reader._stdin_decoder.decode(kept)
    while chunk := reader.read():
        typed += chunk
    typed = _PROBE_REPLY_RE.sub("", typed).replace("\n", "\r")
    text = typed.rstrip("\r")
    if not text:
        return
    cut = any(len(line.encode("utf-8", "surrogateescape")) >= _LINE_MODE_LIMIT for line in text.split("\r"))
    if typed != text and not (_draft_only or cut):
        text += "\r"  # Enter pressed again while nothing seemed to happen is still one Enter
    app.input.vt100_parser.feed(text)
    app.key_processor.feed_multiple(app.input.read_keys())
    app.key_processor.process_keys()
