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

# Replies to the startup probes: OSC 11 (background colour), DA1 and XTSMGRAPHICS; the second form is one
# cut off at the end of the read. Any other escape sequence is a key the user pressed.
_PROBE_REPLY_RE = re.compile(rb"\x1b\]11;[^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[\?[0-9;]*[cS]")
_CUT_REPLY_RE = re.compile(rb"\x1b(?:\][^\x07\x1b]*\x1b?|\[\?[0-9;]*)$")

_kept = b""
_question_asked = False


def keep_typeahead(raw: bytes) -> None:
    """Keep what the user typed out of *raw*, bytes a startup probe read from the tty."""
    global _kept
    _kept += _CUT_REPLY_RE.sub(b"", _PROBE_REPLY_RE.sub(b"", raw))


def ask_startup_question(prompt: str = "") -> str:
    """``input()`` for a question asked before the prompt exists. Keys typed around it may have been meant
    as its answer, so what is left of them only becomes a draft and never submits itself."""
    global _question_asked
    _question_asked = True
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
    # Through the reader's own decoder: a probe may have stopped reading in the middle of a character.
    typed = reader._stdin_decoder.decode(kept)
    while chunk := reader.read():
        typed += chunk
    typed = typed.replace("\n", "\r")
    text = typed.rstrip("\r")
    if not text:
        return
    if typed != text and not _question_asked:
        text += "\r"  # Enter pressed again while nothing seemed to happen is still one Enter
    app.input.vt100_parser.feed(text)
    app.key_processor.feed_multiple(app.input.read_keys())
    app.key_processor.process_keys()
