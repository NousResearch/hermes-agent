"""The terminal command check for text sent to a background process's stdin.

``terminal()`` checks the command that starts a process. A shell or interpreter started that way
reads further commands from its stdin, so text sent there with ``process_manage`` gets the same
check as a ``terminal`` command (``approval.gate.check_dangerous_command``: deny rules, the hardline
floor, the approval prompt, the unattended modes) before it is written.

The check wraps the write itself (``ProcessRegistry._stdin_op`` calls it with the PTY or pipe it is
about to use), so nobody is asked about a process that has exited or has no stdin.

It judges finished lines, not single calls. Text that ends no line is written and kept, per sink,
as the start of the next judgment. A line is judged when it ends: at a newline or carriage return,
at an end-of-input character, or when stdin is closed. A line that follows kept text is judged
twice, with that text and on its own: a key in between may have cleared what was typed, and keys
are not modelled. A refused call writes nothing and keeps what was kept (the process still holds
it), so a later call cannot finish the same line unjudged.

Kept text is dropped only where the reader's line is over: at a newline, or at the carriage return
that is Enter on a PTY, unless a backslash continues the line. A carriage return on a pipe, an
end-of-input character and an end-of-input sent to a PTY are judged but drop nothing: a shell goes
on reading the same line after each.

At most ``MAX_KEPT_CHARS`` of an unfinished line are kept. Text that would pass that is judged as
if the line ended there and its last ``MAX_KEPT_CHARS // 2`` characters stay as the start of the
next judgment, so a longer line is judged in overlapping parts. Text too long for the command
check to read (it refuses such text unread) is judged in overlapping windows of ``_WINDOW_CHARS``,
all of them before anything is written, so that input is never refused for its length alone.

Not modelled: what a terminal or a line editor makes of control characters and editing keys, state
a program keeps from one line to the next, and input a program acts on before a line ends.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# The longest text without a command separator that the command check reads. An unfinished line is
# kept whole up to it: cut any shorter, a line the check could have read is judged in parts, none
# of which says what the line says.
_WINDOW_CHARS = 4096
MAX_KEPT_CHARS = _WINDOW_CHARS
_EOF = "\x04"  # Ctrl-D: a terminal in canonical mode hands the typed text to the reader, as close does


@dataclass
class _Line:
    """The unfinished line typed into one sink. ``lock`` covers judging a call and writing it, so
    two callers cannot be judged in one order and written in the other."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    kept: str = ""


# Keyed by the sink (the PTY handle or the stdin pipe), not stored on it: both are foreign objects.
_lines: weakref.WeakKeyDictionary[object, _Line] = weakref.WeakKeyDictionary()
_lines_guard = threading.Lock()


def checked(write: Callable[[Any], None], data: str | None = None, *,
            cr_is_enter: bool = True) -> Callable[[Any], dict | None]:
    """``op(sink)`` for ``ProcessRegistry._stdin_op``: judge the lines *data* finishes on *sink*, then
    run ``write(sink)``. Returns the refusal as the process-tool result, with nothing written, when
    the check refuses. ``data=None`` is the end of input (close): it finishes the kept line.
    ``cr_is_enter``: a carriage return ends the reader's line (a PTY); on a pipe it is a character."""
    def op(sink: Any) -> dict | None:
        with _lines_guard:
            line = _lines.setdefault(sink, _Line())
        with line.lock:
            judged, kept = _plan(line.kept, data, cr_is_enter)
            for text in judged:
                if (refusal := _refusal(text, cr_is_enter)) is not None:
                    if line.kept:
                        refusal["note"] = (f"{len(line.kept)} characters sent earlier without a line end are still "
                                           "typed into the process and are checked again with whatever ends that line; kill the process to drop them.")
                    return refusal
            write(sink)
            line.kept = "" if getattr(sink, "closed", False) else kept  # a closed pipe holds no line
        return None
    return op


def _plan(kept: str, data: str | None, cr_is_enter: bool) -> tuple[list[str], str]:
    """``(texts to judge, text kept afterwards)`` for *data* arriving after *kept*."""
    if data is None:
        return [kept], kept  # a PTY stays open after its end-of-input, and a shell there keeps the line
    typed, start = kept + data, len(kept)
    upto = max(typed.rfind(c, start) for c in "\n\r" + _EOF) + 1  # just past the last point a reader is handed the text
    rest = typed[_line_start(typed, start, "\n\r" if cr_is_enter else "\n"):]
    if len(rest) > MAX_KEPT_CHARS:
        upto, rest = len(typed), rest[-(MAX_KEPT_CHARS // 2):]
    if not upto:
        return [], rest
    return ([typed[:upto], typed[start:upto]] if kept else [typed[:upto]]), rest


def _line_start(typed: str, start: int, ends: str) -> int:
    """Where the reader's unfinished line starts in *typed*: just past the last of *ends* at or after
    *start* that no backslash continues (an odd run of backslashes before it), else 0."""
    for at in range(len(typed) - 1, start - 1, -1):
        if typed[at] not in ends:
            continue
        before = at - 1 if typed[at] == "\n" and typed[at - 1:at] == "\r" else at
        backslashes = 0
        while backslashes < before and typed[before - backslashes - 1] == "\\":
            backslashes += 1
        if backslashes % 2 == 0:
            return at + 1
    return 0


def _refusal(text: str, cr_is_enter: bool) -> dict | None:
    """The process-tool result when the command check refuses *text*, else None."""
    if cr_is_enter:  # the check reads lines as a terminal command has them
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    command = text.replace(_EOF, "").strip("\r\n")
    if not command:
        return None
    # health: allow PLC0415 -- measured: approval.gate adds 0.1-0.2 s to an import of the process registry, which most processes load without ever checking a command
    from approval.gate import check_dangerous_command
    # health: allow PLC0415 -- loaded with approval.gate, see above
    from approval.detection.patterns import _command_parser_limit_exceeded

    # All of the text when the check can read it. Text it would refuse unread goes in overlapping
    # windows instead: whatever fits half a window is whole in one of them.
    half = _WINDOW_CHARS // 2
    windows = ((command[at:at + _WINDOW_CHARS] for at in range(0, max(len(command) - half, 1), half))
               if _command_parser_limit_exceeded(command) else [command])
    for window in windows:
        # A stdin sink is a host PTY or pipe: only ``spawn_local`` / ``adopt_local`` sessions have one.
        approval = check_dangerous_command(window, "local")
        if not approval.get("approved"):
            break
    else:
        return None
    result = {"status": approval.get("status") or "blocked",
              "error": approval.get("message") or "Process stdin rejected by approval policy"}
    if approval.get("user_summary"):
        result["user_summary"] = approval["user_summary"]
    return result
