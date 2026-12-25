"""The terminal command check for text sent to a background process's stdin.

``terminal()`` checks the command that starts a process. A shell or interpreter started that way
reads further commands from its stdin, so text sent there with ``process_manage`` gets the same
check as a ``terminal`` command (``approval.gate.check_dangerous_command``: deny rules, the hardline
floor, the approval prompt, the unattended modes) before it is written.

The check wraps the write itself (``ProcessRegistry._stdin_op`` calls it with the PTY or pipe it is
about to use), so nobody is asked about a process that has exited or has no stdin.

It judges finished lines, not single calls. Text that ends no line is written and kept, per sink,
as the start of the next judgment. A line is judged when it ends: at a newline or carriage return,
at an end-of-input character, or when stdin is closed. Only a line end drops the kept text: after
an end-of-input character a shell goes on reading the same line. A line that follows kept text is judged
twice, with that text and on its own: a key in between may have cleared what was typed, and keys
are not modelled. A refused call writes nothing and keeps what was kept (the process still holds
it), so a later call cannot finish the same line unjudged.

At most ``MAX_KEPT_CHARS`` of an unfinished line are kept. Text that would pass that is judged as
if the line ended there and its last half stays as the start of the next judgment, so a longer
line is judged in overlapping parts.

Not modelled: what a terminal or a line editor makes of control characters and editing keys, state
a program keeps from one line to the next, and input a program acts on before a line ends.
"""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Half of the longest separator-free text the command check reads (4,096 characters): kept text
# plus an ordinary call still fits one judgment.
MAX_KEPT_CHARS = 2048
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


def checked(write: Callable[[Any], None], data: str | None = None) -> Callable[[Any], dict | None]:
    """``op(sink)`` for ``ProcessRegistry._stdin_op``: judge the lines *data* finishes on *sink*, then
    run ``write(sink)``. Returns the refusal as the process-tool result, with nothing written, when
    the check refuses. ``data=None`` is the end of input (close): it finishes the kept line."""
    def op(sink: Any) -> dict | None:
        with _lines_guard:
            line = _lines.setdefault(sink, _Line())
        with line.lock:
            judged, kept = _plan(line.kept, data)
            for text in judged:
                if (refusal := _refusal(text)) is not None:
                    if line.kept:
                        refusal["note"] = (f"{len(line.kept)} characters sent earlier without a line end are still "
                                           "typed into the process and are checked again with whatever ends that line; kill the process to drop them.")
                    return refusal
            write(sink)
            line.kept = kept
        return None
    return op


def _plan(kept: str, data: str | None) -> tuple[list[str], str]:
    """``(texts to judge, text kept afterwards)`` for *data* arriving after *kept*."""
    if data is None:
        return [kept], ""
    end = max(data.rfind("\n"), data.rfind("\r")) + 1  # just past the last line end
    upto = max(end, data.rfind(_EOF) + 1)  # just past the last point a reader is handed the text
    rest = data[end:] if end else kept + data
    if len(rest) > MAX_KEPT_CHARS:
        upto, rest = len(data), rest[-(MAX_KEPT_CHARS // 2):]
    if not upto:
        return [], rest
    return ([kept + data[:upto], data[:upto]] if kept else [data[:upto]]), rest


def _refusal(text: str) -> dict | None:
    """The process-tool result when the command check refuses *text*, else None."""
    # Enter on a PTY is a carriage return; the check reads lines as a terminal command has them.
    command = text.replace("\r\n", "\n").replace("\r", "\n").replace(_EOF, "").strip("\n")
    if not command:
        return None
    # health: allow PLC0415 -- measured: approval.gate adds 0.1-0.2 s to an import of the process registry, which most processes load without ever checking a command
    from approval.gate import check_dangerous_command

    # A stdin sink is a host PTY or pipe: only ``spawn_local`` / ``adopt_local`` sessions have one.
    approval = check_dangerous_command(command, "local")
    if approval.get("approved"):
        return None
    result = {"status": approval.get("status") or "blocked",
              "error": approval.get("message") or "Process stdin rejected by approval policy"}
    if approval.get("user_summary"):
        result["user_summary"] = approval["user_summary"]
    return result
