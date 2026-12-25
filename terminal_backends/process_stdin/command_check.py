"""The terminal command check for text sent to a background process's stdin.

``terminal()`` checks the command that starts a process. A shell or interpreter started that way
reads further commands from its stdin, so text sent there with ``process_manage`` gets the same
check as a ``terminal`` command (``approval.gate.check_dangerous_command``: deny rules, the hardline
floor, the approval prompt, the unattended modes) before it is written.

The check wraps the write itself (``ProcessRegistry._stdin_op`` calls it with the PTY or pipe it is
about to use), so nobody is asked about a process that has exited or has no stdin.
"""

from __future__ import annotations

from collections.abc import Callable


def checked(write: Callable[[object], None], data: str) -> Callable[[object], dict | None]:
    """``op(sink)`` for ``ProcessRegistry._stdin_op``: check *data*, then run ``write(sink)``.
    Returns the refusal as the process-tool result, with nothing written, when the check refuses."""
    def op(sink: object) -> dict | None:
        if (refusal := _refusal(data)) is not None:
            return refusal
        write(sink)
        return None
    return op


def _refusal(text: str) -> dict | None:
    """The process-tool result when the command check refuses *text*, else None."""
    # Enter on a PTY is a carriage return; the check reads lines as a terminal command has them.
    command = text.replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    if not command:
        return None
    # Imported on the first checked write: the registry is imported by processes that never check a command.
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
