"""What a stdio MCP server logged about a tool call that failed with no reason over the wire.

The MCP SDK answers a tool that crashed with only ``Error executing tool <name>``: by design nothing
from the exception reaches the client, and the server logs the traceback to its stderr, which Hermes
copies into ``logs/mcp-stderr.log`` (one file for every server of the profile) while keeping each
server's own recent stderr. A caller that must show the user why a read failed (the awareness
watcher's broken-account notice, ``hermes connectors call``) marks that server's stderr before the call and asks
for the exception line it wrote after the mark, redacted as every log line is.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

from agent.redact import redact_sensitive_text
from tools.mcp.transport import server_stderr

__all__ = ["BARE_TOOL_ERROR", "StderrMark", "logged_cause", "stderr_mark"]

# The whole text of a crash the SDK reports: no reason follows the tool name.
BARE_TOOL_ERROR = re.compile(r"^Error executing tool \S+$")
_STAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} ")
_EXCEPTION = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Fault)): (.+)$")
# The SDK's own wrappers around the real exception.
_WRAPPERS = frozenset({"UnexpectedToolError", "ToolError", "mcp.server.mcpserver.exceptions.UnexpectedToolError"})
_MAX_CHARS = 400


@dataclass(frozen=True)
class StderrMark:
    """Where ``server``'s stderr stood: which capture (one per server process) and how far into it."""

    server: str
    capture: Optional[object]
    received: int


def stderr_mark(server: str) -> StderrMark:
    """A mark on stdio server ``server``'s stderr before a call."""
    tee = server_stderr(server)
    return StderrMark(server, tee, tee.received if tee is not None else 0)


def _cause(text: str) -> Optional[str]:
    lines = [_STAMP.sub("", line).strip() for line in text.splitlines()]
    found: Optional[str] = None
    for index, line in enumerate(lines):
        match = _EXCEPTION.match(line)
        if not match or match.group(1) in _WRAPPERS:
            continue
        # A rich traceback wraps a long message over the following lines, up to a blank one.
        rest = []
        for follow in lines[index + 1:]:
            if not follow or follow[0] in "│╭╰─" or _EXCEPTION.match(follow):
                break
            rest.append(follow)
        found = " ".join([line, *rest])
    return found


def logged_cause(mark: StderrMark, *, wait_s: float = 0.5) -> Optional[str]:
    """The last exception the marked server logged after ``mark`` (the SDK's wrappers skipped),
    redacted; None when it logged nothing. Read from that server's own stderr, never the shared log
    another server writes into too; a server restarted during the call (a new capture) is read from
    its start. Waits up to ``wait_s`` for its stderr copy to catch up."""
    tee = server_stderr(mark.server)
    if tee is None:
        return None
    start = mark.received if tee is mark.capture else 0
    deadline = time.monotonic() + wait_s
    while not (cause := _cause(tee.since(start))) and time.monotonic() < deadline:
        time.sleep(0.05)
    if not cause:
        return None
    cause = redact_sensitive_text(cause)
    return cause if len(cause) <= _MAX_CHARS else cause[:_MAX_CHARS] + " [...]"
