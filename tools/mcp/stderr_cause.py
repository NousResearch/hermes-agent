"""What a stdio MCP server logged about a tool call that failed with no reason over the wire.

The MCP SDK answers a tool that crashed with only ``Error executing tool <name>``: by design nothing
from the exception reaches the client, and the server logs the traceback to its stderr, which Hermes
copies into ``logs/mcp-stderr.log``. A caller that must show the user why a read failed (the awareness
watcher's broken-account notice, ``hermes connectors call``) marks the log before the call and asks
for the exception line the server wrote after it, redacted as every log line is.
"""

from __future__ import annotations

import os
import re
import time
from typing import Optional

from agent.redact import redact_sensitive_text
from tools.mcp.transport import _get_mcp_stderr_log

__all__ = ["BARE_TOOL_ERROR", "logged_cause", "stderr_mark"]

# The whole text of a crash the SDK reports: no reason follows the tool name.
BARE_TOOL_ERROR = re.compile(r"^Error executing tool \S+$")
_STAMP = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3} ")
_EXCEPTION = re.compile(r"^([A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt|Fault)): (.+)$")
# The SDK's own wrappers around the real exception.
_WRAPPERS = frozenset({"UnexpectedToolError", "ToolError", "mcp.server.mcpserver.exceptions.UnexpectedToolError"})
_MAX_CHARS = 400


def _log_path() -> Optional[str]:
    path = getattr(_get_mcp_stderr_log(), "name", None)
    return path if isinstance(path, str) and path != os.devnull and os.path.exists(path) else None


def stderr_mark() -> int:
    """The shared stderr log's size now (0 when there is no log)."""
    path = _log_path()
    return os.path.getsize(path) if path else 0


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


def logged_cause(mark: int, *, wait_s: float = 0.5) -> Optional[str]:
    """The last exception the servers logged after ``mark`` (the SDK's wrappers skipped), redacted;
    None when nothing was logged. Waits up to ``wait_s`` for the stderr copy to catch up."""
    path = _log_path()
    if not path:
        return None
    deadline = time.monotonic() + wait_s
    while True:
        with open(path, "rb") as raw:
            raw.seek(mark)
            cause = _cause(raw.read().decode("utf-8", "replace"))
        if cause or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    if not cause:
        return None
    cause = redact_sensitive_text(cause)
    return cause if len(cause) <= _MAX_CHARS else cause[:_MAX_CHARS] + " [...]"
