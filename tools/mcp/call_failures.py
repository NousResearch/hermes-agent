"""What one MCP call's failure says: its root cause plus the HTTP rejection recorded behind it.

Separate from ``errors``: a v1.0.8 process that outlives ``hermes update`` keeps ``errors`` in memory and loads
``handlers`` from the new files on its first MCP lookup, so names (or parameters) added to ``errors`` would fail it.
"""

import asyncio
import contextvars
from typing import Optional

from tools.mcp.models import _exc_str, _sanitize_error

# Same per-call scoping for the rejection detail (status/method/URL/body head) behind a non-2xx, so a
# tools/call failure can name what the server actually said instead of only the SDK's opaque -32603.
_TOOL_CALL_REJECTIONS: contextvars.ContextVar[Optional[dict]] = contextvars.ContextVar(
    "mcp_tool_call_rejections", default=None)
# Set while an idle connection's keepalive runs: the request that may renew a sign-in before it expires.
_KEEPALIVE_PROBE: contextvars.ContextVar[bool] = contextvars.ContextVar("mcp_keepalive_probe", default=False)


def _unwrap_exception_group(exc: BaseException) -> BaseException:
    """Root-cause leaf of anyio ``(Base)ExceptionGroup`` wrappers (group ``str()`` is opaque). A
    ``KeyboardInterrupt``/``SystemExit`` leaf anywhere is re-raised, never flattened into a loggable
    error; a non-cancellation leaf is preferred over the ``CancelledError`` noise anyio sprays on siblings."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        leaf = exc.split((KeyboardInterrupt, SystemExit))[0]
        if leaf is not None:
            while isinstance(leaf, BaseExceptionGroup) and leaf.exceptions:
                leaf = leaf.exceptions[0]
            raise leaf
        exc = next((sub for sub in exc.exceptions if not _contains_only_cancellation(sub)), exc.exceptions[0])
    return exc


def _contains_only_cancellation(exc: BaseException) -> bool:
    """True if ``exc`` is (or a group containing only) CancelledError."""
    if isinstance(exc, BaseExceptionGroup):
        return all(_contains_only_cancellation(sub) for sub in exc.exceptions)
    return isinstance(exc, asyncio.CancelledError)


def _http_rejection_detail(exc: BaseException, rejection: Optional[dict]) -> str:
    """`` (HTTP <status> from <method> <url>: <body head>)`` when *exc*'s root is the SDK's opaque
    ``-32603 Server returned an error response`` and the recorder saw the rejection behind it, else
    ``""`` — the status and the server's own words never reach that exception on their own."""
    if not rejection:
        return ""
    root = _unwrap_exception_group(exc)
    opaque = (getattr(getattr(root, "error", None), "code", None) == -32603
              and "server returned an error response" in str(root).lower())
    if not opaque:
        return ""
    detail = f"HTTP {rejection['status']} from {rejection['method']} {rejection['url']}"
    if rejection.get("body"):
        detail += f": {rejection['body']}"
    return f" ({detail})"


def _mcp_call_failed_message(exc: BaseException, rejection: Optional[dict] = None) -> str:
    """Generic tool-error text naming the group root cause: the transport's TaskGroup wrapper ``str()`` is
    "unhandled errors in a TaskGroup (1 sub-exception)", which tells the model nothing. When this call's
    recorded HTTP rejection sits behind an opaque -32603, its status and body head are appended so a
    quota/auth/outage answer is not mistaken for a connectivity failure."""
    root = _unwrap_exception_group(exc)
    return _sanitize_error(
        f"MCP call failed: {type(root).__name__}: {_exc_str(root)}{_http_rejection_detail(exc, rejection)}")
