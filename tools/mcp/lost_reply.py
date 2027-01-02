"""Whether a failed ``tools/call`` was sent and its reply lost, so the tool may have run anyway.

Separate from ``errors`` and ``call_failures``: a process that outlives ``hermes update`` keeps those in
memory and loads ``handlers`` from the new files, so a name added to them would fail its next MCP call.
"""

from typing import Optional

from tools.mcp.errors import _iter_exception_nodes, _optional_types

LOST_REPLY_MSG = (
    "This write-capable call to MCP server '{s}' was sent, but its reply was lost ({why}). The outcome is UNKNOWN: "
    "the operation may already have taken effect. Hermes did NOT send it again, to avoid doing it twice. Check "
    "whether it took effect (e.g. with a read-only tool) before calling it again.")

# Codes the MCP SDK puts on errors it writes itself when no usable reply arrived. A server may use the
# same codes, so each also needs the SDK's own words (mcp.client.streamable_http,
# mcp.shared.jsonrpc_dispatcher).
_CONNECTION_CLOSED, _REQUEST_TIMEOUT, _INTERNAL_ERROR, _PARSE_ERROR = -32000, -32001, -32603, -32700


def written_by_server(node: BaseException) -> bool:
    """True when *node* is a JSON-RPC error the server wrote. The SDK writes one itself when a request's transport
    closed; servers use that code for their own errors too, so only the closure's own words count as one."""
    error = getattr(node, "error", None)
    code, words = getattr(error, "code", None), str(getattr(error, "message", "")).strip().lower()
    return code is not None and not (
        code == _CONNECTION_CLOSED and ("connection closed" in words or words.startswith("sse stream ")))


def answered_by_server(exc: BaseException) -> bool:
    """True when *exc* carries an error the server wrote: the transport is alive, whatever the text says."""
    return any(map(written_by_server, _iter_exception_nodes(exc)))


def reply_lost(exc: BaseException, status: Optional[int]) -> bool:
    """True when *exc* says no answer to a sent request arrived. *status* is the last HTTP status its
    response carried: a 4xx is a refusal, while a 5xx may come from a proxy after the server ran the call.
    An error the server wrote itself is an answer."""
    if status is not None and 400 <= status < 500:
        return False
    no_answer = (TimeoutError, InterruptedError, BrokenPipeError,
                 *_optional_types("anyio", "BrokenResourceError", "ClosedResourceError", "EndOfStream"))
    for node in _iter_exception_nodes(exc):
        if isinstance(node, no_answer):
            return True
        error = getattr(node, "error", None)
        code, words = getattr(error, "code", None), str(getattr(error, "message", "") or node).strip().lower()
        if ((code == _REQUEST_TIMEOUT and words.startswith("request ") and words.endswith(" timed out"))
                or (code == _CONNECTION_CLOSED and (words == "connection closed" or words.startswith("sse stream ")))
                or (code == _PARSE_ERROR and words.startswith("failed to parse "))
                or (code == _INTERNAL_ERROR and words == "server returned an error response" and (status or 0) >= 500)):
            return True
    return False
