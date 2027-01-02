"""Reads an MCP reply that a stdio server printed on the same line as other text.

Stdio MCP is one JSON-RPC message per line. A server that writes to stdout without a newline (a Go
logger, ``print("Loading... ", end="")``) glues that text onto its next reply. The SDK cannot parse
the line and drops it, so the request it answered waits for its full timeout: the server never
connects, or a tool call that worked is reported as "outcome unknown".

The SDK hands the unparsed line to the reader inside its ``ValidationError``. ``recover_replies``
wraps that reader and puts the reply back. Only a *reply* (an ``id`` plus ``result`` or ``error``) is
recovered: a server that logs the messages it receives must not turn its own log into requests. A
recovered reply also yields to a later one with the same id, so a logged copy never replaces the answer.
"""

import json
import logging
import re
from collections import deque

logger = logging.getLogger("tools.mcp.client")

_OBJECT_START = re.compile(r"\{\s*\"")
_DECODER = json.JSONDecoder()
# How long a recovered reply waits for a proper one with the same id. A server that has already sent a
# proper reply gets longer: there the embedded one is most likely a logged copy.
_REAL_REPLY_GRACE_S = 0.25
_CLEAN_SERVER_GRACE_S = 2.0


def _reply_in(line: str):
    """The JSON-RPC reply embedded in *line*, or None. The last one wins: a server that logs the reply
    it is about to send prints the real one after it."""
    if '"jsonrpc"' not in line:  # ordinary log text: no scan
        return None
    found, pos = None, 0
    while match := _OBJECT_START.search(line, pos):
        try:
            value, pos = _DECODER.raw_decode(line, match.start())
        except ValueError:
            pos = match.start() + 1
            continue
        if (value.get("jsonrpc") == "2.0" and value.get("id") is not None and "method" not in value
                and ("result" in value or "error" in value)):
            found = value
    return found


def _unparsed_line(exc: Exception) -> str:
    """The raw stdout line in the SDK's "not JSON" error; empty for any other error."""
    try:
        details = exc.errors()  # ty: ignore[unresolved-attribute]  # pydantic ValidationError
        return details[0]["input"] if details[0]["type"] == "json_invalid" else ""
    except (AttributeError, IndexError, KeyError, TypeError):
        return ""


def _is_reply_to(item, reply_id) -> bool:
    message = getattr(item, "message", None)
    return getattr(message, "id", None) == reply_id and not hasattr(message, "method")


class _ReplyRecoveringStream:
    """The SDK's read stream, with a dropped line replaced by the reply found inside it."""

    def __init__(self, stream, server_name: str):
        self._stream, self._server_name, self._warned = stream, server_name, False
        self._ahead: deque = deque()  # raw items read while a recovered reply was on hold
        self._replies_cleanly = False

    def __getattr__(self, name):  # ``last_context`` and whatever else the SDK reads
        return getattr(self._stream, name)

    def _recovered(self, item):
        """The ``SessionMessage`` found inside an unparsed line, or None."""
        reply = _reply_in(_unparsed_line(item)) if isinstance(item, Exception) else None
        if reply is None:
            return None
        from mcp.shared.message import SessionMessage  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        from mcp_types import jsonrpc_message_adapter  # health: allow PLC0415 -- keep mcp SDK lazy on startup
        try:
            return SessionMessage(jsonrpc_message_adapter.validate_python(reply, by_name=False))
        except ValueError:
            return None

    async def receive(self):
        item = self._ahead.popleft() if self._ahead else await self._stream.receive()
        recovered = self._recovered(item)
        if recovered is not None:
            return await self._settle(recovered)
        message = getattr(item, "message", None)
        self._replies_cleanly |= getattr(message, "id", None) is not None and not hasattr(message, "method")
        return item

    async def _settle(self, recovered):
        """Hold *recovered* briefly. A server that logs a (possibly redacted) copy of its reply prints the
        real one right after: the later one is the answer and the copy is dropped."""
        import anyio  # health: allow PLC0415 -- comes with the lazily loaded mcp SDK
        reply_id, unread, self._ahead = recovered.message.id, self._ahead, deque()
        superseded = False
        with anyio.move_on_after(_CLEAN_SERVER_GRACE_S if self._replies_cleanly else _REAL_REPLY_GRACE_S):
            while True:
                try:
                    item = unread.popleft() if unread else await self._stream.receive()
                except (anyio.EndOfStream, anyio.ClosedResourceError):
                    break  # the server is gone; the next read reports it
                if _is_reply_to(item, reply_id):
                    self._replies_cleanly = True
                    self._ahead.extend((item, *unread))  # progress messages sent before it stay before it
                    superseded = True
                    break
                later = self._recovered(item)
                if later is not None and _is_reply_to(later, reply_id):
                    recovered = later
                else:
                    self._ahead.append(item)
        if superseded:  # outside the deadline: the next item may itself have to wait for its real reply
            return await self.receive()
        self._replies_cleanly = False
        if not self._warned:
            self._warned = True
            logger.warning(
                "MCP server '%s' prints text to stdout on the same line as its replies; Hermes reads the reply "
                "and skips the text. The server should log to stderr.", self._server_name)
        return recovered

    def __aiter__(self):
        return self

    async def __anext__(self):
        import anyio  # health: allow PLC0415 -- comes with the lazily loaded mcp SDK
        try:
            return await self.receive()
        except anyio.EndOfStream:
            raise StopAsyncIteration from None

    async def __aenter__(self):
        await self._stream.__aenter__()
        return self

    async def __aexit__(self, *exc_info):
        return await self._stream.__aexit__(*exc_info)


def recover_replies(stream, server_name: str) -> _ReplyRecoveringStream:
    return _ReplyRecoveringStream(stream, server_name)
