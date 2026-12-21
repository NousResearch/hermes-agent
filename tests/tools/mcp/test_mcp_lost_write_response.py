"""A write-capable tools/call that was sent but whose answer was lost (the stream ended without a
response, a transport error mid-response, or the MCP loop's own timeout after dispatch) is reported
``outcome_uncertain`` and never re-sent. A recorded HTTP status is the server's answer and keeps its
error; reads, and a timeout before the request went out, keep the ordinary failure.

Runs the real tools/call handler and ``_dispatch``; only the transport is scripted."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from tools.mcp import handlers
from tools.mcp import models as mcp_models
from tools.mcp.errors import _make_http_rejection_recorder


class _McpError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.error = SimpleNamespace(code=code)


async def _stream_ended() -> None:
    raise _McpError("SSE stream ended without a response", -32000)  # the SDK's CONNECTION_CLOSED


async def _remote_protocol_error() -> None:
    raise httpx.RemoteProtocolError("peer closed connection without sending complete message body")


async def _recorded(status: int, code: int) -> None:
    request = httpx.Request("POST", "https://mcp.example.com/mcp",
                            json={"jsonrpc": "2.0", "id": 3, "method": "tools/call"})
    await _make_http_rejection_recorder({})(httpx.Response(status, request=request, content=b'{"error": "x"}'))
    raise _McpError("Server returned an error response", code)


async def _hangs() -> None:
    await asyncio.Event().wait()  # never set: the server never answers; the loop's timeout cancels it


def _wire(monkeypatch, attempt, *, write: bool, block_before_dispatch: bool = False) -> list:
    """Real handler and _dispatch; the loop's timeout is a short asyncio.wait_for (the same builtin
    TimeoutError runtime._run_on_mcp_loop raises). Returns the list of tools/call sends."""
    sent: list[str] = []

    @asynccontextmanager
    async def _scope(*_a, **_k):
        if block_before_dispatch:
            await asyncio.Event().wait()  # queued on the session/lock: the request never goes out
        yield

    async def _call_tool(*_a, **_k):
        sent.append("tools/call")
        return await attempt()

    server = SimpleNamespace(name="lostw")
    safety = handlers.RetrySafety.UNSAFE_NO_REPLAY if write else handlers.RetrySafety.SAFE_READ_ONLY
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_a, **_k: safety)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout: (server, None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _scope if block_before_dispatch else _noop)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda *_a, **_k: None)
    monkeypatch.setattr(handlers, "_run_admitted",
                        lambda name, srv, call, timeout: asyncio.run(asyncio.wait_for(call(), 0.2)))
    return sent


@asynccontextmanager
async def _noop(*_a, **_k):
    yield


@pytest.fixture
def strikes(monkeypatch):
    bumped: list[str] = []
    monkeypatch.setattr(mcp_models, "_bump_server_error", bumped.append)
    return bumped


@pytest.mark.parametrize(("attempt", "write", "uncertain"), [
    (_stream_ended, True, True),
    (_remote_protocol_error, True, True),
    (_hangs, True, True),  # the loop's TimeoutError after the request went out
    (_stream_ended, False, False),
    (_hangs, False, False),
    (lambda: _recorded(400, -32000), True, False),  # TS session gate: same code, but the server answered
    (lambda: _recorded(503, -32603), True, False),
    (lambda: _recorded(403, -32603), True, False),
], ids=["write-stream-ended", "write-transport-error", "write-timeout-after-dispatch", "read-stream-ended",
        "read-timeout", "write-400-same-code", "write-503", "write-403"])
def test_a_sent_write_whose_answer_is_lost_is_uncertain(monkeypatch, strikes, attempt, write, uncertain) -> None:
    sent = _wire(monkeypatch, attempt, write=write)
    payload = json.loads(handlers._make_tool_handler("lostw", "write_item", 5.0)({}))
    assert bool(payload.get("outcome_uncertain")) is uncertain, payload
    assert "error" in payload
    assert sent == ["tools/call"]  # never replayed
    assert strikes == ["lostw"]  # one breaker strike, as for any failed call


def test_a_timeout_before_the_request_went_out_is_not_uncertain(monkeypatch, strikes) -> None:
    sent = _wire(monkeypatch, _hangs, write=True, block_before_dispatch=True)
    payload = json.loads(handlers._make_tool_handler("lostw", "write_item", 5.0)({}))
    assert sent == [] and payload.get("outcome_uncertain") is None
    assert "TimeoutError" in payload["error"]
