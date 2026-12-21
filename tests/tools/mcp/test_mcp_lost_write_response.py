"""A write-capable tools/call that was sent but whose answer was lost is reported ``outcome_uncertain`` and
never re-sent. A server's own answer keeps its error: any HTTP status of 300 or more (even when its body
never arrives), or a complete JSON-RPC error, even -32000 over HTTP 200. Reads keep the ordinary failure,
and so does a call that never left.

The evidence is the real wire: each case sends a real ``tools/call`` POST through an httpx/httpx2
``AsyncClient`` built from Hermes's own request hook, response hook and body-cap transport, against a
scripted ``MockTransport``. The tools/call handler and ``_dispatch`` are real; only what the SDK raises
after the POST is scripted."""

from __future__ import annotations

import asyncio
import importlib
import importlib.util
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from tools.mcp import handlers
from tools.mcp import models as mcp_models
from tools.mcp.errors import _clear_prior_rpc_status, _make_http_rejection_recorder, _make_mcp_body_cap_transport

HTTPX_MODULES = [m for m in ("httpx", "httpx2") if importlib.util.find_spec(m) is not None]
URL = "https://mcp.example.com/mcp"
VALIDATION = b'{"jsonrpc":"2.0","id":3,"error":{"code":-32000,"message":"Validation failed"}}'


class _McpError(Exception):
    """What the SDK raises for a JSON-RPC error: the server's own, or its synthesized closure."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.error = SimpleNamespace(code=code, message=message)


def _body(httpx_mod, chunks: list, end=None):
    """A response body: ``chunks``, then ``end``: None (complete), an exception (cut off), or "hang"."""

    class _Body(httpx_mod.AsyncByteStream):
        async def __aiter__(self):
            for chunk in chunks:
                yield chunk
            if end == "hang":
                await asyncio.Event().wait()  # never set: the server never finishes; the loop times out
            elif end is not None:
                raise end

        async def aclose(self):
            pass

    return _Body()


def _server(httpx_mod, kind: str):
    """The scripted server for one POST: (MockTransport handler, what the SDK raises after it)."""
    sse, js = {"content-type": "text/event-stream"}, {"content-type": "application/json"}
    closed = _McpError("SSE stream ended without a response", -32000)  # the SDK's synthesized closure
    server_says = _McpError("Validation failed", -32000)
    replies = {
        "sse-cut-off": (200, sse, [b": ping\n\n"], httpx_mod.RemoteProtocolError("peer closed connection"), closed),
        "json-200-server-32000": (200, js, [VALIDATION], None, server_says),
        "sse-200-server-32000": (200, sse, [b"event: message\ndata: " + VALIDATION + b"\n\n"], None, server_says),
        "sse-hangs": (200, sse, [b": ping\n\n"], "hang", None),
        "403-stalled-body": (403, js, [], "hang", None),
        "503-stalled-body": (503, js, [], "hang", None),
        "403-json-rpc-error": (403, js, [b'{"jsonrpc":"2.0","id":3,"error":{"code":-32001,"message":"no scope"}}'],
                               None, _McpError("no scope", -32001)),
    }
    if kind in replies:
        status, headers, chunks, end, raised = replies[kind]

        async def handler(_request):
            return httpx_mod.Response(status, headers=headers, stream=_body(httpx_mod, chunks, end))
        return handler, raised
    error = {"no-headers": httpx_mod.RemoteProtocolError("server disconnected without sending a response"),
             "write-timeout": httpx_mod.WriteTimeout("timed out writing the request")}[kind]

    async def failing(_request):
        raise error
    return failing, None


def _wire(monkeypatch, httpx_mod, kind: str, *, write: bool, before_send=None) -> list:
    """Real handler and _dispatch on an HTTP server double. ``before_send``: raised (or "hang") inside
    the call scope, before any POST. Returns the tools/call requests that left."""
    sent: list[str] = []

    @asynccontextmanager
    async def _scope(*_a, **_k):
        if before_send == "hang":
            await asyncio.Event().wait()  # queued on the session/lock past the timeout
        elif before_send is not None:
            raise before_send
        yield

    async def _count(_request):
        sent.append("tools/call")

    async def _call_tool(*_a, **_k):
        handler, raised = _server(httpx_mod, kind)
        transport = _make_mcp_body_cap_transport(httpx_mod, httpx_mod.MockTransport(handler))
        hooks = {"request": [_clear_prior_rpc_status, _count], "response": [_make_http_rejection_recorder({})]}
        async with httpx_mod.AsyncClient(transport=transport, event_hooks=hooks) as client:
            async with client.stream("POST", URL, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                        "params": {"name": "write_item"}}) as response:
                async for _ in response.aiter_bytes():
                    pass
        raise raised or AssertionError("the server answered; the SDK would have returned a result")

    server = SimpleNamespace(name="lostw", _is_http=lambda: True)
    safety = handlers.RetrySafety.UNSAFE_NO_REPLAY if write else handlers.RetrySafety.SAFE_READ_ONLY
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_a, **_k: safety)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout: (server, None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda *_a, **_k: None)
    # The MCP loop's own timeout is the builtin TimeoutError runtime._run_on_mcp_loop raises.
    monkeypatch.setattr(handlers, "_run_admitted",
                        lambda name, srv, call, timeout: asyncio.run(asyncio.wait_for(call(), 0.3)))
    return sent


@asynccontextmanager
async def _noop(*_a, **_k):
    yield


@pytest.fixture
def strikes(monkeypatch):
    bumped: list[str] = []
    monkeypatch.setattr(mcp_models, "_bump_server_error", bumped.append)
    return bumped


def _call(monkeypatch, httpx_name: str, kind: str, *, write=True, before_send=None):
    mod = importlib.import_module(httpx_name)
    if before_send == "remote-protocol-error":
        before_send = mod.RemoteProtocolError("closed before dispatch")
    sent = _wire(monkeypatch, mod, kind, write=write, before_send=before_send)
    return json.loads(handlers._make_tool_handler("lostw", "write_item", 5.0)({})), sent


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize(("kind", "write", "uncertain", "status"), [
    ("sse-cut-off", True, True, None),
    ("no-headers", True, True, None),
    ("write-timeout", True, True, None),
    ("sse-hangs", True, True, None),  # the loop's TimeoutError after the request went out
    ("json-200-server-32000", True, False, None),
    ("sse-200-server-32000", True, False, None),
    ("403-stalled-body", True, False, 403),  # the status at the headers, then the loop timed out
    ("503-stalled-body", True, False, 503),
    ("403-json-rpc-error", True, False, 403),
    ("sse-cut-off", False, False, None),  # reads keep the ordinary failure
    ("sse-hangs", False, False, None),
])
def test_a_sent_write_whose_answer_is_lost_is_uncertain(monkeypatch, strikes, httpx_name, kind, write, uncertain,
                                                        status) -> None:
    payload, sent = _call(monkeypatch, httpx_name, kind, write=write)
    assert bool(payload.get("outcome_uncertain")) is uncertain, payload
    assert payload.get("http_status") == status, payload
    assert sent == ["tools/call"]  # sent once, never replayed
    assert strikes == ["lostw"]  # one breaker strike, as for any failed call
    if kind.endswith("server-32000"):
        assert "Validation failed" in payload["error"]  # the server's own words survive


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize("before_send", ["hang", "remote-protocol-error"])
def test_nothing_sent_is_not_uncertain(monkeypatch, strikes, httpx_name, before_send) -> None:
    """Queued past the timeout, or a transport error before the POST: zero sends, ordinary failure."""
    payload, sent = _call(monkeypatch, httpx_name, "sse-cut-off", before_send=before_send)
    assert sent == [] and payload.get("outcome_uncertain") is None, payload


def test_a_stale_context_does_not_make_a_server_answer_lost() -> None:
    """A retry raised while the first failure was being handled carries it as ``__context__``; only the
    cause chain counts, so the server's complete -32000 stays its answer."""
    final: BaseException | None = None
    try:
        raise TimeoutError("the first attempt timed out")
    except TimeoutError:
        try:
            raise _McpError("Validation failed", -32000)
        except _McpError as server_answer:
            final = server_answer
    assert isinstance(final.__context__, TimeoutError)
    answered = handlers._AttemptWire(http=True, sent=True, status=200, cut_off=False)
    assert handlers._answer_lost(final, answered) is False
    assert handlers._answer_lost(TimeoutError("loop timeout"), answered) is True


def test_stdio_keeps_a_server_32000_and_still_flags_the_loop_timeout() -> None:
    """No HTTP hooks on stdio: a -32000 is the server's (or the session's) word, not wire evidence."""
    stdio = handlers._AttemptWire(http=False, sent=True)
    assert handlers._answer_lost(_McpError("Validation failed", -32000), stdio) is False
    assert handlers._answer_lost(TimeoutError("loop timeout"), stdio) is True
    assert handlers._answer_lost(TimeoutError("loop timeout"), handlers._AttemptWire(http=False, sent=False)) is False
