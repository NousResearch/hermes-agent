"""A write-capable tools/call whose request the server fully received, but which got no answer, is
reported ``outcome_uncertain`` and never re-sent. The answer is positive evidence only: an HTTP status of
300 or more, or a JSON-RPC result/error received for this attempt, parsed the way the SDK parses it. So
heartbeats, unrelated notifications or an empty stream followed by a clean end are NOT an answer, while
a server's own -32000 (JSON, SSE, chunked or gzipped) is, and keeps its message. Reads keep the ordinary
failure, and so does a request the connection never fully took.

The wire is real: each attempt sends a ``tools/call`` POST through an httpx/httpx2 ``AsyncClient`` built
from Hermes's request hook, response hook and body-cap transport, over a scripted inner transport that
decides whether to read the request body. The tools/call handler and ``_dispatch`` are real; only what
the SDK raises after the POST is scripted."""

from __future__ import annotations

import asyncio
import gzip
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
SSE_ANSWER = b"event: message\ndata: " + VALIDATION + b"\n\n"
PROGRESS = (b'event: message\ndata: {"jsonrpc":"2.0","method":"notifications/progress",'
            b'"params":{"progressToken":1,"progress":1}}\n\n')


class _McpError(Exception):
    """What the SDK raises for a JSON-RPC error: the server's own, or its synthesized closure."""

    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.error = SimpleNamespace(code=code, message=message)


CLOSED = _McpError("SSE stream ended without a response", -32000)  # the SDK's synthesized closure
SERVER_SAYS = _McpError("Validation failed", -32000)


def _body(httpx_mod, chunks: list, end=None):
    """A response body: ``chunks``, then ``end``: None (clean end), an exception (cut off), or "hang"."""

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


async def _read_request(request) -> None:
    async for _ in request.stream:  # the server takes the whole request
        pass


def _scenario(httpx_mod, kind: str):
    """(inner transport handler, what the SDK raises after the POST) for one attempt."""
    sse, js = {"content-type": "text/event-stream"}, {"content-type": "application/json"}
    gz = gzip.compress(SSE_ANSWER)
    replies = {
        "ping-eof": (200, sse, [b": ping\n\n"], None, CLOSED),
        "notification-eof": (200, sse, [PROGRESS], None, CLOSED),
        "empty-eof": (200, sse, [], None, CLOSED),
        "sse-cut-off": (200, sse, [b": ping\n\n"], httpx_mod.RemoteProtocolError("peer closed"), CLOSED),
        "sse-hangs": (200, sse, [b": ping\n\n"], "hang", None),
        "json-200-other-id": (200, js, [VALIDATION.replace(b'"id":3', b'"id":99')], None, CLOSED),
        "json-200-server-32000": (200, js, [VALIDATION], None, SERVER_SAYS),
        "sse-chunked-server-32000": (200, sse, [b": ping\n\n", PROGRESS, SSE_ANSWER[:9], SSE_ANSWER[9:40],
                                                SSE_ANSWER[40:-1], SSE_ANSWER[-1:]], None, SERVER_SAYS),
        "sse-gzip-server-32000": (200, {**sse, "content-encoding": "gzip"}, [gz[:10], gz[10:]], None, SERVER_SAYS),
        "403-stalled-body": (403, js, [], "hang", None),
        "503-stalled-body": (503, js, [], "hang", None),
        "403-json-rpc-error": (403, js, [b'{"jsonrpc":"2.0","id":3,"error":{"code":-32001,"message":"no scope"}}'],
                               None, _McpError("no scope", -32001)),
        "auth-401": (401, js, [b'{"error":"invalid token"}'], None, "http-401"),
    }
    if kind in replies:
        status, headers, chunks, end, raised = replies[kind]

        async def handler(request):
            await _read_request(request)
            return httpx_mod.Response(status, headers=headers, stream=_body(httpx_mod, chunks, end), request=request)
        return handler, raised

    async def failing(request):
        if kind == "no-headers":  # the server took the request, then the connection dropped
            await _read_request(request)
            raise httpx_mod.RemoteProtocolError("server disconnected without sending a response")
        if kind == "connect-error":
            raise httpx_mod.ConnectError("connection refused")
        raise httpx_mod.WriteTimeout("timed out writing the request")  # "write-timeout": the body never went
    return failing, None


def _wire(monkeypatch, httpx_mod, kinds: list, *, write: bool, before_send=None) -> list:
    """Real handler and _dispatch on an HTTP server double; ``kinds`` is one scenario per attempt.
    ``before_send``: raised (or "hang") inside the call scope, before any POST. Returns the POSTs made."""
    posts: list[str] = []

    @asynccontextmanager
    async def _scope(*_a, **_k):
        if before_send == "hang":
            await asyncio.Event().wait()  # queued on the session/lock past the timeout
        elif before_send is not None:
            raise before_send
        yield

    async def _count(_request):
        posts.append("tools/call")

    class _Inner(httpx_mod.AsyncBaseTransport):
        def __init__(self, handler):
            self._handler = handler

        async def handle_async_request(self, request):
            return await self._handler(request)

    async def _call_tool(*_a, **_k):
        handler, raised = _scenario(httpx_mod, kinds.pop(0))
        transport = _make_mcp_body_cap_transport(httpx_mod, _Inner(handler))
        hooks = {"request": [_clear_prior_rpc_status, _count], "response": [_make_http_rejection_recorder({})]}
        async with httpx_mod.AsyncClient(transport=transport, event_hooks=hooks) as client:
            async with client.stream("POST", URL, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                        "params": {"name": "write_item"}}) as response:
                async for _ in response.aiter_bytes():
                    pass
                if raised == "http-401":
                    raise httpx_mod.HTTPStatusError("401", request=response.request, response=response)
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
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda *_a, **_k: server)
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", lambda *_a, **_k: True)
    # The MCP loop's own timeout is the builtin TimeoutError runtime._run_on_mcp_loop raises.
    monkeypatch.setattr(handlers, "_run_admitted",
                        lambda name, srv, call, timeout: asyncio.run(asyncio.wait_for(call(), 0.3)))
    return posts


@asynccontextmanager
async def _noop(*_a, **_k):
    yield


@pytest.fixture
def strikes(monkeypatch):
    bumped: list[str] = []
    monkeypatch.setattr(mcp_models, "_bump_server_error", bumped.append)
    return bumped


@pytest.fixture
def oauth_recovers(monkeypatch):
    from tools.mcp.auth import coordinator

    async def handle_401(*_a, **_k):
        return True
    monkeypatch.setattr(coordinator, "get_manager", lambda: SimpleNamespace(handle_401=handle_401))
    monkeypatch.setattr(handlers._loop, "_run_on_mcp_loop", lambda fn, timeout=None: asyncio.run(fn()))


def _call(monkeypatch, httpx_name: str, kinds: list, *, write=True, before_send=None):
    mod = importlib.import_module(httpx_name)
    if before_send == "remote-protocol-error":
        before_send = mod.RemoteProtocolError("closed before dispatch")
    posts = _wire(monkeypatch, mod, list(kinds), write=write, before_send=before_send)
    return json.loads(handlers._make_tool_handler("lostw", "write_item", 5.0)({})), posts


CASES = [
    # (scenario, write, uncertain, http_status)
    ("ping-eof", True, True, None),  # heartbeat, then a clean end: no answer
    ("notification-eof", True, True, None),  # an unrelated notification is not the answer
    ("empty-eof", True, True, None),
    ("sse-cut-off", True, True, None),
    ("no-headers", True, True, None),
    ("sse-hangs", True, True, None),  # the loop's TimeoutError after the request went out
    ("json-200-other-id", True, True, None),  # a JSON body answering another request
    ("json-200-server-32000", True, False, None),
    ("sse-chunked-server-32000", True, False, None),
    ("sse-gzip-server-32000", True, False, None),
    ("403-stalled-body", True, False, 403),  # the status at the headers, then the loop timed out
    ("503-stalled-body", True, False, 503),
    ("403-json-rpc-error", True, False, 403),
    ("connect-error", True, False, None),  # the connection never took the request
    ("write-timeout", True, False, None),
    ("ping-eof", False, False, None),  # reads keep the ordinary failure
    ("sse-hangs", False, False, None),
]
RECOVERY = ("ping-eof", "notification-eof", "sse-hangs", "json-200-server-32000", "sse-chunked-server-32000",
            "403-stalled-body")


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize(("kind", "write", "uncertain", "status"), CASES)
def test_first_attempt(monkeypatch, strikes, httpx_name, kind, write, uncertain, status) -> None:
    payload, posts = _call(monkeypatch, httpx_name, [kind], write=write)
    assert bool(payload.get("outcome_uncertain")) is uncertain, payload
    assert payload.get("http_status") == status, payload
    assert posts == ["tools/call"]  # one POST, never replayed
    assert strikes == ["lostw"]  # one breaker strike, as for any failed call
    if kind.endswith("server-32000"):
        assert "Validation failed" in payload["error"]  # the server's own words survive


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize(("kind", "write", "uncertain", "status"), [c for c in CASES if c[0] in RECOVERY and c[1]])
def test_retry_after_oauth_recovery(monkeypatch, strikes, oauth_recovers, httpx_name, kind, write, uncertain,
                                    status) -> None:
    payload, posts = _call(monkeypatch, httpx_name, ["auth-401", kind], write=write)
    assert bool(payload.get("outcome_uncertain")) is uncertain, payload
    assert payload.get("http_status") == status, payload
    assert posts == ["tools/call", "tools/call"]  # the 401, then one retry; never a third
    assert strikes == ["lostw"]
    if kind.endswith("server-32000"):
        assert "Validation failed" in payload["error"]


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize("before_send", ["hang", "remote-protocol-error"])
def test_nothing_posted_is_not_uncertain(monkeypatch, strikes, httpx_name, before_send) -> None:
    """Queued past the timeout, or a transport error before the POST: nothing left, ordinary failure."""
    payload, posts = _call(monkeypatch, httpx_name, ["ping-eof"], before_send=before_send)
    assert posts == [] and payload.get("outcome_uncertain") is None, payload


def test_an_answer_wins_over_any_exception_shape() -> None:
    """Over HTTP the exception never decides: an answer (or refusal) is definitive, its absence after a
    full send is not, whatever was raised or chained."""
    answered = handlers._AttemptWire(http=True, sent=True, status=200, answered=True)
    unanswered = handlers._AttemptWire(http=True, sent=True, status=200, answered=False)
    for exc in (TimeoutError("loop timeout"), _McpError("SSE stream ended without a response", -32000)):
        assert handlers._answer_lost(exc, answered) is False
        assert handlers._answer_lost(exc, unanswered) is True


def test_stdio_counts_only_the_loop_timeout_after_dispatch() -> None:
    """No wire view on stdio: a -32000 is the server's (or the session's) word; the loop timeout after
    dispatch is the one lost answer it can tell."""
    sent = handlers._AttemptWire(http=False, sent=True)
    assert handlers._answer_lost(_McpError("Validation failed", -32000), sent) is False
    assert handlers._answer_lost(TimeoutError("loop timeout"), sent) is True
    assert handlers._answer_lost(TimeoutError("loop timeout"), handlers._AttemptWire(http=False, sent=False)) is False
