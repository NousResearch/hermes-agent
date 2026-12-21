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
import contextvars
import gzip
import importlib
import importlib.util
import json
from contextlib import AsyncExitStack, asynccontextmanager, suppress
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


# Generous wall bound: an attempt that answers or fails finishes well inside it, so nothing depends on a
# short deadline. A hanging attempt signals ``_HANGING`` instead, and the loop's timeout fires on that.
WALL_BOUND = 5.0
_HANGING: contextvars.ContextVar[asyncio.Event] = contextvars.ContextVar("_HANGING")


async def _hang() -> None:
    """The server (or the session queue) is stuck for good: tell the loop, then never return."""
    _HANGING.get().set()
    await asyncio.Event().wait()


async def _loop_timeout(call):
    """``runtime._run_on_mcp_loop``'s deadline, driven by events: the call's own result or error when it
    finishes, the builtin TimeoutError once it is stuck in ``_hang``, a test failure at the wall bound."""
    hanging = asyncio.Event()
    _HANGING.set(hanging)
    task = asyncio.ensure_future(call())
    stuck = asyncio.ensure_future(hanging.wait())
    try:
        done, _ = await asyncio.wait({task, stuck}, timeout=WALL_BOUND, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stuck.cancel()
        with suppress(asyncio.CancelledError):
            await stuck
    if task in done:
        return task.result()
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    if stuck in done:
        raise TimeoutError()
    # Don't let the dispatcher's normal exception handling turn a test failure into a tool result.
    pytest.fail(f"the attempt neither finished nor hung within {WALL_BOUND}s")


CLOSED = _McpError("SSE stream ended without a response", -32000)  # the SDK's synthesized closure
SERVER_SAYS = _McpError("Validation failed", -32000)
OPAQUE = _McpError("Server returned an error response", -32603)  # the SDK's fold of a non-JSON-RPC 4xx/5xx


def _body(httpx_mod, chunks: list, end=None):
    """A response body: ``chunks``, then ``end``: None (clean end), an exception (cut off), or "hang"."""

    class _Body(httpx_mod.AsyncByteStream):
        async def __aiter__(self):
            for chunk in chunks:
                yield chunk
            if end == "hang":
                await _hang()  # the server never finishes; the loop times out
            elif end is not None:
                raise end

        async def aclose(self):
            pass

    return _Body()


async def _read_request(request) -> None:
    async for _ in request.stream:  # the server takes the whole request
        pass


def _scenario(httpx_mod, kind: str):
    """(POST handler, what the SDK raises after the POST, GET legs) for one attempt. A GET leg is
    ``(when, last_event_id, chunks)``: "before" opens it ahead of the POST and reads it after (the legacy
    SSE transport's stream, or the standalone GET), "after" opens it once the POST is done (the SDK
    resuming the request's stream)."""
    sse, js = {"content-type": "text/event-stream"}, {"content-type": "application/json"}
    gz = gzip.compress(SSE_ANSWER)
    priming = b"id: ev-1\ndata: \n\n"  # a resumable server's priming event, then it closes the POST stream
    other_id = SSE_ANSWER.replace(b'"id":3', b'"id":99')
    string_id = SSE_ANSWER.replace(b'"id":3', b'"id":"3"')
    replies = {
        "ping-eof": (200, sse, [b": ping\n\n"], None, CLOSED),
        "notification-eof": (200, sse, [PROGRESS], None, CLOSED),
        "empty-eof": (200, sse, [], None, CLOSED),
        "sse-cut-off": (200, sse, [b": ping\n\n"], httpx_mod.RemoteProtocolError("peer closed"), CLOSED),
        "sse-hangs": (200, sse, [b": ping\n\n"], "hang", None),
        "json-200-other-id": (200, js, [VALIDATION.replace(b'"id":3', b'"id":99')], None, CLOSED),
        "json-200-server-32000": (200, js, [VALIDATION], None, SERVER_SAYS),
        "json-200-string-id": (200, js, [VALIDATION.replace(b'"id":3', b'"id":"3"')], None, SERVER_SAYS),
        "sse-chunked-server-32000": (200, sse, [b": ping\n\n", PROGRESS, SSE_ANSWER[:9], SSE_ANSWER[9:40],
                                                SSE_ANSWER[40:-1], SSE_ANSWER[-1:]], None, SERVER_SAYS),
        "sse-gzip-server-32000": (200, {**sse, "content-encoding": "gzip"}, [gz[:10], gz[10:]], None, SERVER_SAYS),
        "403-stalled-body": (403, js, [], "hang", None),
        # A gateway that forwarded the request and then gave up on the upstream: no answer.
        "503-stalled-body": (503, js, [], "hang", None),
        "504-proxy-html": (504, {"content-type": "text/html"}, [b"<html>504 Gateway Time-out</html>"], None, OPAQUE),
        "502-json-rpc-error": (502, js, [VALIDATION], None, SERVER_SAYS),  # the server's own error at a 5xx
        "403-json-rpc-error": (403, js, [b'{"jsonrpc":"2.0","id":3,"error":{"code":-32001,"message":"no scope"}}'],
                               None, _McpError("no scope", -32001)),
        "auth-401": (401, js, [b'{"error":"invalid token"}'], None, "http-401"),
        # Streamable HTTP resumption: the answer arrives on the GET the SDK resumes the stream with.
        "resumed-get-server-32000": (200, sse, [priming], None, SERVER_SAYS, [("after", "ev-1", [SSE_ANSWER])]),
        "resumed-get-ping-eof": (200, sse, [priming], None, CLOSED, [("after", "ev-1", [b": ping\n\n"])]),
        # The standalone GET (no resumption) carrying another request's answer is not this one's.
        "standalone-get-other-id": (200, sse, [b": ping\n\n"], None, CLOSED, [("before", None, [other_id])]),
        # Legacy SSE: the POST is accepted with 202 and the answer rides the GET opened at connect.
        "legacy-sse-answer": (202, {}, [], None, SERVER_SAYS, [("before", None, [b": ping\n\n", SSE_ANSWER])]),
        "legacy-sse-string-id": (202, {}, [], None, SERVER_SAYS, [("before", None, [string_id])]),
        "legacy-sse-other-id": (202, {}, [], None, TimeoutError("loop timeout"), [("before", None, [other_id])]),
    }
    if kind in replies:
        status, headers, chunks, end, raised, *gets = replies[kind]

        async def handler(request):
            await _read_request(request)
            return httpx_mod.Response(status, headers=headers, stream=_body(httpx_mod, chunks, end), request=request)
        return handler, raised, (gets[0] if gets else [])

    async def failing(request):
        if kind == "no-headers":  # the server took the request, then the connection dropped
            await _read_request(request)
            raise httpx_mod.RemoteProtocolError("server disconnected without sending a response")
        if kind == "connect-error":
            raise httpx_mod.ConnectError("connection refused")
        raise httpx_mod.WriteTimeout("timed out writing the request")  # "write-timeout": the body never went
    return failing, None, []


def _wire(monkeypatch, httpx_mod, kinds: list, *, write: bool, before_send=None) -> list:
    """Real handler and _dispatch on an HTTP server double; ``kinds`` is one scenario per attempt.
    ``before_send``: raised (or "hang") inside the call scope, before any POST. Returns the POSTs made."""
    posts: list[str] = []

    @asynccontextmanager
    async def _scope(*_a, **_k):
        if before_send == "hang":
            await _hang()  # queued on the session/lock past the timeout
        elif before_send is not None:
            raise before_send
        yield

    async def _count(request):
        if request.method == "POST":
            posts.append("tools/call")

    class _Inner(httpx_mod.AsyncBaseTransport):
        def __init__(self, handler, gets):
            self._handler, self._gets = handler, gets

        async def handle_async_request(self, request):
            if request.method == "GET":
                chunks = self._gets.pop(0)
                return httpx_mod.Response(200, headers={"content-type": "text/event-stream"},
                                          stream=_body(httpx_mod, chunks), request=request)
            return await self._handler(request)

    async def _drain(response) -> None:
        async for _ in response.aiter_bytes():
            pass

    async def _call_tool(*_a, **_k):
        handler, raised, gets = _scenario(httpx_mod, kinds.pop(0))
        transport = _make_mcp_body_cap_transport(httpx_mod, _Inner(handler, [chunks for *_w, chunks in gets]))
        hooks = {"request": [_clear_prior_rpc_status, _count], "response": [_make_http_rejection_recorder({})]}
        async with httpx_mod.AsyncClient(transport=transport, event_hooks=hooks) as client, AsyncExitStack() as stack:
            early = [await stack.enter_async_context(client.stream("GET", URL)) for when, *_ in gets if when == "before"]
            async with client.stream("POST", URL, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                                        "params": {"name": "write_item"}}) as response:
                await _drain(response)
                if raised == "http-401":
                    raise httpx_mod.HTTPStatusError("401", request=response.request, response=response)
            for stream in early:  # the long-lived stream delivers after the POST went out
                await _drain(stream)
            for when, last_event_id, _chunks in gets:
                if when == "after":
                    async with client.stream("GET", URL, headers={"Last-Event-ID": last_event_id}) as resumed:
                        await _drain(resumed)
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
                        lambda name, srv, call, timeout: asyncio.run(_loop_timeout(call)))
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
    ("json-200-string-id", True, False, None),  # "3" answers request 3, as the SDK correlates it
    ("sse-chunked-server-32000", True, False, None),
    ("sse-gzip-server-32000", True, False, None),
    ("403-stalled-body", True, False, 403),  # the status at the headers, then the loop timed out
    ("503-stalled-body", True, True, 503),  # a 5xx without a JSON-RPC error: forwarded, then lost
    ("504-proxy-html", True, True, 504),
    ("502-json-rpc-error", True, False, 502),
    ("403-json-rpc-error", True, False, 403),
    ("resumed-get-server-32000", True, False, None),
    ("resumed-get-ping-eof", True, True, None),
    ("standalone-get-other-id", True, True, None),
    ("legacy-sse-answer", True, False, None),
    ("legacy-sse-string-id", True, False, None),
    ("legacy-sse-other-id", True, True, None),
    ("connect-error", True, False, None),  # the connection never took the request
    ("write-timeout", True, False, None),
    ("ping-eof", False, False, None),  # reads keep the ordinary failure
    ("sse-hangs", False, False, None),
    ("504-proxy-html", False, False, 504),
]
RECOVERY = ("ping-eof", "notification-eof", "sse-hangs", "json-200-server-32000", "sse-chunked-server-32000",
            "403-stalled-body", "504-proxy-html", "resumed-get-server-32000", "legacy-sse-answer")


def raised_by(kind: str):
    return _scenario(importlib.import_module(HTTPX_MODULES[0]), kind)[1]


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize(("kind", "write", "uncertain", "status"), CASES)
def test_first_attempt(monkeypatch, strikes, httpx_name, kind, write, uncertain, status) -> None:
    payload, posts = _call(monkeypatch, httpx_name, [kind], write=write)
    assert bool(payload.get("outcome_uncertain")) is uncertain, payload
    assert payload.get("http_status") == status, payload
    assert posts == ["tools/call"]  # one POST, never replayed
    assert strikes == ["lostw"]  # one breaker strike, as for any failed call
    if raised_by(kind) is SERVER_SAYS:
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
    if raised_by(kind) is SERVER_SAYS:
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


def test_a_refusal_status_is_definitive_but_a_gateway_5xx_is_not() -> None:
    """A 3xx/4xx turns the request away before any answer; a 5xx without a JSON-RPC error is what a proxy
    says after it forwarded the request, so the write may have run."""
    exc = _McpError("Server returned an error response", -32603)
    for status, lost in ((302, False), (400, False), (404, False), (429, False), (500, True), (502, True),
                         (503, True), (504, True)):
        wire = handlers._AttemptWire(http=True, sent=True, status=status, answered=False)
        assert handlers._answer_lost(exc, wire) is lost, status
        assert handlers._answer_lost(exc, handlers._AttemptWire(http=True, sent=True, status=status,
                                                                 answered=True)) is False


def test_stdio_counts_the_loop_timeout_or_the_sdks_closure_after_dispatch() -> None:
    """No wire view on stdio: a server's own -32000 is its answer; the loop timeout after dispatch, or the
    SDK's synthesized closure when the child's output ended, is a lost answer."""
    sent = handlers._AttemptWire(http=False, sent=True)
    assert handlers._answer_lost(_McpError("Validation failed", -32000), sent) is False
    assert handlers._answer_lost(_McpError("Connection closed", -32000), sent) is True
    assert handlers._answer_lost(ExceptionGroup("tg", [_McpError("Connection closed", -32000)]), sent) is True
    assert handlers._answer_lost(TimeoutError("loop timeout"), sent) is True
    unsent = handlers._AttemptWire(http=False, sent=False)
    assert handlers._answer_lost(TimeoutError("loop timeout"), unsent) is False
    assert handlers._answer_lost(_McpError("Connection closed", -32000), unsent) is False



STDIO_RETRY = [
    # (retry attempt, write, uncertain, error text): the child was dead before dispatch, then respawned
    ("hang", True, True, "sent again after a recovery"),  # the loop's timeout after the write went out
    ("closed", True, True, "sent again after a recovery"),  # the SDK's closure: the child's output ended
    ("server-32000", True, False, "Validation failed"),  # the server's own answer
    ("pre-send", True, False, "after respawning the stdio subprocess"),  # never dispatched
    ("hang", False, False, "after respawning the stdio subprocess"),  # reads keep the ordinary failure
    ("died-in-flight", True, True, "lost its stdio subprocess after the tool call began"),
    ("died-again", True, False, "exited again immediately"),
]


@pytest.mark.parametrize(("retry", "write", "uncertain", "text"), STDIO_RETRY)
def test_a_write_retried_after_a_stdio_respawn_is_uncertain_when_its_answer_is_lost(
        monkeypatch, strikes, retry, write, uncertain, text) -> None:
    """The respawn retry is a final attempt like any other: a write the new child took and never answered
    is ``outcome_uncertain``; the child's own exits and a retry that never went out keep their errors."""
    from tools.mcp.policy import _StdioChildExited, _never_reached_server

    sent: list[str] = []
    attempts = iter([None, retry])

    async def _call_tool(*_a, **_k):
        sent.append("tools/call")
        kind = "dead" if len(sent) == 1 else retry
        if kind == "dead":
            raise _StdioChildExited("child exited before the call", in_flight=False)
        if kind == "hang":
            await _hang()
        raise {"closed": _McpError("Connection closed", -32000), "server-32000": SERVER_SAYS,
               "died-in-flight": _StdioChildExited("exited mid-call", in_flight=True),
               "died-again": _StdioChildExited("exited again", in_flight=False)}[kind]

    def _admission(_server):
        if next(attempts) == "pre-send":
            raise RuntimeError("admission refused before dispatch")

    server = SimpleNamespace(name="stdio", _is_http=lambda: False)
    safety = handlers.RetrySafety.UNSAFE_NO_REPLAY if write else handlers.RetrySafety.SAFE_READ_ONLY
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_a, exc=None, **_k: (
        handlers.RetrySafety.PRE_DISPATCH if exc is not None and _never_reached_server(exc) else safety))
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout: (server, None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _noop)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop)
    monkeypatch.setattr(handlers, "_check_call_admission", _admission)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda *_a, **_k: server)
    monkeypatch.setattr(handlers, "_mcp_loop_running", lambda: True)
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", lambda *_a, **_k: True)
    monkeypatch.setattr(handlers, "_run_admitted",
                        lambda name, srv, call, timeout: asyncio.run(_loop_timeout(call)))

    payload = json.loads(handlers._make_tool_handler("stdio", "write_item", 5.0)({}))
    assert bool(payload.get("outcome_uncertain")) is uncertain, payload
    assert text in payload["error"], payload
    assert sent == ["tools/call"] * (1 if retry == "pre-send" else 2)  # one retry, never a third send
    assert strikes == ["stdio"]

RESULT = b'event: message\ndata: {"jsonrpc":"2.0","id":3,"result":{"content":[]}}\n\n'


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
@pytest.mark.parametrize("broken", ["parser", "decoder", "adapter", "encoding"])
def test_a_failing_watch_never_breaks_the_stream(monkeypatch, httpx_name, broken) -> None:
    """The answer watch is a side channel: when a piece of it fails, the body still reaches the SDK
    whole, and the request is left unanswered (uncertain if the call then fails), never errored."""
    import httpx2._decoders
    import httpx2._sse
    import mcp_types
    from tools.mcp.errors import _TOOL_CALL_WIRE

    def boom(*_a, **_k):
        raise RuntimeError("watch piece failed")
    headers = {"content-type": "text/event-stream"}
    body = RESULT
    if broken == "parser":
        monkeypatch.setattr(httpx2._sse._SSEParser, "decode", boom)
    elif broken == "decoder":
        monkeypatch.setattr(httpx2._decoders, "MultiDecoder", boom)
        headers["content-encoding"] = "gzip"
        body = gzip.compress(RESULT)
    elif broken == "adapter":
        monkeypatch.setattr(mcp_types, "jsonrpc_message_adapter", SimpleNamespace(validate_json=boom))
    else:  # more content codings than the decoder takes: it refuses at construction
        headers["content-encoding"] = ", ".join(["identity"] * 6)
    mod = importlib.import_module(httpx_name)

    class _Inner(mod.AsyncBaseTransport):
        async def handle_async_request(self, request):
            await _read_request(request)
            return mod.Response(200, headers=headers, stream=_body(mod, [body[:7], body[7:]]), request=request)

    async def run():
        marks: dict = {}
        _TOOL_CALL_WIRE.set(marks)
        transport = _make_mcp_body_cap_transport(mod, _Inner())
        async with mod.AsyncClient(transport=transport, event_hooks={"request": [_clear_prior_rpc_status]}) as client:
            async with client.stream("POST", URL, json={"jsonrpc": "2.0", "id": 3, "method": "tools/call"}) as resp:
                raw = b"".join([chunk async for chunk in resp.aiter_raw()])
        return raw, marks[3]

    raw, mark = asyncio.run(run())
    assert raw == body
    assert mark["sent"] is True and not mark.get("answered")


@pytest.mark.parametrize("httpx_name", HTTPX_MODULES)
def test_the_answer_book_correlates_as_the_sdk_does(httpx_name) -> None:
    """Unit view of the out-of-band paths: "3" answers 3, a resumed stream's answer is its request's
    whatever id it carries, an unrelated id answers nothing, and a notification is never an answer."""
    from tools.mcp.errors import _AnswerBook, _AnswerWatch, _coerce_rpc_id

    assert _coerce_rpc_id("3") == 3 and _coerce_rpc_id("abc") == "abc" and _coerce_rpc_id(True) is None
    book, mark, other = _AnswerBook(), {"sent": True}, {"sent": True}
    book.register(3, mark)
    book.register("x-7", other)
    sse = {"content-type": "text/event-stream"}
    stream = _AnswerWatch(book, None, 200, sse, sse_only=True)
    stream.feed(PROGRESS + b'event: message\ndata: {"jsonrpc":"2.0","id":99,"result":{}}\n\n')
    assert not mark.get("answered") and not other.get("answered")
    stream.feed(b'event: message\ndata: {"jsonrpc":"2.0","id":"3","result":{}}\n\n')
    assert mark["answered"] is True and not other.get("answered")
    own = _AnswerWatch(book, other, 200, sse)
    own.feed(b"id: ev-9\ndata: \n\n")
    assert book.by_event("ev-9") is other and not other.get("answered")
    resumed = _AnswerWatch(book, book.by_event("ev-9"), 200, sse, sse_only=True)
    resumed.feed(b'event: message\ndata: {"jsonrpc":"2.0","id":0,"error":{"code":-32000,"message":"x"}}\n\n')
    assert other["answered"] is True and book.by_event("ev-9") is None and not book.waiting()


def test_a_refused_json_body_counts_only_as_a_json_rpc_error() -> None:
    """At 4xx/5xx the SDK reads the body only as a JSON-RPC error (bound to the request whatever its id)."""
    from tools.mcp.errors import _AnswerBook, _AnswerWatch

    js = {"content-type": "application/json; charset=utf-8"}
    for body, answered in ((b'{"jsonrpc":"2.0","id":null,"error":{"code":-32602,"message":"bad"}}', True),
                           (b'{"jsonrpc":"2.0","id":3,"result":{}}', False), (b"<html>bad gateway</html>", False)):
        book, mark = _AnswerBook(), {"sent": True}
        book.register(3, mark)
        watch = _AnswerWatch(book, mark, 502, js)
        watch.feed(body)
        watch.close()
        assert bool(mark.get("answered")) is answered, body


@pytest.mark.parametrize("resume", ["answers", "fails"])
def test_the_sdks_own_sse_resumption_never_reexecutes_and_keeps_the_answer(resume) -> None:
    """Independent of the scripted harness above: the real SDK ``StreamableHTTPTransport`` sends one
    tools/call over Hermes's transport, the server primes a resumable stream and closes it, and the SDK
    resumes with a GET carrying ``Last-Event-ID``. The server executes the request once; an answer on
    the resumed GET is that request's (the server's own words reach the session), and a resumption that
    never delivers one leaves the write uncertain, never re-POSTed."""
    anyio = pytest.importorskip("anyio")
    httpx2 = pytest.importorskip("httpx2")
    sdk = pytest.importorskip("mcp.client.streamable_http")
    from mcp.shared.message import SessionMessage
    from mcp_types import JSONRPCError, JSONRPCRequest

    from tools.mcp.errors import _TOOL_CALL_WIRE

    executed: list[str] = []
    resumed_from: list[str] = []

    class _Server(httpx2.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.method == "POST":
                await _read_request(request)
                executed.append(json.loads(request.content)["method"])
                body = [b"id: ev-1\nretry: 0\ndata: \n\n"]  # priming event, then the stream closes
                return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                       stream=_body(httpx2, body), request=request)
            resumed_from.append(request.headers.get("last-event-id"))
            if resume == "fails":
                return httpx2.Response(503, stream=_body(httpx2, []), request=request)
            return httpx2.Response(200, headers={"content-type": "text/event-stream"},
                                   stream=_body(httpx2, [SSE_ANSWER.replace(b'"id":3', b'"id":0')]),
                                   request=request)

    async def run():
        marks: dict = {}
        _TOOL_CALL_WIRE.set(marks)
        transport = _make_mcp_body_cap_transport(httpx2, _Server())
        send, receive = anyio.create_memory_object_stream(10)
        async with httpx2.AsyncClient(transport=transport,
                                      event_hooks={"request": [_clear_prior_rpc_status]}) as client:
            message = JSONRPCRequest(jsonrpc="2.0", id=3, method="tools/call", params={"name": "write_item"})
            ctx = sdk.RequestContext(client=client, session_id="s-1", session_message=SessionMessage(message),
                                     metadata=None, read_stream_writer=send)
            with anyio.fail_after(10):
                await sdk.StreamableHTTPTransport(URL)._handle_post_request(ctx)
        delivered = receive.receive_nowait().message
        return marks[3], delivered

    mark, delivered = asyncio.run(run())
    assert executed == ["tools/call"]  # one execution, whatever the resumption did
    assert isinstance(delivered, JSONRPCError) and delivered.id == 3
    wire = handlers._AttemptWire(http=True, sent=True, status=200, answered=bool(mark.get("answered")))
    closed = _McpError(delivered.error.message, delivered.error.code)
    if resume == "answers":
        assert resumed_from == ["ev-1"]
        assert delivered.error.message == "Validation failed" and mark["answered"] is True
        assert handlers._answer_lost(closed, wire) is False
    else:
        assert resumed_from and set(resumed_from) == {"ev-1"}
        assert "reconnection attempts were exhausted" in delivered.error.message  # the SDK's own closure
        assert not mark.get("answered") and handlers._answer_lost(closed, wire) is True
