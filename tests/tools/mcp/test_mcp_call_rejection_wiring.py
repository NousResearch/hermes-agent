"""Handler-level wiring: a call's recorded HTTP rejection reaches the tool error text.

The response hook records the rejection into the per-call ``rejections`` dict a handler
installs; ``_dispatch`` only names it in the returned error when the handler passes that same
dict through as ``rejections=``. Both the tools/call handler and the utility handlers do so.
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest

from tools.mcp import handlers
from tools.mcp import models as mcp_models
from tools.mcp.errors import _TOOL_CALL_STATUSES, _TOOL_CALL_WIRE, _make_http_rejection_recorder


class _OpaqueError(Exception):
    """The SDK's folded ``-32603 Server returned an error response``."""

    error = SimpleNamespace(code=-32603)


async def _record_429_then_fail(method: str) -> None:
    request = httpx.Request(
        "POST", "https://mcp.example.com/mcp", json={"jsonrpc": "2.0", "id": 3, "method": method})
    response = httpx.Response(429, request=request, content=b'{"error": "Quota exceeded"}')
    await _make_http_rejection_recorder({})(response)
    raise _OpaqueError("Server returned an error response")


@pytest.fixture
def run_inline(monkeypatch):
    monkeypatch.setattr(handlers, "_run_admitted", lambda name, server, call, timeout: asyncio.run(call()))


def _assert_names_rejection(text: str) -> None:
    payload = json.loads(text)
    error = payload["error"]
    assert payload.get("http_status") == 429  # the status rides as data, for callers that class it
    assert "HTTP 429 from POST https://mcp.example.com/mcp" in error
    assert "Quota exceeded" in error


def test_tool_call_failure_names_recorded_http_rejection(monkeypatch, run_inline) -> None:
    @asynccontextmanager
    async def _noop_scope(*_args, **_kwargs):
        yield

    async def _call_tool(server, server_name, tool_name, args, progress_callback=None):
        await _record_429_then_fail("tools/call")

    server = SimpleNamespace(name="quota")
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout: (server, None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _noop_scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop_scope)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)
    monkeypatch.setattr(mcp_models, "_bump_server_error", lambda name: None)

    _assert_names_rejection(handlers._make_tool_handler("quota", "search", 5.0)({}))


def test_utility_call_failure_names_recorded_http_rejection(monkeypatch, run_inline) -> None:
    from tools.mcp import manager

    async def _read_resource(uri):
        await _record_429_then_fail("resources/read")

    server = SimpleNamespace(name="quota", session=SimpleNamespace(read_resource=_read_resource),
                             _rpc_lock=asyncio.Lock())
    monkeypatch.setattr(manager, "_get_connected_server_for_call", lambda name: server)

    _assert_names_rejection(handlers._make_read_resource_handler("quota", 5.0)({"uri": "file:///x"}))


class _RpcError(Exception):
    """A parsed JSON-RPC error the server sent in a non-2xx body (not the SDK's opaque -32603)."""

    error = SimpleNamespace(code=-32001)


async def _record_then_raise(status: int, *, rpc_body: bool) -> None:
    request = httpx.Request(
        "POST", "https://mcp.example.com/mcp", json={"jsonrpc": "2.0", "id": 3, "method": "tools/call"})
    body = (b'{"jsonrpc": "2.0", "id": 3, "error": {"code": -32001, "message": "insufficient scope"}}'
            if rpc_body else b'{"error": "rejected"}')
    await _make_http_rejection_recorder({})(httpx.Response(status, request=request, content=body))
    raise (_RpcError("insufficient scope") if rpc_body else _OpaqueError("Server returned an error response"))


def _wire_tool_call(monkeypatch, attempts: list, *, write: bool = False, http: bool = False) -> None:
    """The real tools/call handler and _dispatch; each attempt runs the next scripted coroutine."""
    @asynccontextmanager
    async def _noop_scope(*_args, **_kwargs):
        yield

    async def _call_tool(server, server_name, tool_name, args, progress_callback=None):
        return await attempts.pop(0)()

    server = SimpleNamespace(name="quota", _is_http=lambda: http)
    monkeypatch.setattr(handlers, "_trust_gate_check", lambda *a, **k: None)
    monkeypatch.setattr(handlers, "_check_circuit_breaker", lambda name: None)
    monkeypatch.setattr(handlers, "_acquire_call_server", lambda name, timeout: (server, None))
    monkeypatch.setattr(handlers, "_tool_call_scope", _noop_scope)
    monkeypatch.setattr(handlers, "_track_inflight_rpc", _noop_scope)
    monkeypatch.setattr(handlers, "_call_tool_racing_stdio_death", _call_tool)
    safety = handlers.RetrySafety.UNSAFE_NO_REPLAY if write else handlers.RetrySafety.SAFE_READ_ONLY
    monkeypatch.setattr(handlers, "classify_retry_safety", lambda *_a, **_k: safety)
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda *_a, **_k: server)
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", lambda *_a, **_k: True)
    monkeypatch.setattr(mcp_models, "_bump_server_error", lambda name: None)


@pytest.mark.parametrize("rpc_body", [False, True], ids=["opaque-body", "json-rpc-error-body"])
def test_403_status_rides_as_data_whatever_the_body_shape(monkeypatch, run_inline, rpc_body) -> None:
    """The status is data, independent of the text rule (which names the rejection for the opaque
    -32603 only): a 403 whose body is a parsed JSON-RPC error carries http_status 403 too."""
    _wire_tool_call(monkeypatch, [lambda: _record_then_raise(403, rpc_body=rpc_body)])
    payload = json.loads(handlers._make_tool_handler("quota", "search", 5.0)({}))
    assert payload.get("http_status") == 403
    assert ("HTTP 403 from POST" in payload["error"]) is not rpc_body  # display rule unchanged


def _oauth_recovers(monkeypatch) -> None:
    from tools.mcp.auth import coordinator

    async def handle_401(*_a, **_k):
        return True
    monkeypatch.setattr(coordinator, "get_manager", lambda: SimpleNamespace(handle_401=handle_401))
    monkeypatch.setattr(handlers._loop, "_run_on_mcp_loop", lambda fn, timeout=None: asyncio.run(fn()))


async def _auth_401() -> None:
    raise httpx.HTTPStatusError("401", request=httpx.Request("POST", "https://mcp.example.com/mcp"),
                                response=httpx.Response(401))


async def _session_gone() -> None:
    raise RuntimeError("Session terminated")


@pytest.mark.parametrize(("first", "retry_status", "rpc_body", "expected"), [
    ("oauth", 403, False, {"http_status": 403}),
    ("oauth", 403, True, {"http_status": 403}),
    ("oauth", 429, False, {"http_status": 429}),
    ("oauth", 503, False, {"http_status": 503}),
    ("oauth", 401, False, {"needs_reauth": True}),
    ("session", 401, False, {"http_status": 401}),
    ("session", 403, False, {"http_status": 403}),
    ("session", 403, True, {"http_status": 403}),
    ("session", 429, False, {"http_status": 429}),
])
def test_a_failed_retry_reports_its_own_failure_and_status(monkeypatch, run_inline, first, retry_status,
                                                            rpc_body, expected) -> None:
    """After a successful recovery (OAuth or a session reconnect) the retry's failure is the call's
    failure: its exception and its recorded status, together. Not the first attempt's 401 (which made
    every retry failure a re-auth) nor the first attempt's exception against the retry's status."""
    _oauth_recovers(monkeypatch)
    if first == "oauth" and retry_status == 401:
        _wire_tool_call(monkeypatch, [_auth_401, _auth_401])
    else:
        _wire_tool_call(monkeypatch, [_auth_401 if first == "oauth" else _session_gone,
                                      lambda: _record_then_raise(retry_status, rpc_body=rpc_body)])
    payload = json.loads(handlers._make_tool_handler("quota", "search", 5.0)({}))
    assert {k: payload.get(k) for k in expected} == expected
    if "http_status" in expected:
        assert not payload.get("needs_reauth")


def test_an_oauth_retry_failure_is_not_handed_to_the_session_recoverer(monkeypatch, run_inline) -> None:
    """One recovery per call: OAuth recovers, the retry is refused with 403; the call reports that 403
    and is not sent a third time by the session recoverer."""
    _oauth_recovers(monkeypatch)
    sent: list[str] = []

    async def _refused():
        sent.append("retry")
        await _record_then_raise(403, rpc_body=False)

    async def _third():
        sent.append("third")
    _wire_tool_call(monkeypatch, [_auth_401, _refused, _third])
    payload = json.loads(handlers._make_tool_handler("quota", "search", 5.0)({}))
    assert payload.get("http_status") == 403 and sent == ["retry"]


class _ConnectionClosed(Exception):
    """What the SDK raises when a request's stream ends without a response (no HTTP status)."""

    error = SimpleNamespace(code=-32000)


async def _lost() -> None:
    """The POST was fully sent and its 200 SSE body carried no answer: what the transport records, then the
    SDK's synthesized closure (test_mcp_lost_write_response.py drives those hooks for real)."""
    _TOOL_CALL_WIRE.get()[3] = {"sent": True, "answered": False}
    _TOOL_CALL_STATUSES.get()[3] = 200
    raise _ConnectionClosed("SSE stream ended without a response")


async def _ts_session_gate() -> None:
    """Same -32000 code, but the server answered: HTTP 400 is recorded."""
    request = httpx.Request("POST", "https://mcp.example.com/mcp",
                            json={"jsonrpc": "2.0", "id": 3, "method": "tools/call"})
    await _make_http_rejection_recorder({})(httpx.Response(400, request=request, content=b'{"error": "bad"}'))
    raise _ConnectionClosed("Bad Request: No valid session ID provided")


@pytest.mark.parametrize(("write", "retry", "expected"), [
    (True, _lost, {"outcome_uncertain": True}),
    (False, _lost, {"outcome_uncertain": None}),
    (True, _ts_session_gate, {"outcome_uncertain": None, "http_status": 400}),
    (True, lambda: _record_then_raise(403, rpc_body=False), {"outcome_uncertain": None, "http_status": 403}),
    (True, lambda: _record_then_raise(503, rpc_body=True), {"outcome_uncertain": None, "http_status": 503}),
], ids=["write-lost", "read-lost", "write-ts-gate-400", "write-403", "write-503-json-rpc"])
def test_a_write_whose_recovery_retry_loses_its_answer_is_uncertain(monkeypatch, run_inline, write, retry,
                                                                    expected) -> None:
    """OAuth recovered and the retry went out, but its answer was lost: for a write the outcome is
    unknown (outcome_uncertain) and the call is not sent a third time. A recorded HTTP status is the
    server's answer and keeps its class; a read reports the lost answer as an ordinary failure."""
    _oauth_recovers(monkeypatch)
    sent: list[str] = []

    async def _retry():
        sent.append("retry")
        await retry()

    async def _third():
        sent.append("third")
    strikes: list[str] = []
    _wire_tool_call(monkeypatch, [_auth_401, _retry, _third], write=write, http=True)
    monkeypatch.setattr(mcp_models, "_bump_server_error", strikes.append)
    payload = json.loads(handlers._make_tool_handler("quota", "search", 5.0)({}))
    assert {k: payload.get(k) for k in expected} == expected
    assert sent == ["retry"] and "error" in payload
    assert strikes == ["quota"]


def test_a_write_lost_on_its_first_attempt_is_uncertain_without_a_retry(monkeypatch, run_inline) -> None:
    """A first attempt that loses its answer is uncertain too (no recovery ran, nothing was re-sent)."""
    sent: list[str] = []

    async def _first():
        sent.append("first")
        await _lost()
    _wire_tool_call(monkeypatch, [_first], write=True, http=True)
    payload = json.loads(handlers._make_tool_handler("quota", "search", 5.0)({}))
    assert payload.get("outcome_uncertain") is True and sent == ["first"]
