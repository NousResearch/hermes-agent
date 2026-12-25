"""The X-Origin-* headers ride each ``tools/call`` POST, not the shared client.

The regression this guards is a misroute: attaching one conversation's address to
another conversation's call. The ``httpx.AsyncClient`` behind an MCP HTTP
transport is long-lived and shared by every conversation the gateway serves, so
the headers are published per call (``origin_headers.origin_call_scope``) and
applied by a per-request hook, never written onto ``client.headers``.
"""

from __future__ import annotations

import asyncio
from contextlib import contextmanager

import httpx
import pytest

from gateway import origin_attestation as oa
from gateway import session_context as sc
from tools.mcp import origin_headers as moh
from tools.mcp.transport import _build_mcp_http_client

SECRET = "receiver-shared-secret"
SUBMIT_ARGS = {"op": "agents.job_submit"}
TOOLS_CALL_BODY = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{}}'
INITIALIZE_BODY = b'{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}'
ORIGIN_PREFIX = "x-origin-"


class FakeServer:
    """Stands in for MCPServerTask: the origin slot is all the hook reads."""

    def __init__(self):
        self._pending_origin_headers = None


@contextmanager
def session(**kw):
    tokens = sc.set_session_vars(**kw)
    try:
        yield
    finally:
        sc.clear_session_vars(tokens)


def _mint(**kw):
    with session(**kw):
        return moh.mint_origin_headers_for_call(
            "control-plane", "jsbc_call", SUBMIT_ARGS)


@pytest.fixture
def secret(monkeypatch):
    monkeypatch.setenv(oa.ORIGIN_SECRET_ENV, SECRET)
    monkeypatch.setattr(oa, "_resolve_secret", lambda: SECRET)
    return SECRET


def _request(body=TOOLS_CALL_BODY, headers=None):
    return httpx.Request(
        "POST", "http://127.0.0.1:8765/mcp", content=body, headers=headers or {},
    )


def _origin_headers(request):
    return {k: v for k, v in request.headers.items()
            if k.lower().startswith(ORIGIN_PREFIX)}


async def _stamp(server, request):
    await moh.make_origin_request_hook(server)(request)
    return request


# ---------------------------------------------------------------------------
# the hook: per-request stamping
# ---------------------------------------------------------------------------

def test_hook_stamps_the_pending_headers_onto_a_tools_call(secret):
    server = FakeServer()
    server._pending_origin_headers = _mint(
        platform="telegram", chat_id="111", session_id="sess-a")
    request = asyncio.run(_stamp(server, _request()))
    assert request.headers["x-origin-chat-id"] == "111"
    assert request.headers["x-origin-session-id"] == "sess-a"
    assert request.headers["x-origin-attestation"]


def test_hook_is_a_noop_when_nothing_is_pending():
    request = asyncio.run(_stamp(FakeServer(), _request()))
    assert _origin_headers(request) == {}


def test_hook_skips_non_tools_call_requests(secret):
    """An initialize handshake must not spend a single-use attestation."""
    server = FakeServer()
    server._pending_origin_headers = _mint(
        platform="telegram", chat_id="111", session_id="sess-a")
    request = asyncio.run(_stamp(server, _request(body=INITIALIZE_BODY)))
    assert _origin_headers(request) == {}


def test_hook_skips_non_post_requests(secret):
    server = FakeServer()
    server._pending_origin_headers = _mint(
        platform="telegram", chat_id="111", session_id="sess-a")
    get = httpx.Request("GET", "http://127.0.0.1:8765/mcp")
    request = asyncio.run(_stamp(server, get))
    assert _origin_headers(request) == {}


def test_stale_origin_headers_are_replaced_not_duplicated(secret):
    """A retried request object must not keep the previous conversation's ids."""
    server = FakeServer()
    stale = _mint(platform="telegram", chat_id="111", session_id="sess-a")
    server._pending_origin_headers = _mint(
        platform="slack", chat_id="222", session_id="sess-b")

    request = asyncio.run(_stamp(server, _request(headers=stale)))
    assert request.headers["x-origin-chat-id"] == "222"
    assert request.headers["x-origin-session-id"] == "sess-b"
    assert request.headers.get_list("x-origin-chat-id") == ["222"]
    assert "111" not in _origin_headers(request).values()


# ---------------------------------------------------------------------------
# the per-call scope around the shared client
# ---------------------------------------------------------------------------

def test_shared_client_headers_are_never_mutated(secret):
    captured = []

    async def handler(request):
        captured.append(dict(request.headers))
        return httpx.Response(200, json={"ok": True})

    async def main():
        server = FakeServer()
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler),
            headers={"Authorization": "Bearer t"},
            event_hooks={"request": [moh.make_origin_request_hook(server)]},
        ) as client:
            async with moh.origin_call_scope(server, _mint(
                    platform="telegram", chat_id="111", user_id="alice",
                    session_id="sess-a")):
                await client.post("http://x/mcp", content=TOOLS_CALL_BODY)
            # the shared client itself never acquired origin state
            assert _origin_headers(client) == {}

            async with moh.origin_call_scope(server, _mint(
                    platform="slack", chat_id="222", user_id="bob",
                    session_id="sess-b")):
                await client.post("http://x/mcp", content=TOOLS_CALL_BODY)

            # a call with nothing pending carries no origin at all
            await client.post("http://x/mcp", content=TOOLS_CALL_BODY)

    asyncio.run(main())

    assert len(captured) == 3
    first, second, third = captured
    assert first["x-origin-chat-id"] == "111"
    assert first["x-origin-user-id"] == "alice"
    assert second["x-origin-chat-id"] == "222"
    assert second["x-origin-user-id"] == "bob"
    assert first["x-origin-attestation"] != second["x-origin-attestation"]
    assert first["x-origin-nonce"] != second["x-origin-nonce"]
    # no bleed-through onto the third, header-free call
    assert not [k for k in third if k.lower().startswith(ORIGIN_PREFIX)]
    # the server's own auth header still rides along
    assert first["authorization"] == "Bearer t"


def test_scope_clears_the_slot_even_when_the_call_raises(secret):
    server = FakeServer()

    async def main():
        with pytest.raises(RuntimeError):
            async with moh.origin_call_scope(server, _mint(
                    platform="telegram", chat_id="111", session_id="sess-a")):
                assert server._pending_origin_headers
                raise RuntimeError("transport died")

    asyncio.run(main())
    assert server._pending_origin_headers is None


def test_scope_is_a_noop_without_headers():
    server = FakeServer()

    async def main():
        async with moh.origin_call_scope(server, {}):
            assert getattr(server, "_pending_origin_headers", None) is None

    asyncio.run(main())
    assert not hasattr(server, "_origin_call_lock")


def test_concurrent_attested_calls_never_share_a_slot(secret):
    """Two conversations dispatching at once must not swap attestations.

    ``supports_parallel_tool_calls`` lets ordinary calls overlap on one server;
    an attested call is serialised so the single pending slot can only ever hold
    the identity of the call that is actually in flight.
    """
    server = FakeServer()
    concurrency = []
    active = []

    async def _body(chat_id: str):
        async with moh.origin_call_scope(server, _mint(
                platform="telegram", chat_id=chat_id, session_id="s-" + chat_id)):
            active.append(chat_id)
            concurrency.append(len(active))
            # Yield so a racing call would have every chance to clobber the slot.
            await asyncio.sleep(0)
            assert server._pending_origin_headers["X-Origin-Chat-Id"] == chat_id
            await asyncio.sleep(0)
            active.remove(chat_id)

    async def main():
        await asyncio.gather(*(_body(str(i)) for i in range(5)))

    asyncio.run(main())
    assert max(concurrency) == 1
    assert server._pending_origin_headers is None


# ---------------------------------------------------------------------------
# the client actually built by the transport gets the hook
# ---------------------------------------------------------------------------

def _build(server):
    return _build_mcp_http_client(
        httpx,
        "http://127.0.0.1:8765/mcp",
        headers=None,
        timeout=httpx.Timeout(5.0),
        ssl_verify=True,
        client_cert=None,
        server_name="control-plane",
        origin_owner=server,
    )


def test_transport_client_is_built_with_the_origin_hook(secret):
    server = FakeServer()
    server._pending_origin_headers = _mint(
        platform="telegram", chat_id="111", session_id="sess-a")
    client = _build(server)
    try:
        assert client.event_hooks["request"], "no request hooks installed"

        async def main():
            request = _request()
            for hook in client.event_hooks["request"]:
                await hook(request)
            return request

        request = asyncio.run(main())
        assert request.headers["x-origin-chat-id"] == "111"
        assert request.headers["x-origin-attestation"]
        # ... and still nothing on the client itself
        assert _origin_headers(client) == {}
    finally:
        asyncio.run(client.aclose())


def test_transport_client_without_an_owner_gets_no_origin_hook(secret):
    """No owner => the client is built exactly as before: hooks never stamp."""
    server = FakeServer()
    server._pending_origin_headers = _mint(
        platform="telegram", chat_id="111", session_id="sess-a")
    client = _build(None)
    try:
        async def main():
            request = _request()
            for hook in client.event_hooks["request"]:
                await hook(request)
            return request

        assert _origin_headers(asyncio.run(main())) == {}
    finally:
        asyncio.run(client.aclose())
