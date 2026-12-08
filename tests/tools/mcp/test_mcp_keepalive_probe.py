"""Keepalive probe ping → list_tools fallback contracts.

Regression for https://github.com/NousResearch/hermes-agent/issues/166206: a hosted server that answers
``ping`` with a generic JSON-RPC error (not -32601, not a timeout) while ``list_tools`` works must not be
reconnect-looped into a park; auth, dead-transport and cancellation failures must still surface.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from mcp.client.auth import OAuthFlowError
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, INTERNAL_ERROR, METHOD_NOT_FOUND

from tools.mcp.connection import MCPServerTask


class _FakeSession:
    def __init__(self, ping_exc: BaseException | None = None, list_exc: BaseException | None = None) -> None:
        self.ping_exc = ping_exc
        self.list_exc = list_exc
        self.pings = 0
        self.lists = 0

    async def send_ping(self) -> None:
        self.pings += 1
        if self.ping_exc is not None:
            raise self.ping_exc

    async def list_tools(self) -> SimpleNamespace:
        self.lists += 1
        if self.list_exc is not None:
            raise self.list_exc
        return SimpleNamespace(tools=[])


def _server(session: _FakeSession, *, tools: bool = True) -> MCPServerTask:
    srv = MCPServerTask("composio")
    srv.session = session
    srv.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(tools=object() if tools else None))
    return srv


def _http_401() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://mcp.example.test/mcp")
    return httpx.HTTPStatusError("401", request=request, response=httpx.Response(401, request=request))


def test_ping_ok_keeps_using_ping() -> None:
    session = _FakeSession()
    srv = _server(session)
    asyncio.run(srv._keepalive_probe())
    assert (session.pings, session.lists, srv._ping_unsupported) == (1, 0, False)


def test_generic_ping_error_with_working_list_tools_latches_list_tools() -> None:
    session = _FakeSession(ping_exc=MCPError(INTERNAL_ERROR, "Upstream MCP server error"))
    srv = _server(session)

    asyncio.run(srv._keepalive_probe())
    assert (session.pings, session.lists, srv._ping_unsupported) == (1, 1, True)

    asyncio.run(srv._keepalive_probe())
    assert (session.pings, session.lists) == (1, 2), "later probes must skip ping and use list_tools"


def test_generic_ping_error_reraised_when_list_tools_also_fails() -> None:
    ping_exc = MCPError(INTERNAL_ERROR, "Upstream MCP server error")
    session = _FakeSession(ping_exc=ping_exc, list_exc=MCPError(INTERNAL_ERROR, "list broke too"))
    srv = _server(session)

    with pytest.raises(MCPError) as info:
        asyncio.run(srv._keepalive_probe())
    assert info.value is ping_exc
    assert (session.lists, srv._ping_unsupported) == (1, False)


def test_generic_ping_error_without_tools_capability_reraises() -> None:
    ping_exc = MCPError(INTERNAL_ERROR, "Upstream MCP server error")
    session = _FakeSession(ping_exc=ping_exc)
    srv = _server(session, tools=False)

    with pytest.raises(MCPError) as info:
        asyncio.run(srv._keepalive_probe())
    assert info.value is ping_exc
    assert (session.lists, srv._ping_unsupported) == (0, False)


@pytest.mark.parametrize(
    "ping_exc",
    [
        pytest.param(_http_401(), id="http-401"),
        pytest.param(OAuthFlowError("token rejected"), id="oauth-flow"),
        pytest.param(MCPError(CONNECTION_CLOSED, "Connection closed"), id="connection-closed"),
        pytest.param(ExceptionGroup("tg", [_http_401()]), id="grouped-401"),
    ],
)
def test_auth_and_dead_transport_ping_errors_skip_fallback(ping_exc: BaseException) -> None:
    session = _FakeSession(ping_exc=ping_exc)
    srv = _server(session)

    with pytest.raises(BaseException) as info:
        asyncio.run(srv._keepalive_probe())
    assert info.value is ping_exc
    assert (session.lists, srv._ping_unsupported) == (0, False)


def test_ping_cancellation_propagates_without_fallback() -> None:
    session = _FakeSession(ping_exc=asyncio.CancelledError())
    srv = _server(session)

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(srv._keepalive_probe())
    assert (session.lists, srv._ping_unsupported) == (0, False)


@pytest.mark.parametrize(
    "ping_exc",
    [
        pytest.param(MCPError(METHOD_NOT_FOUND, "Method not found"), id="method-not-found"),
        pytest.param(TimeoutError(), id="timeout"),
    ],
)
def test_existing_method_not_found_and_timeout_fallbacks_still_latch(ping_exc: BaseException) -> None:
    session = _FakeSession(ping_exc=ping_exc)
    srv = _server(session)

    asyncio.run(srv._keepalive_probe())
    assert (session.lists, srv._ping_unsupported) == (1, True)
