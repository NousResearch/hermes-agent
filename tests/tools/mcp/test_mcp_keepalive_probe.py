"""Keepalive probe ping → list_tools fallback contracts.

Regression for https://github.com/NousResearch/hermes-agent/issues/166206: a hosted server that answers
``ping`` with a generic JSON-RPC error (not -32601, not a timeout) while ``list_tools`` works must not be
reconnect-looped into a park; auth, dead-transport and cancellation failures must still surface.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from mcp.client.auth import OAuthFlowError
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, INTERNAL_ERROR, METHOD_NOT_FOUND

from tools.mcp.connection import MCPServerTask, sdk_httpx
from tools.mcp.errors import _make_http_rejection_recorder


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


async def _probe_over_streamable_http(ping_status: int, *, earlier_tools_call_401: bool = False):
    """Run one keepalive probe through the real ``ClientSession`` + Streamable HTTP transport with the
    response hook the production client installs. ``tools/list`` always answers; ``ping`` answers
    ``ping_status`` (the SDK folds every non-JSON-RPC non-2xx into an opaque ``-32603``)."""
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    httpx_mod = sdk_httpx()
    methods: list[str] = []

    def handle(request):
        msg = json.loads(request.content)
        methods.append(msg["method"])
        if msg["method"] == "ping":
            return httpx_mod.Response(ping_status, text="Unauthorized" if ping_status == 401 else "server error")
        if msg["method"] == "tools/call":
            return httpx_mod.Response(401, text="Unauthorized")
        result = {"tools": [{"name": "calendar", "inputSchema": {"type": "object"}}]}
        return httpx_mod.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": result})

    srv = MCPServerTask("composio")
    hooks = {"response": [_make_http_rejection_recorder(srv._http_rejection)]}
    async with httpx_mod.AsyncClient(transport=httpx_mod.MockTransport(handle), event_hooks=hooks) as client:
        async with streamable_http_client("https://mcp.example.test/mcp", http_client=client) as streams:
            async with ClientSession(*streams) as session:
                srv.session = session
                srv.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(tools=object()))
                if earlier_tools_call_401:
                    with pytest.raises(MCPError):
                        await session.call_tool("calendar", {})
                    methods.clear()
                try:
                    await srv._keepalive_probe()
                except MCPError as exc:
                    return methods, srv._ping_unsupported, exc
                return methods, srv._ping_unsupported, None


@pytest.mark.parametrize("ping_status", [401, 403])
def test_transport_http_auth_rejection_of_ping_skips_list_tools_fallback(ping_status: int) -> None:
    methods, latched, exc = asyncio.run(_probe_over_streamable_http(ping_status))
    assert methods == ["ping"], "a 401/403 on ping must not be masked by an unauthenticated tools/list"
    assert latched is False
    assert exc is not None and exc.error.code == INTERNAL_ERROR


@pytest.mark.parametrize("earlier_tools_call_401", [False, True], ids=["fresh", "after-other-request-401"])
def test_transport_http_500_on_ping_still_falls_back_to_list_tools(earlier_tools_call_401: bool) -> None:
    methods, latched, exc = asyncio.run(_probe_over_streamable_http(500, earlier_tools_call_401=earlier_tools_call_401))
    assert methods == ["ping", "tools/list"]
    assert (latched, exc) == (True, None)


def test_probe_hands_back_the_tools_page_it_listed_and_refresh_does_not_list_again() -> None:
    session = _FakeSession()
    srv = _server(session)
    assert asyncio.run(srv._keepalive_probe()) is None, "a ping probe has no tool list"

    srv._ping_unsupported = True
    page = asyncio.run(srv._keepalive_probe())
    assert (page.tools, session.lists) == ([], 1)

    asyncio.run(srv._refresh_tools(keepalive_page=page))
    assert session.lists == 1, "the refresh must use the page the keepalive fetched"


def _late_tool(item_id: str) -> str:
    return item_id


def test_list_tools_keepalive_registers_a_changed_tool_list(hermes_home, monkeypatch: pytest.MonkeyPatch) -> None:
    """A 2026-07-28 server has no ``ping``, so its keepalive is ``tools/list``; a stateless one has no
    stream to announce a change on either. The keepalive's list is registered: a tool added or removed
    while Hermes is connected arrives without a restart, and an unchanged list registers nothing."""
    from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
    from tests.waiting import wait_until
    from tools.mcp import models
    from tools.mcp.manager import discover_mcp_tools
    from tools.registry import registry

    monkeypatch.setattr(models, "_MIN_KEEPALIVE_INTERVAL", 0.05)
    monkeypatch.setattr(models, "_DEFAULT_KEEPALIVE_INTERVAL", 0.05)
    with reset_mcp_state(), RunningFakeHttpMcpServer(stateless=True) as srv:
        hermes_home.write_config({"mcp_servers": {"gw": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        read_item = registry.get_entry("mcp__gw__read_item")
        assert read_item is not None and registry.get_entry("mcp__gw__write_item") is not None
        assert registry.get_entry("mcp__gw__late_tool") is None

        lists = srv.faults.methods_seen.count("tools/list")
        wait_until(lambda: srv.faults.methods_seen.count("tools/list") >= lists + 3, timeout=10.0,
                   what="three tools/list keepalives")
        assert registry.get_entry("mcp__gw__read_item") is read_item, "an unchanged list must not register again"

        srv._mcp.add_tool(_late_tool, name="late_tool", description="Added while Hermes is connected.")
        srv._mcp.remove_tool("write_item")
        wait_until(
            lambda: registry.get_entry("mcp__gw__late_tool") is not None
            and registry.get_entry("mcp__gw__write_item") is None,
            timeout=10.0,
            what="late_tool registered and write_item gone after a keepalive",
        )
        assert srv.faults.methods_seen.count("initialize") + srv.faults.methods_seen.count("server/discover") == 1
