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


def test_2026_07_28_keepalive_probe_skips_ping_and_list_tools_over_streamable_http() -> None:
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    httpx_mod = sdk_httpx()
    methods: list[str] = []

    def handle(request):
        msg = json.loads(request.content)
        method = msg["method"]
        methods.append(method)
        if method == "server/discover":
            return httpx_mod.Response(
                200,
                json={
                    "jsonrpc": "2.0",
                    "id": msg["id"],
                    "result": {
                        "supportedVersions": ["2026-07-28"],
                        "capabilities": {"tools": {}},
                        "ttlMs": 60_000,
                    },
                },
            )
        if method == "ping":
            return httpx_mod.Response(
                200,
                json={"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "Method not found: ping"}},
            )
        result = {"tools": [{"name": "calendar", "inputSchema": {"type": "object"}}]}
        return httpx_mod.Response(200, json={"jsonrpc": "2.0", "id": msg["id"], "result": result})

    async def _run() -> tuple[list[str], bool]:
        srv = MCPServerTask("modern")
        hooks = {"response": [_make_http_rejection_recorder(srv._http_rejection)]}
        async with httpx_mod.AsyncClient(transport=httpx_mod.MockTransport(handle), event_hooks=hooks) as client:
            async with streamable_http_client("https://mcp.example.test/mcp", http_client=client) as streams:
                async with ClientSession(*streams) as session:
                    srv.initialize_result = await session.discover()
                    srv.session = session
                    methods.clear()
                    await srv._keepalive_probe()
                    await srv._keepalive_probe()
                    return list(methods), srv._ping_unsupported

    probe_methods, ping_unsupported = asyncio.run(_run())
    assert probe_methods == ["server/discover", "server/discover"]
    assert ping_unsupported is False


def test_2026_07_28_stateless_http_skips_idle_keepalive_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    import tools.mcp.models as mcp_models
    from tests.waiting import async_wait_until

    monkeypatch.setattr(mcp_models, "_MIN_KEEPALIVE_INTERVAL", 0.01)
    monkeypatch.setattr(mcp_models, "_DEFAULT_KEEPALIVE_INTERVAL", 0.01)

    class _ModernSession:
        protocol_version = "2026-07-28"

        def __init__(self) -> None:
            self.calls: list[str] = []
            self.discover_seen = asyncio.Event()

        async def send_ping(self) -> None:
            self.calls.append("ping")
            raise MCPError(METHOD_NOT_FOUND, "Method not found: ping")

        async def list_tools(self) -> SimpleNamespace:
            self.calls.append("tools/list")
            return SimpleNamespace(tools=[])

        async def send_discover(self, version: str) -> dict:
            self.calls.append(f"server/discover:{version}")
            self.discover_seen.set()
            return {"supportedVersions": ["2026-07-28"]}

    async def _run_lifecycle(has_session_id: bool, config: dict) -> tuple[list[str], bool]:
        srv = MCPServerTask("modern_loop")
        srv._config = config
        srv._http_has_session_id = has_session_id
        session = _ModernSession()
        srv.session = session
        srv.initialize_result = SimpleNamespace(supported_versions=["2026-07-28"], capabilities=SimpleNamespace(tools=object()))

        waiter = asyncio.ensure_future(srv._wait_for_lifecycle_event())
        expect_probe = has_session_id or config.get("keepalive_interval") is not None
        if expect_probe:
            await asyncio.wait_for(session.discover_seen.wait(), timeout=2.0)
        await async_wait_until(lambda: srv._session_proven, timeout=2.0, what="session marked proven")
        srv._shutdown_event.set()
        reason = await asyncio.wait_for(waiter, timeout=2.0)
        assert reason == "shutdown"
        return session.calls, srv._session_proven

    stateless_calls, stateless_proven = asyncio.run(
        _run_lifecycle(False, {"url": "https://mcp.example.test/mcp"})
    )
    assert stateless_calls == []
    assert stateless_proven is True

    explicit_calls, explicit_proven = asyncio.run(
        _run_lifecycle(False, {"url": "https://mcp.example.test/mcp", "keepalive_interval": 0.01})
    )
    assert explicit_calls
    assert all(call == "server/discover:2026-07-28" for call in explicit_calls)
    assert explicit_proven is True

    stateful_calls, stateful_proven = asyncio.run(
        _run_lifecycle(True, {"url": "https://mcp.example.test/mcp"})
    )
    assert stateful_calls
    assert all(call == "server/discover:2026-07-28" for call in stateful_calls)
    assert stateful_proven is True


@pytest.mark.parametrize(
    ("session_version", "init_version", "supported_versions", "expected_version", "expected_pingless"),
    [
        pytest.param("2025-11-25", None, ["2025-11-25", "2026-07-28"], "2025-11-25", False, id="session-legacy-mixed"),
        pytest.param("2026-07-28", None, ["2025-11-25", "2026-07-28"], "2026-07-28", True, id="session-modern-mixed"),
        pytest.param(None, "2025-11-25", ["2025-11-25", "2026-07-28"], "2025-11-25", False, id="init-legacy-mixed"),
        pytest.param(None, None, ["2025-11-25", "2026-07-28"], None, False, id="unnegotiated-mixed"),
        pytest.param(None, None, ["2026-07-28"], None, False, id="unnegotiated-modern-only"),
    ],
)
def test_negotiated_protocol_version_ignores_advertised_supported_versions(
    session_version: str | None,
    init_version: str | None,
    supported_versions: list[str],
    expected_version: str | None,
    expected_pingless: bool,
) -> None:
    srv = MCPServerTask("version_check")
    srv.session = SimpleNamespace(protocol_version=session_version)
    srv.initialize_result = SimpleNamespace(
        protocol_version=init_version,
        supported_versions=supported_versions,
    )
    assert srv._negotiated_protocol_version() == expected_version
    assert srv._session_is_pingless() is expected_pingless


def test_2026_07_28_probe_without_send_discover_fails_without_proving_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import tools.mcp.models as mcp_models

    monkeypatch.setattr(mcp_models, "_MIN_KEEPALIVE_INTERVAL", 0.01)
    monkeypatch.setattr(mcp_models, "_DEFAULT_KEEPALIVE_INTERVAL", 0.01)

    srv = MCPServerTask("no_discover")
    srv._config = {"url": "https://mcp.example.test/mcp", "keepalive_interval": 0.01}
    srv.session = SimpleNamespace(protocol_version="2026-07-28")
    srv.initialize_result = SimpleNamespace(capabilities=SimpleNamespace(tools=object()))

    with pytest.raises(AttributeError):
        asyncio.run(srv._keepalive_probe())

    reason = asyncio.run(asyncio.wait_for(srv._wait_for_lifecycle_event(), timeout=2.0))
    assert reason == "reconnect"
    assert srv._session_proven is False


def test_http_session_id_callback_tracks_only_successful_session_responses() -> None:
    httpx_mod = sdk_httpx()
    srv = MCPServerTask("session_id_hook")
    hook = _make_http_rejection_recorder(srv._http_rejection, on_session_id=srv._mark_http_session_id)
    req = httpx_mod.Request("POST", "https://mcp.example.test/mcp", content=b'{"jsonrpc":"2.0","id":1,"method":"server/discover"}')

    asyncio.run(hook(httpx_mod.Response(401, request=req, headers={"mcp-session-id": "ignored"})))
    assert srv._http_has_session_id is False

    asyncio.run(hook(httpx_mod.Response(200, request=req, headers={"mcp-session-id": "sess-123"})))
    assert srv._http_has_session_id is True
