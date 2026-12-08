"""Cross-process and native HTTP coverage for opt-in MCP request budgets."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError

from tools.mcp import connection, request_budget
from tools.mcp.transport import _build_mcp_http_client

pytestmark = pytest.mark.skipif(os.name != "posix", reason="The opt-in ledger uses POSIX flock")

_BUDGET = {"per_minute": 1, "per_hour": 5}
_ENDPOINT = "https://quota.invalid/mcp"


def test_independent_processes_share_rolling_windows(tmp_path):
    path = tmp_path / "ledger.json"
    command = (
        "import pathlib, sys; from tools.mcp.request_budget import reserve; "
        "print(reserve(pathlib.Path(sys.argv[1]), 1, 2, now=int(sys.argv[2])))"
    )

    def admitted_at(timestamp):
        output = subprocess.check_output(
            [sys.executable, "-B", "-c", command, str(path), str(timestamp)],
            text=True, timeout=10,
        )
        return float(output)

    assert admitted_at(1000) == 0
    assert admitted_at(1001) == 59
    assert admitted_at(1060) == 0
    assert admitted_at(1120) == 3480
    state = json.loads(path.read_text())
    assert set(state) == {"requests", "cooldown_until"}
    assert state["requests"] == [1000, 1060]


def test_corruption_and_links_do_not_reset_the_budget(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text("partial")
    path.chmod(0o600)
    assert request_budget.reserve(path, 1, 5, now=1000) == 3600
    link = tmp_path / "linked.json"
    link.symlink_to(path)
    with pytest.raises(OSError):
        request_budget.reserve(link, 1, 5, now=1000)


@pytest.mark.asyncio
async def test_native_client_blocks_before_the_wire_and_shares_provider_cooldown(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    httpx = connection.sdk_httpx()
    outbound = []
    status_codes = iter([200, 429, 200])
    clock = [1000]
    monkeypatch.setattr(request_budget, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))

    async def wire(request):
        outbound.append((str(request.url), request.headers.get("authorization"), request.content))
        status = next(status_codes)
        return httpx.Response(status, headers={"Retry-After": "900"} if status == 429 else {}, json={"ok": True})

    first, peer = {}, {}
    async with _client(wire, first) as client, _client(wire, peer) as other:
        assert (await client.post(_ENDPOINT, content=b"first")).status_code == 200
        blocked = await other.post(_ENDPOINT, content=b"must not reach wire")
        assert blocked.status_code == peer["status"] == 429
        clock[0] += 60
        assert (await client.post(_ENDPOINT, content=b"provider cooldown")).status_code == 429
        assert first["budget_retry_at"] == 1960
        clock[0] += 60
        shared = await other.post(_ENDPOINT, content=b"still in provider cooldown")
        assert shared.headers["retry-after"] == "840"
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / "another-profile"))
        async with _client(wire, {}) as isolated:
            assert (await isolated.post(_ENDPOINT, content=b"other profile")).status_code == 200

    assert outbound == [
        (_ENDPOINT, "Bearer fixture", b"first"),
        (_ENDPOINT, "Bearer fixture", b"provider cooldown"),
        (_ENDPOINT, "Bearer fixture", b"other profile"),
    ]
    state_path = next(tmp_path.glob("cache/mcp-request-budgets/*.json"))
    assert "fixture" not in state_path.read_text()


@pytest.mark.asyncio
async def test_budgeted_connection_cannot_fall_back_to_sse():
    connector = connection.MCPServerTask("fixture")
    with pytest.raises(ValueError, match="requires Streamable HTTP"):
        await connector._run_http({"url": _ENDPOINT, "transport": "sse", "request_budget": _BUDGET})


@pytest.mark.asyncio
async def test_cooldown_parks_before_using_the_reconnect_budget(monkeypatch):
    connector = connection.MCPServerTask("fixture")
    connector._config = {"request_budget": _BUDGET}
    monkeypatch.setattr(connection, "time", SimpleNamespace(monotonic=lambda: 1000))
    connector._http_rejection = {"status": 429, "budget_retry_at": 1900}
    wait = AsyncMock(return_value="self-probe")
    monkeypatch.setattr(connector, "_wait_for_reconnect_or_shutdown", wait)
    budget = connection._RetryBudget()
    assert await connector._on_transport_error(ConnectionError("quota"), budget) is True
    wait.assert_awaited_once_with(timeout=900)
    assert budget.initial_retries == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("rejection", [{"status": 429}, {"status": 429, "budget_retry_at": 999}])
async def test_unrelated_or_expired_429_uses_normal_retry(rejection, monkeypatch):
    connector = connection.MCPServerTask("fixture")
    connector._config = {"request_budget": _BUDGET}
    connector._http_rejection = rejection
    ordinary = AsyncMock(return_value=True)
    monkeypatch.setattr(connection, "time", SimpleNamespace(monotonic=lambda: 1000))
    monkeypatch.setattr(connector, "_on_initial_connect_error", ordinary)
    assert await connector._on_transport_error(ConnectionError("different failure"), connection._RetryBudget())
    ordinary.assert_awaited_once()


@pytest.mark.asyncio
async def test_budget_uses_the_native_clients_normalized_endpoint(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    httpx = connection.sdk_httpx()
    admit, _ = request_budget.build_request_budget(_BUDGET, "https://quota.invalid:443/mcp", httpx)
    request = httpx.Request("POST", _ENDPOINT)
    assert await admit(request) is None
    assert (await admit(request)).status_code == 429


def test_ledger_initialization_is_serialized_before_the_ledger_exists(tmp_path):
    path = tmp_path / "ledger.json"
    with request_budget._lock_file(path.with_suffix(".lock"), os.O_CREAT):
        with pytest.raises(BlockingIOError):
            request_budget.reserve(path, 1, 5, now=1000)
        assert not path.exists()
    assert request_budget.reserve(path, 1, 5, now=1000) == 0


@pytest.mark.asyncio
async def test_same_origin_redirect_captures_cooldown_but_oauth_requests_are_excluded(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    httpx = connection.sdk_httpx()
    calls = []

    async def wire(request):
        calls.append(request.url.path)
        if request.url.path == "/mcp":
            return httpx.Response(307, headers={"Location": "/relocated"})
        if request.url.path == "/relocated":
            return httpx.Response(429, headers={"Retry-After": "900"})
        return httpx.Response(200)

    async with _client(wire, {}, {"per_minute": 5, "per_hour": 9}) as client:
        assert (await client.post(_ENDPOINT)).status_code == 429
        assert (await client.post(_ENDPOINT)).status_code == 429
        assert (await client.post("https://quota.invalid/oauth/token")).status_code == 200

    assert calls == ["/mcp", "/relocated", "/oauth/token"]
    state_path = next(tmp_path.glob("cache/mcp-request-budgets/*.json"))
    assert len(json.loads(state_path.read_text())["requests"]) == 2


def _client(wire, sink, budget=_BUDGET):
    httpx = connection.sdk_httpx()
    with patch.object(httpx, "AsyncHTTPTransport", return_value=httpx.MockTransport(wire)):
        with patch("tools.mcp.transport._mcp_proxy_mounts", return_value=None):
            return _build_mcp_http_client(
                httpx, _ENDPOINT, headers={"Authorization": "Bearer fixture"},
                timeout=httpx.Timeout(5), ssl_verify=True, client_cert=None,
                rejection_sink=sink, request_budget=budget,
            )


@pytest.mark.asyncio
async def test_native_sdk_keeps_the_session_after_local_denial(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    httpx = connection.sdk_httpx()
    requests = []
    notification_received = asyncio.Event()
    clock = [1000]
    monkeypatch.setattr(request_budget, "time", SimpleNamespace(time=lambda: clock[0], monotonic=lambda: clock[0]))

    async def wire(request):
        rpc = json.loads(request.content)
        method = rpc["method"]
        requests.append(method)
        if method == "notifications/initialized":
            notification_received.set()
            return httpx.Response(202)
        if method == "initialize":
            result = {
                "protocolVersion": rpc["params"]["protocolVersion"],
                "serverInfo": {"name": "fixture", "version": "1.0"},
                "capabilities": {"tools": {}},
            }
        else:
            assert method == "tools/list"
            result = {"tools": [{"name": "fixture", "inputSchema": {"type": "object"}}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": result})

    async with _client(wire, {}, {"per_minute": 3, "per_hour": 10}) as client:
        async with streamable_http_client(_ENDPOINT, http_client=client) as streams:
            async with ClientSession(streams[0], streams[1]) as session:
                await session.initialize()
                await asyncio.wait_for(notification_received.wait(), timeout=5)
                assert (await session.list_tools()).tools[0].name == "fixture"
                with pytest.raises(MCPError, match="Shared MCP request budget cooling down"):
                    await session.list_tools()
                assert requests == ["initialize", "notifications/initialized", "tools/list"]
                clock[0] += 60
                assert (await session.list_tools()).tools[0].name == "fixture"
                assert requests == ["initialize", "notifications/initialized", "tools/list", "tools/list"]
