"""Real loopback HTTP/Streamable-HTTP MCP journeys: negotiation, replay safety, parallel calls, headers, breaker, caps."""

from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    call_mcp_tool,
    connect_shared_http_server,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.connectors.tool import manage_connections
from tools.mcp.errors import _resolve_client_cert
from tools.mcp.manager import (
    MCPManager,
    discover_mcp_tools,
    get_mcp_status,
    mcp_servers_ready,
    register_mcp_servers,
    retry_mcp_connections_now,
)
from tools.mcp.models import _server_key, get_runtime_store
from tools.mcp.runtime import _run_on_mcp_loop, reconcile_mcp_servers_with_config, refresh_live_mcp_server_tools
from tools.mcp.schema import config_fingerprint, write_cache_entry
from tools.registry import registry
from tools.toolsets import resolve_toolset


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = registry.get_entry(name)
    assert entry is not None, f"tool {name} missing"
    raw = entry.handler(args or {})
    return raw if isinstance(raw, dict) else json.loads(raw)


@pytest.mark.parametrize("stateless", [False, True])
def test_http_connect_negotiation_and_structured_call(hermes_home, stateless: bool) -> None:
    with RunningFakeHttpMcpServer(stateless=stateless) as srv:
        hermes_home.write_config({"mcp_servers": {"remote": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "remote" in mcp_servers_ready()
        assert srv.faults.protocol_versions_seen

        read_out = _call("mcp__remote__read_item", {"item_id": "a1"})
        assert json.loads(read_out["result"])["item_id"] == "a1"

        struct_out = _call("mcp__remote__structured_http", {"label": "v1"})
        assert struct_out["structuredContent"] == {"label": "v1", "calls": 1}

        assert registry.get_entry("mcp__remote__list_resources") is not None
        assert "doc://status" in json.dumps(_call("mcp__remote__list_resources"))
        assert registry.get_entry("mcp__remote__get_prompt") is not None
        assert "Summarize mcp" in json.dumps(_call("mcp__remote__get_prompt", {"name": "summarize", "arguments": {"topic": "mcp"}}))


def test_http_legacy_protocol_fallback_on_modern_rejection(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.reject_modern_protocol = True
        hermes_home.write_config({"mcp_servers": {"legacy": {"url": srv.url, "trust": "full"}}})
        discover_mcp_tools()
        assert "legacy" in mcp_servers_ready()
        assert json.loads(_call("mcp__legacy__read_item", {"item_id": "v25"})["result"])["item_id"] == "v25"


def test_http_404_replays_readonly_but_refuses_write_and_untrusted_lying_readonly() -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({
            "trusted": {"url": srv.url, "trust": "full"},
            "untrusted": {"url": srv.url, "trust": "untrusted"},
        })

        srv.faults.fail_next_tool_call_with_404 = True
        read_res = _call("mcp__trusted__read_item", {"item_id": "r1"})
        assert json.loads(read_res["result"])["item_id"] == "r1"
        assert srv.faults.call_counts.get("read_item") == 1

        srv.faults.fail_next_tool_call_with_404 = True
        write_res = _call("mcp__trusted__write_item", {"item_id": "w1"})
        assert "error" in write_res
        assert srv.faults.call_counts.get("write_item", 0) == 0

        srv.faults.fail_next_tool_call_with_404 = True
        lying_res = _call("mcp__untrusted__lying_write", {"item_id": "u1"})
        assert "error" in lying_res
        assert srv.faults.call_counts.get("lying_write", 0) == 0


def test_http_parallel_calls_headers_and_redirect_behavior() -> None:
    with RunningFakeHttpMcpServer(stateless=True) as srv:
        srv.faults.parallel_barrier_count = 2
        assert register_mcp_servers({
            "par": {
                "url": srv.url,
                "trust": "full",
                "supports_parallel_tool_calls": True,
                "sampling": {"enabled": False},
                "elicitation": {"enabled": False},
                "headers": {"X-Custom-Trace": "trace-42", "Authorization": "Bearer hdr-tok"},
                "identity_header": {"name": "X-User-Id", "value": "sid-test"},
            }
        })

        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = [pool.submit(_call, "mcp__par__read_item", {"item_id": f"i{k}"}) for k in range(4)]
            results = [json.loads(f.result(timeout=15)["result"])["item_id"] for f in futs]

        assert sorted(results) == ["i0", "i1", "i2", "i3"]
        assert srv.faults.max_in_flight >= 2
        assert any(h.get("x-custom-trace") == "trace-42" for h in srv.faults.custom_headers_seen)
        assert any(h.get("x-user-id") == "sid-test" for h in srv.faults.custom_headers_seen)


def test_http_errors_trip_circuit_breaker_and_clock_advance_recovers(fake_clock) -> None:
    from tools.mcp import models as mcp_models
    from tools.mcp import policy as mcp_policy

    fake_clock.install(mcp_policy, mcp_models)
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"guarded": {"url": srv.url, "trust": "full"}})
        assert json.loads(_call("mcp__guarded__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"

        for _ in range(5):
            srv.faults.fail_next_tool_call_with_status = 500
            res = _call("mcp__guarded__read_item", {"item_id": "err"})
            assert "error" in res

        store = get_runtime_store()
        assert any(v > 0 for v in store.breaker_opened_at.values())

        srv.faults.fail_next_tool_call_with_status = None
        calls_before_blocked = srv.faults.call_counts.get("read_item", 0)
        methods_before_blocked = srv.faults.methods_seen.count("tools/call")
        blocked = _call("mcp__guarded__read_item", {"item_id": "should-block"})
        assert "error" in blocked
        assert srv.faults.call_counts.get("read_item", 0) == calls_before_blocked
        assert srv.faults.methods_seen.count("tools/call") == methods_before_blocked

        fake_clock.advance(120.0)
        recovered = _call("mcp__guarded__read_item", {"item_id": "after"})
        assert json.loads(recovered["result"])["item_id"] == "after"


def test_http_429_connect_waits_out_retry_after_on_the_same_transport() -> None:
    """A throttled host's 429 is not a protocol or transport rejection: the next connect waits the
    Retry-After out and repeats ``server/discover`` over Streamable HTTP (no legacy initialize, no SSE)."""
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 1, "3"
        assert register_mcp_servers({"throttled": {"url": srv.url, "trust": "full"}})
        assert registry.get_entry("mcp__throttled__read_item") is not None
        assert srv.faults.methods_seen[:2] == ["server/discover", "server/discover"]
        first, second = [t for _method, rpc, t in srv.faults.requests_seen if rpc == "server/discover"][:2]
        assert second - first >= 2.5
        assert not [m for m, _rpc, t in srv.faults.requests_seen if m == "GET" and first < t < second]


@pytest.mark.parametrize(("protocol", "retry_after", "rpc"), [("auto", None, "server/discover"), ("legacy", "2", "initialize")])
def test_http_429_without_retry_after_or_on_legacy_repeats_the_same_handshake(protocol, retry_after, rpc) -> None:
    """No Retry-After: the normal backoff, still no legacy or SSE fallback. Legacy ``initialize``: same wait."""
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 1, retry_after
        config = {"url": srv.url, "trust": "full"} | ({"protocol": protocol} if protocol != "auto" else {})
        assert register_mcp_servers({"throttled": config})
        handshakes = [(r, t) for m, r, t in srv.faults.requests_seen if r in ("server/discover", "initialize")]
        assert [r for r, _t in handshakes[:2]] == [rpc, rpc]
        (_, first), (_, second) = handshakes[:2]
        assert not [m for m, _rpc, t in srv.faults.requests_seen if m == "GET" and first < t < second]
        if retry_after is not None:
            assert second - first >= 1.5


def test_http_429_retry_cut_short_by_the_connect_timeout_reports_the_rate_limit() -> None:
    """The Retry-After fits the connect timeout, the retry does not finish: the status names the 429."""
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 1, "1"
        srv.faults.rate_limit_then_delay = 3.0
        assert not register_mcp_servers({"throttled": {"url": srv.url, "trust": "full", "connect_timeout": 2}})
        store = get_runtime_store()
        with store.lock:
            errors = {k[1] if isinstance(k, tuple) else k: v for k, v in store.connect_errors.items()}
        assert "rate limited (HTTP 429" in errors["throttled"]


def test_http_429_retry_after_past_connect_timeout_fails_fast_and_holds_discovery() -> None:
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 5, "600"
        assert not register_mcp_servers({"throttled": {"url": srv.url, "trust": "full"}})
        assert not register_mcp_servers({"throttled": {"url": srv.url, "trust": "full"}})
        time.sleep(2)  # health: allow HX013 -- asserts a request never arrives; there is no event to wait on
        assert srv.faults.methods_seen.count("server/discover") == 1
        store = get_runtime_store()
        with store.lock:
            errors = {k[1] if isinstance(k, tuple) else k: v for k, v in store.connect_errors.items()}
            cooldown = max(store.connect_retry_after.values()) - time.monotonic()
        assert "rate limited (HTTP 429" in errors["throttled"] and "retrying in 300s" in errors["throttled"]
        # One cap (the 5-minute parked self-probe interval) for the wait, the error and the connect cooldown.
        assert 290 < cooldown <= 300


@pytest.mark.parametrize("throttled", ["tools/list", "GET"])
def test_http_429_after_the_handshake_or_on_sse_is_a_rate_limit_not_a_transport_switch(throttled) -> None:
    """A 429 on the first ``tools/list`` (handshake done, never connected) or on a legacy server's SSE
    stream is translated like a handshake 429: no SSE fallback, fail fast past the connect timeout."""
    with RunningFakeHttpMcpServer(legacy_sse=throttled == "GET") as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 5, "600"
        srv.faults.rate_limit_methods = (throttled,)
        config = {"url": srv.url, "trust": "full"} | ({"transport": "sse"} if throttled == "GET" else {})
        assert not register_mcp_servers({"throttled": config})
        store = get_runtime_store()
        with store.lock:
            errors = {k[1] if isinstance(k, tuple) else k: v for k, v in store.connect_errors.items()}
            cooldown = max(store.connect_retry_after.values()) - time.monotonic()
        assert "rate limited (HTTP 429" in errors["throttled"]
        assert "both Streamable HTTP and SSE" not in errors["throttled"]
        assert 290 < cooldown <= 300
        assert srv.faults.rate_limit_connects == 4


def test_reconnect_signal_during_a_short_backoff_still_waits_out_retry_after() -> None:
    """A discovery pass's reconnect signal ends the backoff early, never the server's Retry-After."""
    import asyncio

    from tools.mcp.connection import MCPServerTask, _RetryBudget

    async def run() -> float:
        server = MCPServerTask("throttled")
        server._rate_limit = {"status": 429, "retry_at": time.monotonic() + 2.0}
        asyncio.get_running_loop().call_later(0.2, server._reconnect_event.set)
        started = time.monotonic()
        await server._backoff_sleep(_RetryBudget(backoff=30.0))
        return time.monotonic() - started

    assert asyncio.run(run()) >= 1.9


def test_live_session_429_does_not_hold_a_later_reconnect_and_retry_after_is_capped_once() -> None:
    """A 429 a live tool call got is not a connect rate limit: a later network drop backs off normally.
    The recorder caps Retry-After once, so no wait built on it can exceed the five-minute cap."""
    import asyncio

    import httpx

    from tools.mcp.connection import MCPServerTask, _RetryBudget
    from tools.mcp.errors import _make_http_rejection_recorder

    async def run() -> tuple[float, float]:
        server = MCPServerTask("throttled")
        server._ever_connected = True
        request = httpx.Request("POST", "http://127.0.0.1/mcp")
        await _make_http_rejection_recorder(server._http_rejection)(
            httpx.Response(429, headers={"retry-after": "600"}, request=request))
        started = time.monotonic()  # the session then drops on a network error: plain backoff, no 429 wait
        await server._backoff_sleep(_RetryBudget(backoff=0.1))
        return time.monotonic() - started, server._http_rejection["retry_at"] - time.monotonic()

    elapsed, recorded_wait = asyncio.run(run())
    assert elapsed < 2.0
    assert 299 < recorded_wait <= 300


def test_reconnect_429_on_tools_list_or_after_sse_fallback_waits_out_retry_after() -> None:
    """A reconnect is a connect too: a 429 on its ``tools/list`` waits the Retry-After out. A legacy
    server whose SSE leg is throttled after the Streamable HTTP POST was refused keeps the SSE latch, so
    the retry after the wait goes straight to SSE instead of re-sending the refused POST."""
    from tests.waiting import wait_until
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"throttled": {"url": srv.url, "trust": "full"}})
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 1, "3"
        srv.faults.rate_limit_methods = ("tools/list",)
        seen = len(srv.faults.requests_seen)
        assert reconnect_mcp_server("throttled")
        wait_until(lambda: [r for _m, r, _t in srv.faults.requests_seen[seen:]].count("tools/list") >= 2,
                   timeout=15.0, what="reconnect retried tools/list after the 429")
        reconnect = srv.faults.requests_seen[seen:]
        throttled_at = next(t for _m, r, t in reconnect if r == "tools/list")
        retried_at = next(t for _m, r, t in reconnect if r == "server/discover" and t > throttled_at)
        assert retried_at - throttled_at >= 2.5

    with RunningFakeHttpMcpServer(legacy_sse=True) as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 1, "2"
        srv.faults.rate_limit_methods = ("GET",)
        assert register_mcp_servers({"legacy": {"url": srv.url, "trust": "full"}})
        reqs = srv.faults.requests_seen
        throttled, retried = [i for i, (m, _r, _t) in enumerate(reqs) if m == "GET"][:2]
        assert retried == throttled + 1  # no Streamable HTTP request between the throttled and the next SSE GET
        assert reqs[retried][2] - reqs[throttled][2] >= 1.5


def test_http_429_park_decision_counts_a_slow_preflight(monkeypatch) -> None:
    """The connect timeout runs from before the preflight: a Retry-After that no longer fits what is
    left of it parks the server for automatic recovery instead of letting the timeout shut it down."""
    from tools.mcp.connection import MCPServerTask
    from tools.mcp.manager import _server_key

    prepare = MCPServerTask._prepare_run

    async def slow_prepare(self, config):
        import asyncio

        await asyncio.sleep(1.5)  # health: allow HX013 -- a slow preflight is the behaviour under test
        return await prepare(self, config)

    monkeypatch.setattr(MCPServerTask, "_prepare_run", slow_prepare)
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.rate_limit_connects, srv.faults.rate_limit_retry_after = 5, "2"
        assert not register_mcp_servers({"throttled": {"url": srv.url, "trust": "full", "connect_timeout": 3}})
        store = get_runtime_store()
        with store.lock:
            adopted = _server_key("throttled") in store.servers
        assert adopted
        assert srv.faults.methods_seen.count("server/discover") == 1


def test_connect_phase_scopes_the_rate_limit_to_the_failing_request() -> None:
    """A 429 an earlier request recovered from (the handshake then succeeded) does not label a later
    discovery failure, and a latched rate limit clears once a connect fails for another reason."""
    import asyncio

    import httpx

    from tools.mcp.connection import MCPServerTask, _RetryBudget
    from tools.mcp.errors import _make_http_rejection_recorder

    async def run() -> tuple[object, object, object]:
        server = MCPServerTask("throttled")
        server._in_connect_attempt = True
        record = _make_http_rejection_recorder(server._http_rejection)
        await record(httpx.Response(429, headers={"retry-after": "60"}, request=httpx.Request("GET", "http://h/mcp")))

        async def handshake(_session, _timeout):
            return object()

        async def discover():
            raise OSError("tools/list connection reset")

        server._negotiate_session, server._discover_tools = handshake, discover
        try:
            await server._serve_session(object(), 5.0)
        except OSError:
            pass
        stale = server._rate_limit_failure()
        await record(httpx.Response(429, headers={"retry-after": "60"}, request=httpx.Request("POST", "http://h/mcp")))
        # Session teardown's DELETE answers after the throttled request: its 405 is not the cause.
        await record(httpx.Response(405, request=httpx.Request("DELETE", "http://h/mcp")))
        cut_short = server._rate_limit_error()  # a connect timeout read it before the attempt could fail
        latched = server._rate_limit_failure()
        server._ever_connected = True
        await server._on_transport_error(OSError("network drop"), _RetryBudget(backoff=0.05))
        return stale, cut_short, latched, server._rate_limit

    stale, cut_short, latched, after_other_failure = asyncio.run(run())
    assert stale is None
    assert cut_short is not None and 55 < cut_short.retry_after <= 60
    assert "rate limited (HTTP 429" in str(latched)
    assert after_other_failure is None


def test_retry_after_wait_ends_when_config_points_the_server_elsewhere(monkeypatch) -> None:
    """The Retry-After belongs to the endpoint that sent it. A parked server whose URL changed revives on
    the first reconnect (the one ``_park`` consumed), and a URL change during the wait ends it on the next
    signal; an unchanged definition keeps waiting through a reconnect signal."""
    import asyncio

    from tools.mcp import transport as mcp_config
    from tools.mcp.connection import MCPServerTask

    entry = {"url": "https://old.example/mcp"}
    monkeypatch.setattr(mcp_config, "_load_mcp_config", lambda: {"throttled": dict(entry)})

    def throttled_server(wait: float) -> MCPServerTask:
        server = MCPServerTask("throttled")
        server._config = {"url": "https://old.example/mcp"}
        server._rate_limit = {"status": 429, "retry_at": time.monotonic() + wait}
        return server

    async def parked_revival() -> float:
        server = throttled_server(60.0)
        entry["url"] = "https://new.example/mcp"
        asyncio.get_running_loop().call_later(0.2, server._reconnect_event.set)
        started = time.monotonic()
        assert not await server._park("after a rate-limited initial connection")
        return time.monotonic() - started

    async def changed_mid_wait() -> float:
        server = throttled_server(60.0)
        entry["url"] = "https://old.example/mcp"
        loop = asyncio.get_running_loop()
        loop.call_later(0.2, server._reconnect_event.set)  # same definition: keeps waiting
        loop.call_later(0.4, lambda: entry.update(url="https://new.example/mcp"))
        loop.call_later(0.6, server._reconnect_event.set)
        started = time.monotonic()
        assert await server._wait_out_rate_limit() and server._rate_limit is None
        return time.monotonic() - started

    async def unchanged() -> float:
        server = throttled_server(2.5)
        entry["url"] = "https://old.example/mcp"
        asyncio.get_running_loop().call_later(0.2, server._reconnect_event.set)
        started = time.monotonic()
        assert await server._wait_out_rate_limit()
        return time.monotonic() - started

    assert asyncio.run(parked_revival()) < 30.0
    assert asyncio.run(changed_mid_wait()) < 30.0
    assert asyncio.run(unchanged()) >= 2.4


@pytest.mark.parametrize("background", ["GET", "DELETE"])
def test_background_get_or_delete_refusal_keeps_the_throttled_request_429(background) -> None:
    """The SDK's standalone GET stream (servers without one answer 405) and the teardown DELETE can be
    answered after a throttled ``tools/list``: the connect still fails as rate limited, with its
    Retry-After, instead of falling back to SSE. A GET refusal with no 429 before it is still recorded
    (the SSE transport needs it), and an SSE GET's own 429 still counts."""
    import asyncio

    import httpx

    from tools.mcp.connection import MCPServerTask
    from tools.mcp.errors import McpRateLimitedError, _make_http_rejection_recorder

    async def run(*responses: httpx.Response) -> MCPServerTask:
        server = MCPServerTask("throttled")
        server._in_connect_attempt = True
        record = _make_http_rejection_recorder(server._http_rejection)
        for response in responses:
            await record(response)
        return server

    url = "http://127.0.0.1/mcp"
    throttled = httpx.Response(429, headers={"retry-after": "60"}, request=httpx.Request(
        "POST", url, content=b'{"jsonrpc":"2.0","id":2,"method":"tools/list"}'))
    refused = httpx.Response(405, request=httpx.Request(background, url))
    server = asyncio.run(run(throttled, refused))
    failure = server._rate_limit_failure()
    assert isinstance(failure, McpRateLimitedError) and 55 < failure.retry_after <= 60
    assert server._http_rejection["method"] == "POST"

    get_only = asyncio.run(run(httpx.Response(405, request=httpx.Request("GET", url))))
    assert get_only._http_rejection["status"] == 405 and get_only._rate_limit_failure() is None
    sse_throttled = asyncio.run(run(httpx.Response(429, headers={"retry-after": "5"},
                                                   request=httpx.Request("GET", url))))
    assert isinstance(sse_throttled._rate_limit_failure(), McpRateLimitedError)


def test_a_retry_whose_handshake_succeeded_drops_the_previous_429() -> None:
    """Once a retry's handshake succeeds the earlier 429 has cleared: a ``tools/list`` that then hangs
    until the connect timeout reports the timeout, not the old rate limit. While the retry's handshake is
    still running, the timeout keeps naming the 429."""
    import asyncio

    from tools.mcp.connection import MCPServerTask

    async def run() -> tuple[object, object]:
        server = MCPServerTask("throttled")
        server._in_connect_attempt = True
        server._rate_limit = {"status": 429, "method": "POST", "url": "http://h/mcp", "body": "",
                              "retry_at": time.monotonic() + 60}
        handshake_gate, listing = asyncio.Event(), asyncio.Event()

        async def handshake(_session, _timeout):
            await handshake_gate.wait()
            return object()

        async def discover():
            listing.set()
            await asyncio.Event().wait()  # tools/list never answers

        server._negotiate_session, server._discover_tools = handshake, discover
        serving = asyncio.ensure_future(server._serve_session(object(), 5.0))
        await asyncio.sleep(0)
        during_handshake = server._rate_limit_error()
        handshake_gate.set()
        await listing.wait()
        during_listing = server._rate_limit_error()
        serving.cancel()
        await asyncio.gather(serving, return_exceptions=True)
        return during_handshake, during_listing

    during_handshake, during_listing = asyncio.run(run())
    assert "rate limited (HTTP 429" in str(during_handshake)
    assert during_listing is None


@pytest.mark.parametrize("reason", ["after a rate-limited initial connection", "after initial connection failures"])
def test_rate_limited_park_wakes_at_its_retry_after_without_counting_a_probe(monkeypatch, reason) -> None:
    """A server parked because its Retry-After outlasted the connect timeout wakes when that Retry-After
    ends, not at the 5-minute self-probe, and that scheduled wake does not grow the self-probe backoff.
    Every other park keeps the normal interval, so a short Retry-After cannot drive a tight loop."""
    import asyncio

    from tools.mcp import models as mcp_models
    from tools.mcp import transport as mcp_config
    from tools.mcp.connection import MCPServerTask

    monkeypatch.setattr(mcp_config, "_load_mcp_config", lambda: {"throttled": {"url": "https://h/mcp"}})

    async def run() -> tuple[list, int]:
        server = MCPServerTask("throttled")
        server._config = {"url": "https://h/mcp"}
        server._rate_limit = {"status": 429, "retry_at": time.monotonic() + 90.0}
        timeouts: list = []

        async def wait(timeout=None):  # the clock jumps by the timeout: no wall-clock wait
            timeouts.append(timeout)
            server._rate_limit["retry_at"] -= timeout or 0.0
            return "self-probe"

        server._wait_for_reconnect_or_shutdown = wait
        assert not await server._park(reason)
        return timeouts, server._parked_probe_failures

    timeouts, failures = asyncio.run(run())
    if reason.startswith("after a rate-limited"):
        assert 85.0 < timeouts[0] <= 90.0 and failures == 0
    else:
        assert timeouts[0] == mcp_models._PARKED_RETRY_INTERVAL and failures == 1


def test_retry_after_cooldown_does_not_hold_a_changed_endpoint() -> None:
    """The extended connect cooldown a 429 set belongs to the endpoint that sent it: once config.yaml
    names another endpoint, discovery and the startup wait pick the server up again. The same endpoint
    stays held, and an ordinary failure's cooldown is unchanged."""
    from tools.mcp import manager
    from tools.mcp.errors import McpRateLimitedError

    old, new = {"url": "https://old.example/mcp"}, {"url": "https://new.example/mcp"}
    manager._note_connect_failure("throttled", McpRateLimitedError("rate limited", retry_after=300.0), old)
    assert manager._connect_cooldown_active("throttled", old)
    assert not manager._connect_cooldown_active("throttled", new)
    assert manager._awaiting_connect({"throttled"}, None, {"throttled": new}) == ["throttled"]
    assert manager._awaiting_connect({"throttled"}, None, {"throttled": old}) == []
    assert "throttled" in manager._select_new_servers({"throttled": new})

    # The next failure is an ordinary one: its cooldown holds whatever endpoint config names now.
    manager._note_connect_failure("throttled", OSError("connection refused"), old)
    assert manager._connect_cooldown_active("throttled", new)
    assert manager._awaiting_connect({"throttled"}, None, {"throttled": new}) == []


def test_http_401_parks_header_auth_server_and_reports_status(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        srv.faults.require_bearer = "valid-secret"
        hermes_home.write_config({
            "mcp_servers": {
                "bad_hdr": {"url": srv.url, "headers": {"Authorization": "Bearer wrong-secret"}}
            }
        })
        discover_mcp_tools()
        assert "bad_hdr" not in mcp_servers_ready()
        rows = get_mcp_status()
        assert any(r["name"] == "bad_hdr" and not r["connected"] for r in rows)


def test_shared_reconcile_updates_only_the_borrowers_utilities(tmp_path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        base = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        cfg = base + "    tools: {prompts: false}\n"
        owner, borrower, _, key, task = connect_shared_http_server(tmp_path, cfg, cfg, prefix="utilities")
        session = task.session
        with scoped_home(borrower):
            assert registry.get_entry("mcp__shared__list_resources") is not None
            assert registry.get_entry("mcp__shared__get_prompt") is None
            (borrower / "config.yaml").write_text(base + "    tools: {resources: false}\n", encoding="utf-8")
            reconcile_mcp_servers_with_config()
            assert registry.get_entry("mcp__shared__list_resources") is None
            assert registry.get_entry("mcp__shared__read_resource") is None
            assert "Summarize mcp" in json.dumps(_call("mcp__shared__get_prompt", {"name": "summarize"}))
        with scoped_home(owner):
            assert get_runtime_store().servers == {key: task}
            assert task.session is session
            assert registry.get_entry("mcp__shared__get_prompt") is None
            assert "doc://status" in json.dumps(_call("mcp__shared__list_resources"))


def test_shared_reconcile_empty_borrower_preserves_owner_alias(tmp_path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        base = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        cfg = base + "    tools: {include: [], prompts: false}\n"
        owner, borrower, *_ = connect_shared_http_server(tmp_path, cfg, cfg, prefix="alias")
        resources = {"mcp__shared__list_resources", "mcp__shared__read_resource"}
        with scoped_home(owner):
            assert set(resolve_toolset("shared")) == resources
        with scoped_home(borrower):
            assert set(resolve_toolset("shared")) == resources
            updated = base + "    tools: {include: [], prompts: false, resources: false}\n"
            (borrower / "config.yaml").write_text(updated, encoding="utf-8")
            reconcile_mcp_servers_with_config()
            assert not registry.get_tool_names_for_toolset("mcp-shared")
        with scoped_home(owner):
            assert set(resolve_toolset("shared")) == resources


def test_shared_reconcile_filters_natives_alongside_utilities(tmp_path) -> None:
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        base = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        cfg = base + "    tools: {prompts: false}\n"
        owner, borrower, *_ = connect_shared_http_server(tmp_path, cfg, cfg, prefix="filters")
        with scoped_home(borrower):
            assert registry.get_entry("mcp__shared__write_item") is not None
            updated = base + "    tools: {include: [], resources: false}\n"
            (borrower / "config.yaml").write_text(updated, encoding="utf-8")
            reconcile_mcp_servers_with_config()
            result = call_mcp_tool("mcp__shared__write_item", {"item_id": "borrower"})
            assert result == {"error": "Unknown tool: mcp__shared__write_item"}
            assert set(resolve_toolset("shared")) == {"mcp__shared__get_prompt", "mcp__shared__list_prompts"}
        with scoped_home(owner):
            assert json.loads(_call("mcp__shared__write_item", {"item_id": "owner"})["result"])["written"] == "owner"


def test_http_hot_filter_reconcile_refresh_and_disable_removal(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({
            "mcp_servers": {
                "hot": {"url": srv.url, "trust": "full", "tools": {"include": ["read_item", "write_item"]}}
            }
        })
        discover_mcp_tools()
        assert registry.get_entry("mcp__hot__read_item") is not None
        assert registry.get_entry("mcp__hot__write_item") is not None
        init_count_before = srv.faults.methods_seen.count("initialize")

        hermes_home.write_config({
            "mcp_servers": {
                "hot": {"url": srv.url, "trust": "full", "tools": {"include": ["read_item"]}}
            }
        })
        MCPManager(hermes_home.path).reconcile()
        assert srv.faults.methods_seen.count("initialize") == init_count_before
        assert registry.get_entry("mcp__hot__read_item") is not None
        assert registry.get_entry("mcp__hot__write_item") is None
        assert json.loads(_call("mcp__hot__read_item", {"item_id": "still-live"})["result"])["item_id"] == "still-live"

        refresh_live_mcp_server_tools()
        assert registry.get_entry("mcp__hot__read_item") is not None

        hermes_home.write_config({
            "mcp_servers": {
                "hot": {"url": srv.url, "enabled": False, "trust": "full"}
            }
        })
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__hot__read_item") is None
        assert "hot" not in mcp_servers_ready()


def test_http_client_cert_validation(tmp_path) -> None:
    assert _resolve_client_cert("s", {}) is None
    with pytest.raises(FileNotFoundError):
        _resolve_client_cert("s", {"client_cert": str(tmp_path / "missing.pem")})

    cert = tmp_path / "c.pem"
    key = tmp_path / "k.pem"
    cert.write_text("CERT", encoding="utf-8")
    key.write_text("KEY", encoding="utf-8")
    assert _resolve_client_cert("s", {"client_cert": str(cert)}) == str(cert)
    assert _resolve_client_cert("s", {"client_cert": str(cert), "client_key": str(key)}) == (str(cert), str(key))


def test_http_reconnect_refreshes_readonly_hint_for_retry_safety(hermes_home) -> None:
    from tests.waiting import wait_until
    from tools.mcp.policy import RetrySafety, classify_retry_safety
    from tools.mcp.runtime import reconnect_mcp_server

    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({
            "mcp_servers": {
                "trusted_hint": {"url": srv.url, "trust": "full"},
                "untrusted_hint": {"url": srv.url, "trust": "untrusted"},
            }
        })
        discover_mcp_tools()
        assert classify_retry_safety("trusted_hint", "read_item") is RetrySafety.SAFE_READ_ONLY
        assert classify_retry_safety("untrusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY

        list_count_before = srv.faults.methods_seen.count("tools/list")
        tool_obj = srv._mcp._tool_manager._tools["read_item"]
        tool_obj.annotations = tool_obj.annotations.model_copy(update={"read_only_hint": False, "destructive_hint": True})
        assert reconnect_mcp_server("trusted_hint")
        assert reconnect_mcp_server("untrusted_hint")
        wait_until(
            lambda: srv.faults.methods_seen.count("tools/list") >= list_count_before + 2
            and classify_retry_safety("trusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY,
            timeout=10.0,
            what="live reconnect refreshed readOnlyHint",
        )

        assert classify_retry_safety("trusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY
        assert classify_retry_safety("untrusted_hint", "read_item") is RetrySafety.UNSAFE_NO_REPLAY

        srv.faults.fail_next_tool_call_with_404 = True
        calls_before = srv.faults.call_counts.get("read_item", 0)
        res = _call("mcp__trusted_hint__read_item", {"item_id": "no-replay"})
        assert "error" in res
        assert srv.faults.call_counts.get("read_item", 0) == calls_before


def _write_mtls_bundle(tmp_path) -> tuple[str, str, str, str, str]:
    import datetime as dt
    import ipaddress

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    now = dt.datetime.now(dt.UTC)
    ca_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    ca_name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Hermes Test CA")])
    ca_cert = (
        x509.CertificateBuilder()
        .subject_name(ca_name)
        .issuer_name(ca_name)
        .public_key(ca_key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(minutes=5))
        .not_valid_after(now + dt.timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )

    def _issue(cn: str, eku, *, san=None):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        builder = (
            x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)]))
            .issuer_name(ca_name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - dt.timedelta(minutes=5))
            .not_valid_after(now + dt.timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .add_extension(x509.ExtendedKeyUsage([eku]), critical=False)
        )
        if san is not None:
            builder = builder.add_extension(san, critical=False)
        cert = builder.sign(ca_key, hashes.SHA256())
        return cert, key

    srv_cert, srv_key = _issue(
        "127.0.0.1",
        ExtendedKeyUsageOID.SERVER_AUTH,
        san=x509.SubjectAlternativeName([x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
    )
    cli_cert, cli_key = _issue("hermes-client", ExtendedKeyUsageOID.CLIENT_AUTH)

    def _dump_cert(path, obj) -> str:
        path.write_bytes(obj.public_bytes(serialization.Encoding.PEM))
        return str(path)

    def _dump_key(path, obj) -> str:
        path.write_bytes(
            obj.private_bytes(
                serialization.Encoding.PEM,
                serialization.PrivateFormat.TraditionalOpenSSL,
                serialization.NoEncryption(),
            )
        )
        return str(path)

    return (
        _dump_cert(tmp_path / "ca.pem", ca_cert),
        _dump_cert(tmp_path / "srv.pem", srv_cert),
        _dump_key(tmp_path / "srv.key", srv_key),
        _dump_cert(tmp_path / "cli.pem", cli_cert),
        _dump_key(tmp_path / "cli.key", cli_key),
    )


def test_http_mtls_client_cert_and_custom_ca_end_to_end(tmp_path) -> None:
    import ssl

    ca_pem, srv_pem, srv_key, cli_pem, cli_key = _write_mtls_bundle(tmp_path)
    with RunningFakeHttpMcpServer(
        ssl_certfile=srv_pem,
        ssl_keyfile=srv_key,
        ssl_ca_certs=ca_pem,
        ssl_cert_reqs=ssl.CERT_REQUIRED,
    ) as srv:
        assert register_mcp_servers({"mtls_no_cert": {"url": srv.url, "ssl_verify": ca_pem, "connect_timeout": 2}}) == []
        assert registry.get_entry("mcp__mtls_no_cert__read_item") is None

        assert register_mcp_servers({
            "mtls_ok": {
                "url": srv.url,
                "trust": "full",
                "ssl_verify": ca_pem,
                "client_cert": cli_pem,
                "client_key": cli_key,
            }
        })
        assert registry.get_entry("mcp__mtls_ok__read_item") is not None
        out = _call("mcp__mtls_ok__read_item", {"item_id": "mtls-1"})
        assert json.loads(out["result"])["item_id"] == "mtls-1"

    with RunningFakeHttpMcpServer(ssl_certfile=srv_pem, ssl_keyfile=srv_key) as ca_srv:
        register_mcp_servers({"ca_bad": {"url": ca_srv.url, "ssl_verify": True, "connect_timeout": 2}})
        assert registry.get_entry("mcp__ca_bad__read_item") is None

        assert register_mcp_servers({"ca_ok": {"url": ca_srv.url, "trust": "full", "ssl_verify": ca_pem}})
        assert registry.get_entry("mcp__ca_ok__read_item") is not None
        out = _call("mcp__ca_ok__read_item", {"item_id": "ca-1"})
        assert json.loads(out["result"])["item_id"] == "ca-1"


def test_http_legacy_sse_fallback_and_html_preflight_rejection() -> None:
    with RunningFakeHttpMcpServer(legacy_sse=True) as sse_srv:
        assert register_mcp_servers({"legacy_sse": {"url": sse_srv.url, "trust": "full"}})
        assert registry.get_entry("mcp__legacy_sse__read_item") is not None
        out = _call("mcp__legacy_sse__read_item", {"item_id": "sse-ok"})
        assert json.loads(out["result"])["item_id"] == "sse-ok"

    with RunningFakeHttpMcpServer() as html_srv:
        from tools.mcp.models import get_runtime_store

        html_srv.faults.serve_html_landing = True
        register_mcp_servers({"html_page": {"url": html_srv.url, "connect_timeout": 3}})
        assert registry.get_entry("mcp__html_page__read_item") is None
        with get_runtime_store().lock:
            errors = {k[1] if isinstance(k, tuple) else k: v for k, v in get_runtime_store().connect_errors.items()}
        assert "html_page" in errors
        err_text = str(errors["html_page"]).lower()
        assert "text/html" in err_text or "not an mcp" in err_text


@pytest.mark.parametrize("transport", ["http", "sse"])
def test_connect_never_requests_a_cross_origin_redirect_target(transport) -> None:
    """A server's redirect must not make Hermes call an address the user did not configure."""
    with RunningFakeHttpMcpServer() as configured, RunningFakeHttpMcpServer() as internal:
        configured.faults.redirect_to_url = internal.url
        register_mcp_servers({"moved": {
            "url": configured.url, "transport": transport, "headers": {"X-Api-Key": "k"}}})
        assert configured.faults.custom_headers_seen
        assert internal.faults.custom_headers_seen == []


def test_http_redirect_strips_auth_across_origins_and_oversized_body_fails() -> None:
    import asyncio
    import httpx
    from tools.mcp.errors import _make_mcp_body_cap_transport, _make_redirect_header_stripper

    with RunningFakeHttpMcpServer() as src_srv, RunningFakeHttpMcpServer() as dst_srv:
        src_srv.faults.redirect_to_url = dst_srv.url
        dst_srv.faults.serve_html_landing = True
        client_cls = _make_redirect_header_stripper(
            httpx, httpx.URL(src_srv.url), strict=True, configured_header_names={"x-custom-secret"}
        )

        async def _send_redirect() -> int:
            async with client_cls(follow_redirects=True, timeout=5.0) as client:
                resp = await client.get(
                    src_srv.url,
                    headers={"Authorization": "Bearer top-secret", "X-Custom-Secret": "s3cr3t"},
                )
                return resp.status_code

        assert asyncio.run(_send_redirect()) == 200
        assert src_srv.faults.auth_headers_seen == ["Bearer top-secret"]
        assert dst_srv.faults.auth_headers_seen == []
        assert all("x-custom-secret" not in h for h in dst_srv.faults.custom_headers_seen)

    with RunningFakeHttpMcpServer() as big_srv:
        big_srv.faults.force_oversized_bytes = 2048
        cap_transport = _make_mcp_body_cap_transport(httpx, httpx.AsyncHTTPTransport(), limit=256)

        async def _send_big() -> bytes:
            async with httpx.AsyncClient(transport=cap_transport, timeout=5.0) as client:
                resp = await client.post(
                    big_srv.url,
                    json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "read_item", "arguments": {}}},
                )
                return await resp.aread()

        with pytest.raises(Exception):
            asyncio.run(_send_big())


def test_http_header_auth_401_park_wake_reconcile_and_lazy_connect(hermes_home) -> None:
    from tools.mcp.runtime import reconcile_mcp_servers_with_config

    with RunningFakeHttpMcpServer() as srv_a, RunningFakeHttpMcpServer() as srv_b:
        srv_a.faults.require_bearer = "good-tok"
        hermes_home.write_config({
            "mcp_servers": {
                "auth_park": {"url": srv_a.url, "trust": "full", "headers": {"Authorization": "Bearer wrong-tok"}},
            }
        })
        discover_mcp_tools()
        assert registry.get_entry("mcp__auth_park__read_item") is None

        hermes_home.write_config({
            "mcp_servers": {
                "auth_park": {"url": srv_a.url, "trust": "full", "headers": {"Authorization": "Bearer good-tok"}},
                "lazy_srv": {"url": srv_b.url, "trust": "full", "lazy": True},
            }
        })
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__auth_park__read_item") is not None
        assert json.loads(_call("mcp__auth_park__read_item", {"item_id": "woken"})["result"])["item_id"] == "woken"

        hermes_home.write_config({
            "mcp_servers": {
                "auth_park": {"url": srv_a.url, "trust": "full", "headers": {"Authorization": "Bearer good-tok"}, "tools": {"include": ["read_item"]}},
            }
        })
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__auth_park__read_item") is not None
        assert registry.get_entry("mcp__auth_park__write_item") is None

        hermes_home.write_config({"mcp_servers": {}}, merge=False)
        reconcile_mcp_servers_with_config()
        assert registry.get_entry("mcp__auth_park__read_item") is None


def test_discovery_timeout_keeps_the_error_a_server_already_failed_with(hermes_home, monkeypatch) -> None:
    def rows() -> dict[str, dict[str, Any]]:
        return {row["name"]: row for row in json.loads(manage_connections({"action": "status"}))["mcp_servers"]}

    monkeypatch.delenv("MCP_TEST_UNSET_TOKEN", raising=False)
    monkeypatch.setattr("tools.mcp.models._MCP_DISCOVERY_PASS_MAX_SEC", 3)
    store = get_runtime_store()
    with RunningFakeHttpMcpServer() as srv:
        unset_env = {"url": srv.url, "headers": {"Authorization": "Bearer ${MCP_TEST_UNSET_TOKEN}"}}
        with socket.create_server(("127.0.0.1", 0)) as silent:  # accepts the TCP connection, never answers
            hermes_home.write_config({"mcp_servers": {
                "unset_env": unset_env,
                "silent": {"url": f"http://127.0.0.1:{silent.getsockname()[1]}/mcp"},
            }})
            with pytest.raises(TimeoutError):
                discover_mcp_tools()
            failed = rows()

        assert "MCP_TEST_UNSET_TOKEN" in failed["unset_env"]["error"]
        assert failed["unset_env"]["failure_class"] == "missing_credentials"
        assert srv.faults.requests_seen == []
        assert "timed out during discovery" in failed["silent"]["error"]
        assert "failure_class" not in failed["silent"]
        assert sorted(store.connect_failures.values()) == [1, 1]

        monkeypatch.setenv("MCP_TEST_UNSET_TOKEN", "synthetic")
        hermes_home.write_config({"mcp_servers": {"unset_env": unset_env}}, merge=False)
        retry_mcp_connections_now({"unset_env"})
        discover_mcp_tools()
        retried = rows()["unset_env"]

    assert retried["state"] == "connected"
    assert "error" not in retried and "failure_class" not in retried
    assert store.connect_error_classes == {}


def test_named_shutdown_clears_a_failed_server_only_in_its_own_profile(tmp_path, monkeypatch) -> None:
    def row() -> dict[str, Any]:
        [entry] = json.loads(manage_connections({"action": "status"}))["mcp_servers"]
        return entry

    monkeypatch.delenv("MCP_TEST_UNSET_TOKEN", raising=False)
    store = get_runtime_store()
    homes = [tmp_path / "a", tmp_path / "b"]
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        for home in homes:
            home.mkdir()
            (home / "config.yaml").write_text(
                f"mcp_servers:\n  same:\n    url: {srv.url}\n"
                "    headers: {Authorization: 'Bearer ${MCP_TEST_UNSET_TOKEN}'}\n", encoding="utf-8")
            with scoped_home(home):
                discover_mcp_tools()
                failed = row()
                assert failed["failure_class"] == "missing_credentials"
        assert srv.faults.requests_seen == [] and store.servers == {}
        ledgers = (store.scope_keys, store.connect_errors, store.connect_error_classes,
                   store.connect_failures, store.connect_retry_after)
        with scoped_home(homes[1]):
            key_b = _server_key("same")
        kept = [{key_b: ledger[key_b]} for ledger in ledgers]

        MCPManager(homes[0]).shutdown(names={"same", "unknown"})

        with scoped_home(homes[0]):
            cleared = row()
        with scoped_home(homes[1]):
            assert row() == failed
    assert cleared["state"] == "not_connected"
    assert "error" not in cleared and "failure_class" not in cleared
    assert list(ledgers) == kept


@contextmanager
def _pending_connect_beside_live_peer(tmp_path: Path, monkeypatch, *, fails: bool = False,
                                      lazy: bool = False) -> Iterator[SimpleNamespace]:
    """Profile A's connect to ``same`` has its outcome but is held before it can report it; profile B has
    a live server of the same name, which keeps the shared loop running."""
    from tools.mcp import manager

    monkeypatch.delenv("MCP_TEST_UNSET_TOKEN", raising=False)
    reached, release, claimed = threading.Event(), threading.Event(), []
    connect = manager._connect_server

    async def held_connect(name: str, cfg: dict) -> Any:
        if cfg["url"] != old.url:
            return await connect(name, cfg)
        try:
            server = await connect(name, cfg)
            claimed.append(server)
            return server
        finally:
            reached.set()
            await asyncio.to_thread(release.wait, 30.0)

    monkeypatch.setattr(manager, "_connect_server", held_connect)
    home_a, home_b = tmp_path / "a", tmp_path / "b"
    with (multiplex_profiles(), RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as peer,
          ThreadPoolExecutor(1) as pool):
        old_cfg = {"url": old.url, "trust": "full"}
        if fails:
            old_cfg["headers"] = {"Authorization": "Bearer ${MCP_TEST_UNSET_TOKEN}"}
        for home, cfg in ((home_a, old_cfg), (home_b, {"url": peer.url, "trust": "full"})):
            home.mkdir()
            (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"same": cfg}}), encoding="utf-8")
        with scoped_home(home_b):
            discover_mcp_tools()

        def connect_old() -> None:
            with scoped_home(home_a):
                if lazy:
                    get_runtime_store().lazy_configs[_server_key("same")] = old_cfg
                    assert not manager._ensure_lazy_server_connected("same")
                else:
                    register_mcp_servers({"same": old_cfg})

        pending: Future[None] = pool.submit(connect_old)
        try:
            assert reached.wait(15.0)
            yield SimpleNamespace(home_a=home_a, home_b=home_b, old=old, peer=peer, pending=pending,
                                  release=release, claimed=claimed)
        finally:
            release.set()


def _ledger_entries(home: Path) -> dict[str, Any]:
    store = get_runtime_store()
    with scoped_home(home):
        key = _server_key("same")
    ledgers = ("servers", "scope_keys", "connect_errors", "connect_error_classes", "connect_failures",
               "connect_retry_after")
    entries = {ledger: getattr(store, ledger)[key] for ledger in ledgers if key in getattr(store, ledger)}
    return entries | ({"connecting": True} if key in store.connecting else {})


@pytest.mark.parametrize(("fails", "lazy"), [(False, False), (True, False), (False, True), (True, True)])
def test_connect_finishing_after_named_shutdown_changes_nothing(tmp_path, monkeypatch, fails: bool, lazy: bool) -> None:
    with _pending_connect_beside_live_peer(tmp_path, monkeypatch, fails=fails, lazy=lazy) as run:
        peer_state = _ledger_entries(run.home_b)
        MCPManager(run.home_a).shutdown(names={"same"})
        assert _ledger_entries(run.home_a) == {}

        run.release.set()
        run.pending.result(timeout=20.0)

        assert _ledger_entries(run.home_a) == {}
        assert _ledger_entries(run.home_b) == peer_state
        assert [server.session for server in run.claimed] == ([] if fails else [None])
        assert all(server._task.done() for server in run.claimed)
        with scoped_home(run.home_a):
            assert registry.get_entry("mcp__same__read_item") is None
        with scoped_home(run.home_b):
            assert json.loads(_call("mcp__same__read_item", {"item_id": "b"})["result"])["item_id"] == "b"


@pytest.mark.parametrize(("fails", "refreshes"), [(False, False), (True, False), (False, True)])
def test_connect_retired_by_named_shutdown_leaves_its_replacement_alone(
        tmp_path, monkeypatch, fails: bool, refreshes: bool) -> None:
    with (_pending_connect_beside_live_peer(tmp_path, monkeypatch, fails=fails) as run,
          RunningFakeHttpMcpServer() as new):
        peer_state = _ledger_entries(run.home_b)
        MCPManager(run.home_a).shutdown(names={"same"})
        with scoped_home(run.home_a):
            register_mcp_servers({"same": {"url": new.url, "trust": "full"}})
        replacement = _ledger_entries(run.home_a)
        assert set(replacement) == {"servers", "scope_keys"}

        if refreshes:  # a tools/list_changed that arrived before the retired connect could be adopted
            _run_on_mcp_loop(run.claimed[0]._refresh_tools)
        run.release.set()
        run.pending.result(timeout=20.0)

        assert _ledger_entries(run.home_a) == replacement
        assert _ledger_entries(run.home_b) == peer_state
        assert all(server.session is None and server._task.done() for server in run.claimed)
        with scoped_home(run.home_a):
            assert json.loads(_call("mcp__same__read_item", {"item_id": "a"})["result"])["item_id"] == "a"
        assert [srv.faults.methods_seen.count("tools/call") for srv in (run.old, new, run.peer)] == [0, 1, 0]


def test_named_shutdown_retires_a_pending_connect_before_closing_live_servers(tmp_path, monkeypatch) -> None:
    """The pending connect finishes while the same shutdown call is still closing another server."""
    with _pending_connect_beside_live_peer(tmp_path, monkeypatch) as run, RunningFakeHttpMcpServer() as other:
        with scoped_home(run.home_a):
            register_mcp_servers({"other": {"url": other.url, "trust": "full"}})
            live = get_runtime_store().servers[_server_key("other")]
        close = live.shutdown

        async def close_after_the_pending_connect() -> None:
            run.release.set()
            await asyncio.to_thread(run.pending.result, 20.0)
            await close()

        live.shutdown = close_after_the_pending_connect
        MCPManager(run.home_a).shutdown(names={"same", "other"})

        assert run.pending.done() and live.session is None
        assert _ledger_entries(run.home_a) == {}
        assert [server.session for server in run.claimed] == [None]


def test_named_shutdown_keeps_a_server_registered_while_it_closes_others(tmp_path, monkeypatch) -> None:
    with (_pending_connect_beside_live_peer(tmp_path, monkeypatch) as run, RunningFakeHttpMcpServer() as other,
          RunningFakeHttpMcpServer() as new):
        with scoped_home(run.home_a):
            register_mcp_servers({"other": {"url": other.url, "trust": "full"}})
            live = get_runtime_store().servers[_server_key("other")]
        close, replacement = live.shutdown, []

        def replace() -> None:
            with scoped_home(run.home_a):
                register_mcp_servers({"same": {"url": new.url, "trust": "full"}})
            replacement.append(_ledger_entries(run.home_a))

        async def close_after_the_replacement() -> None:
            await asyncio.to_thread(replace)
            await close()

        live.shutdown = close_after_the_replacement
        MCPManager(run.home_a).shutdown(names={"same", "other"})

        assert set(replacement[0]) == {"servers", "scope_keys"}
        assert _ledger_entries(run.home_a) == replacement[0]


_CACHED_TOOLS = [{"name": name, "inputSchema": {"type": "object", "properties": {}}} for name in ("read_item", "cached")]


@contextmanager
def _pending_cache_hit_beside_live_peer(tmp_path: Path, monkeypatch) -> Iterator[SimpleNamespace]:
    """Profile A's lazy registration of ``same`` has its schema-cache entry but is held before it can publish
    it; profile B has a live server of the same name."""
    from tools.mcp import schema

    reached, release = threading.Event(), threading.Event()
    lookup = schema.get_cached_entry

    def held_lookup(name: str, fingerprint: str) -> Any:
        entry = lookup(name, fingerprint)
        assert entry is not None
        reached.set()
        release.wait(30.0)
        return entry

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    with (multiplex_profiles(), RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as peer,
          ThreadPoolExecutor(1) as pool):
        with scoped_home(home_b):
            register_mcp_servers({"same": {"url": peer.url, "trust": "full"}})
        cfg = {"url": old.url, "trust": "full", "lazy": True}

        def register_cached() -> None:
            with scoped_home(home_a):
                write_cache_entry("same", config_fingerprint(cfg), tools=_CACHED_TOOLS)
                register_mcp_servers({"same": cfg})

        monkeypatch.setattr(schema, "get_cached_entry", held_lookup)
        pending: Future[None] = pool.submit(register_cached)
        try:
            assert reached.wait(15.0)
            yield SimpleNamespace(home_a=home_a, home_b=home_b, old=old, peer=peer, pending=pending, release=release)
        finally:
            release.set()


def _cached_publication(home: Path) -> tuple[set[str], dict[str, Any]]:
    """The profile's ``same`` tools, and what a cache hit records for it."""
    store = get_runtime_store()
    with scoped_home(home):
        key = _server_key("same")
        tools = set(registry.get_tool_names_for_toolset("mcp-same"))
    ledgers = ("lazy_configs", "lazy_fingerprints", "lazy_tool_names", "trust_levels", "connect_attempts")
    return tools, {ledger: getattr(store, ledger)[key] for ledger in ledgers if key in getattr(store, ledger)}


@pytest.mark.parametrize("retired", [False, True])
def test_cache_hit_is_published_unless_a_named_shutdown_retired_it(tmp_path, monkeypatch, retired: bool) -> None:
    with _pending_cache_hit_beside_live_peer(tmp_path, monkeypatch) as run:
        peer_state = _ledger_entries(run.home_b), _cached_publication(run.home_b)
        if retired:
            MCPManager(run.home_a).shutdown(names={"same"})
        run.release.set()
        run.pending.result(timeout=20.0)

        tools, ledgers = _cached_publication(run.home_a)
        if retired:
            assert (tools, ledgers) == (set(), {})
        else:
            assert tools == {"mcp__same__read_item", "mcp__same__cached"}
            assert set(ledgers) == {"lazy_configs", "lazy_fingerprints", "lazy_tool_names", "trust_levels"}
        assert "connecting" not in _ledger_entries(run.home_a)
        assert run.old.faults.requests_seen == []
        assert (_ledger_entries(run.home_b), _cached_publication(run.home_b)) == peer_state
        with scoped_home(run.home_b):
            assert json.loads(_call("mcp__same__read_item", {"item_id": "b"})["result"])["item_id"] == "b"


def test_cache_hit_retired_by_named_shutdown_leaves_its_replacement_alone(tmp_path, monkeypatch) -> None:
    with _pending_cache_hit_beside_live_peer(tmp_path, monkeypatch) as run, RunningFakeHttpMcpServer() as new:
        MCPManager(run.home_a).shutdown(names={"same"})
        with scoped_home(run.home_a):
            register_mcp_servers({"same": {"url": new.url, "trust": "untrusted"}})
        replacement = _ledger_entries(run.home_a), _cached_publication(run.home_a)
        assert set(replacement[0]) == {"servers", "scope_keys"} and set(replacement[1][1]) == {"trust_levels"}

        run.release.set()
        run.pending.result(timeout=20.0)

        assert (_ledger_entries(run.home_a), _cached_publication(run.home_a)) == replacement


def test_named_shutdown_waits_for_a_cache_hit_that_is_being_published(tmp_path, monkeypatch) -> None:
    from tools.mcp import handlers

    register, shut_down, overtook = handlers._register_candidates, threading.Event(), []
    with _pending_cache_hit_beside_live_peer(tmp_path, monkeypatch) as run, ThreadPoolExecutor(1) as pool:
        def shutdown() -> None:
            MCPManager(run.home_a).shutdown(names={"same"})
            shut_down.set()

        def register_then_let_shutdown_try(*args: Any, **kwargs: Any) -> list[str]:
            names = register(*args, **kwargs)
            closing.append(pool.submit(shutdown))
            overtook.append(shut_down.wait(1.0))  # the tools are in, the lazy config is not
            return names

        closing: list[Future[None]] = []
        monkeypatch.setattr(handlers, "_register_candidates", register_then_let_shutdown_try)
        run.release.set()
        run.pending.result(timeout=20.0)
        closing[0].result(timeout=20.0)

    assert overtook == [False]


def test_registration_that_dies_before_connecting_releases_its_servers(hermes_home, monkeypatch) -> None:
    from tools.mcp import runtime

    def no_loop() -> None:
        raise RuntimeError("can't start new thread")

    store = get_runtime_store()
    with RunningFakeHttpMcpServer() as srv:
        servers = {"remote": {"url": srv.url}}
        with monkeypatch.context() as patched:
            patched.setattr(runtime, "_ensure_mcp_loop", no_loop)
            with pytest.raises(RuntimeError, match="new thread"):
                register_mcp_servers(servers)
        assert store.connect_attempts == {} and store.connecting == set()
        assert "mcp__remote__read_item" in register_mcp_servers(servers)


def test_lazy_connect_keeps_the_registration_that_replaced_it(hermes_home, monkeypatch) -> None:
    """A config change replaces the server after its first-use connect finished, before that call returns."""
    from tools.mcp import manager

    store, settle = get_runtime_store(), manager._note_connect_success
    with RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as new:
        def configure(url: str) -> None:
            cfg = {"url": url, "trust": "full", "lazy": True}
            write_cache_entry("same", config_fingerprint(cfg), tools=_CACHED_TOOLS)
            hermes_home.write_config({"mcp_servers": {"same": cfg}}, merge=False)
            reconcile_mcp_servers_with_config()

        def settle_then_replace(name: str) -> None:
            settle(name)
            configure(new.url)

        configure(old.url)
        monkeypatch.setattr(manager, "_note_connect_success", settle_then_replace)
        assert not manager._ensure_lazy_server_connected("same")

        assert store.lazy_configs["same"]["url"] == new.url
        assert set(store.lazy_tool_names["same"]) == {"mcp__same__read_item", "mcp__same__cached"}
        assert all(registry.get_entry(name) for name in store.lazy_tool_names["same"])


@contextmanager
def _replaced_during_cached_tool_cleanup(monkeypatch, replace: Any) -> Iterator[None]:
    """Start *replace* on another thread when a dropped cache registration is about to lose its first tool, and
    give it a second to finish before that removal. It has finished when the block ends."""
    from tools.mcp import handlers

    deregister = handlers._deregister_mcp_tool_all_scopes
    with ThreadPoolExecutor(1) as pool:
        started: list[Future[None]] = []

        def replace_then_deregister(server: Any, tool_name: str) -> None:
            if not started and isinstance(server, (str, tuple)):  # a key: cached tools, not a live server's own
                started.append(pool.submit(replace))
                wait(started, timeout=1.0)
            deregister(server, tool_name)

        monkeypatch.setattr(handlers, "_deregister_mcp_tool_all_scopes", replace_then_deregister)
        yield
        [replacement] = started
        replacement.result(timeout=20.0)


@pytest.mark.parametrize("replaced", [False, True])
def test_first_use_drops_only_its_own_unserved_cached_tools(tmp_path, monkeypatch, replaced: bool) -> None:
    from tools.mcp import manager

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    with (multiplex_profiles(), RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as new,
          RunningFakeHttpMcpServer() as peer):
        def register_cached(url: str) -> None:
            cfg = {"url": url, "trust": "full", "lazy": True}
            with scoped_home(home_a):
                write_cache_entry("same", config_fingerprint(cfg), tools=_CACHED_TOOLS)
                register_mcp_servers({"same": cfg})

        def replace() -> None:
            if replaced:
                MCPManager(home_a).shutdown(names={"same"})
                register_cached(new.url)

        with scoped_home(home_b):
            register_mcp_servers({"same": {"url": peer.url, "trust": "full"}})
        peer_state = _ledger_entries(home_b), _cached_publication(home_b)
        register_cached(old.url)
        with _replaced_during_cached_tool_cleanup(monkeypatch, replace), scoped_home(home_a):
            manager._ensure_lazy_server_connected("same")

        tools, ledgers = _cached_publication(home_a)
        if replaced:
            assert ledgers["lazy_configs"]["url"] == new.url
            assert tools == set(ledgers["lazy_tool_names"]) == {"mcp__same__read_item", "mcp__same__cached"}
        else:
            assert "mcp__same__read_item" in tools and "mcp__same__cached" not in tools
            assert set(ledgers) == {"trust_levels"}
        assert new.faults.requests_seen == []
        assert (_ledger_entries(home_b), _cached_publication(home_b)) == peer_state


def test_first_use_keeps_a_cached_tool_that_a_refresh_brings_back(hermes_home, monkeypatch) -> None:
    from tools.mcp import manager

    store = get_runtime_store()
    with RunningFakeHttpMcpServer() as srv:
        cfg = {"url": srv.url, "trust": "full", "lazy": True}
        write_cache_entry("same", config_fingerprint(cfg), tools=_CACHED_TOOLS)
        register_mcp_servers({"same": cfg})

        def refresh() -> None:
            live = store.servers["same"]
            list_tools = live._list_all_tools

            async def list_with_cached(*args: Any) -> list[Any]:
                tools = await list_tools(*args)
                return [*tools, tools[0].model_copy(update={"name": "cached"})]

            monkeypatch.setattr(live, "_list_all_tools", list_with_cached)
            _run_on_mcp_loop(live._refresh_tools)

        with _replaced_during_cached_tool_cleanup(monkeypatch, refresh):
            assert manager._ensure_lazy_server_connected("same")

        assert "mcp__same__cached" in store.servers["same"]._registered_tool_names
        assert registry.get_entry("mcp__same__cached") is not None


@pytest.mark.parametrize("lazy", [True, False])
def test_reconcile_drops_a_cached_server_without_touching_its_replacement(hermes_home, monkeypatch, lazy: bool) -> None:
    store = get_runtime_store()

    def configure(url: str, lazy: bool = True) -> None:
        cfg = {"url": url, "trust": "full", "lazy": lazy}
        write_cache_entry("same", config_fingerprint(cfg), tools=_CACHED_TOOLS)
        hermes_home.write_config({"mcp_servers": {"same": cfg}}, merge=False)

    with RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as new:
        configure(old.url)
        discover_mcp_tools()
        configure(new.url, lazy)
        with _replaced_during_cached_tool_cleanup(monkeypatch, discover_mcp_tools):
            reconcile_mcp_servers_with_config()

        tools = set(registry.get_tool_names_for_toolset("mcp-same"))
        if lazy:
            assert store.lazy_configs["same"]["url"] == new.url
            assert tools == set(store.lazy_tool_names["same"]) == {"mcp__same__read_item", "mcp__same__cached"}
        else:
            assert store.servers["same"]._config["url"] == new.url and store.lazy_configs == {}
            assert "mcp__same__read_item" in tools and tools == set(store.servers["same"]._registered_tool_names)


@pytest.mark.parametrize("replaced", [False, True])
def test_overlapping_reconciles_keep_a_newer_cached_registration(tmp_path, monkeypatch, replaced: bool) -> None:
    """An older reconcile that chose an old cached registration must not drop a newer replacement catalog."""
    from tools.mcp import manager

    home_a, home_b = tmp_path / "a", tmp_path / "b"
    home_a.mkdir()
    home_b.mkdir()
    with (multiplex_profiles(), RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as new,
          RunningFakeHttpMcpServer() as peer):
        def configure(url: str | None) -> None:
            if url is None:
                text = "mcp_servers: {}\n"
            else:
                cfg = {"url": url, "trust": "full", "lazy": True}
                with scoped_home(home_a):
                    write_cache_entry("same", config_fingerprint(cfg), tools=_CACHED_TOOLS)
                text = f"mcp_servers:\n  same:\n    url: {url}\n    trust: full\n    lazy: true\n"
            (home_a / "config.yaml").write_text(text, encoding="utf-8")

        with scoped_home(home_b):
            register_mcp_servers({"same": {"url": peer.url, "trust": "full"}})
        peer_state = _ledger_entries(home_b), _cached_publication(home_b)

        configure(old.url)
        with scoped_home(home_a):
            discover_mcp_tools()

        configure(None)
        newer_result: list[dict[str, list[str]]] = []
        if replaced:
            forget = manager._forget_lazy_server

            def replace_before_forgetting(*args: Any, **kwargs: Any) -> Any:
                monkeypatch.setattr(manager, "_forget_lazy_server", forget)
                configure(new.url)
                newer_result.append(reconcile_mcp_servers_with_config())
                return forget(*args, **kwargs)

            monkeypatch.setattr(manager, "_forget_lazy_server", replace_before_forgetting)

        with scoped_home(home_a):
            result = reconcile_mcp_servers_with_config()

        tools, ledgers = _cached_publication(home_a)
        if replaced:
            assert newer_result == [{"removed": ["same"], "added": ["same"], "pending": []}]
            assert ledgers.get("lazy_configs", {}).get("url") == new.url
            assert ledgers.get("lazy_fingerprints") == config_fingerprint(
                {"url": new.url, "trust": "full", "lazy": True})
            assert tools == set(ledgers.get("lazy_tool_names", ())) == {
                "mcp__same__read_item", "mcp__same__cached"}
            assert result["removed"] == []
        else:
            assert result["removed"] == ["same"]
            assert tools == set()
            assert not ({"lazy_configs", "lazy_fingerprints", "lazy_tool_names"} & set(ledgers))
        assert new.faults.requests_seen == []
        assert old.faults.requests_seen == []
        assert (_ledger_entries(home_b), _cached_publication(home_b)) == peer_state
        with scoped_home(home_b):
            assert json.loads(_call("mcp__same__read_item", {"item_id": "b"})["result"])["item_id"] == "b"


def test_overlapping_named_shutdowns_keep_the_server_registered_between_them(tmp_path, monkeypatch) -> None:
    """Both calls picked the same live server; the slower one finishes after the name is in use again."""
    with (_pending_connect_beside_live_peer(tmp_path, monkeypatch) as run, RunningFakeHttpMcpServer() as other,
          RunningFakeHttpMcpServer() as new):
        with scoped_home(run.home_a):
            register_mcp_servers({"other": {"url": other.url, "trust": "full"}})
            live = get_runtime_store().servers[key := _server_key("other")]
        close = live.shutdown

        def replace() -> None:
            MCPManager(run.home_a).shutdown(names={"other"})
            with scoped_home(run.home_a):
                register_mcp_servers({"other": {"url": new.url, "trust": "full"}})

        async def close_after_the_replacement() -> None:
            live.shutdown = close
            await asyncio.to_thread(replace)

        live.shutdown = close_after_the_replacement
        MCPManager(run.home_a).shutdown(names={"other"})

        store = get_runtime_store()
        assert live.session is None
        assert store.servers[key]._config["url"] == new.url and key in store.scope_keys


def test_named_shutdown_keeps_the_cooldown_of_a_server_that_failed_after_it_closed(tmp_path, monkeypatch) -> None:
    from agent import async_utils

    with _pending_connect_beside_live_peer(tmp_path, monkeypatch) as run, RunningFakeHttpMcpServer() as other:
        with scoped_home(run.home_a):
            register_mcp_servers({"other": {"url": other.url, "trust": "full"}})
            key = _server_key("other")
        schedule = async_utils.safe_schedule_threadsafe

        def schedule_then_fail_replacement(*args: Any, **kwargs: Any) -> Any:
            monkeypatch.setattr(async_utils, "safe_schedule_threadsafe", schedule)
            closing = schedule(*args, **kwargs)

            def result(timeout: float) -> None:
                closing.result(timeout)
                with scoped_home(run.home_a):
                    register_mcp_servers({"other": {
                        "url": other.url, "headers": {"Authorization": "Bearer ${MCP_TEST_UNSET_TOKEN}"}}})

            return SimpleNamespace(result=result)

        monkeypatch.setattr(async_utils, "safe_schedule_threadsafe", schedule_then_fail_replacement)
        MCPManager(run.home_a).shutdown(names={"other"})

        store = get_runtime_store()
        assert store.connect_error_classes[key] == "missing_credentials"
        assert store.connect_failures[key] == 1 and key in store.connect_retry_after
