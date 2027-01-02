"""Real loopback HTTP/Streamable-HTTP MCP journeys: negotiation, replay safety, parallel calls, headers, breaker, caps."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import pytest

from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    call_mcp_tool,
    connect_shared_http_server,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.mcp.errors import _resolve_client_cert
from tools.mcp.manager import MCPManager, discover_mcp_tools, get_mcp_status, mcp_servers_ready, register_mcp_servers
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import reconcile_mcp_servers_with_config, refresh_live_mcp_server_tools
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
        assert "bad_hdr" not in get_runtime_store().connecting
        rows = get_mcp_status()
        assert any(r["name"] == "bad_hdr" and not r["connected"] and r["status"] == "failed" and r.get("error") for r in rows)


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


def _hold_tools_list(srv: RunningFakeHttpMcpServer, gate: threading.Event, arrived: threading.Event, *, once: bool = False) -> None:
    hold, orig = [True], srv._server.config.app._maybe_inject_tool_fault

    async def _slow_list(rpc_method: str, raw_body: bytes, send: Any) -> bool:
        if rpc_method == "tools/list" and hold[0]:
            hold[0] = not once
            arrived.set()
            await asyncio.to_thread(gate.wait, 30.0)
        return await orig(rpc_method, raw_body, send)

    srv._server.config.app._maybe_inject_tool_fault = _slow_list


def _track_claimed_connects(monkeypatch) -> dict[str, Any]:
    from tools.mcp import manager as mcp_manager, models as mcp_models

    claimed, orig = {}, mcp_manager._connect_server

    async def _tracking(name: str, cfg: dict):
        inner = mcp_models._connect_server_claim.get()
        tok = mcp_models._connect_server_claim.set(lambda obj: (claimed.__setitem__(name, obj), inner(obj) if inner else None))
        try:
            return await orig(name, cfg)
        finally:
            mcp_models._connect_server_claim.reset(tok)

    monkeypatch.setattr(mcp_manager, "_connect_server", _tracking)
    return claimed


def _hold_session_delete(srv: RunningFakeHttpMcpServer, gate: threading.Event, arrived: threading.Event) -> None:
    app = srv._server.config.app
    orig_inner = app._inner

    async def _slow_delete(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("method", "").upper() == "DELETE":
            arrived.set()
            await asyncio.to_thread(gate.wait, 30.0)
        await orig_inner(scope, receive, send)

    app._inner = _slow_delete


@pytest.mark.parametrize("trigger", ["pass_timeout", "connect_timeout"])
def test_stalled_http_delete_is_cancelled_after_teardown_grace(hermes_home, monkeypatch, trigger: str) -> None:
    from tests.waiting import wait_until
    from tools.mcp import manager as mcp_manager, models as mcp_models

    with RunningFakeHttpMcpServer(stateless=False) as srv:
        cfg = {
            "slow": {
                "url": srv.url,
                "protocol": "legacy",
                "connect_timeout": 30 if trigger == "pass_timeout" else 2,
                "skip_preflight": True,
                "trust": "full",
            }
        }
        hermes_home.write_config({"mcp_servers": cfg})
        with reset_mcp_state():
            assert "mcp__slow__read_item" in discover_mcp_tools()
        srv.faults.methods_seen.clear()
        mcp_manager._saved_retry_at.clear()
        assert mcp_manager.offer_saved_tools() == [] and mcp_manager.has_saved_tools_only("slow")

        list_gate, list_arrived = threading.Event(), threading.Event()
        delete_gate, delete_arrived = threading.Event(), threading.Event()
        _hold_tools_list(srv, list_gate, list_arrived)
        _hold_session_delete(srv, delete_gate, delete_arrived)
        claimed = _track_claimed_connects(monkeypatch)
        orig_pass_max = mcp_models._MCP_DISCOVERY_PASS_MAX_SEC
        if trigger == "pass_timeout":
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", 2.0)
        started = time.monotonic()
        try:
            if trigger == "pass_timeout":
                with pytest.raises(TimeoutError):
                    register_mcp_servers(cfg)
            else:
                register_mcp_servers(cfg)
            assert list_arrived.is_set() and delete_arrived.is_set()
            first_server = claimed["slow"]
            assert first_server._task is not None and not first_server._task.done()
            store = get_runtime_store()
            with store.lock:
                assert store.connecting == set() and store.servers == {} and "slow" in store.connect_errors
                assert "slow" in store.connect_retry_after

            during_res = _call("mcp__slow__read_item", {"item_id": "during-grace"})
            assert "error" in during_res
            assert mcp_manager._connect_in_background("slow") is None
            assert claimed["slow"] is first_server
            assert srv.faults.methods_seen.count("initialize") == 1
            with store.lock:
                assert "slow" in store.connect_retry_after
                assert "slow" not in mcp_manager._saved_retry_at
                assert first_server._task in store.tearing_down.get("slow", set())

            wait_until(
                lambda: first_server._task.done(),
                timeout=10.0,
                what="connect task stalled on DELETE finishes after second cancel",
            )
            assert time.monotonic() - started < 20.0
            assert first_server.session is None
            wait_until(
                lambda: "slow" not in store.tearing_down,
                timeout=2.0,
                what="teardown guard clears once detached connect task exits",
            )

            list_gate.set()
            delete_gate.set()
            wait_until(
                lambda: "recovered" in str(_call("mcp__slow__read_item", {"item_id": "recovered"}).get("result")),
                timeout=10.0,
                what="saved-tool retry succeeds after detached teardown finishes",
            )
            assert srv.faults.methods_seen.count("initialize") == 2
        finally:
            list_gate.set()
            delete_gate.set()
            mcp_manager._saved_retry_at.clear()
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", orig_pass_max)


def test_teardown_guard_is_scoped_to_connection_owner_and_survives_rekey(monkeypatch) -> None:
    from tools.mcp import connection as mcp_conn, manager as mcp_manager, models as mcp_models

    async def _exercise() -> None:
        release = asyncio.Event()
        task = asyncio.create_task(release.wait())
        during_release = asyncio.Event()
        during_task = asyncio.create_task(during_release.wait())
        shutdown_entered = asyncio.Event()
        shutdown_continue = asyncio.Event()
        store = get_runtime_store()
        try:
            mcp_manager._track_teardown_tasks("shared", (task,))
            with store.lock:
                assert mcp_manager._has_pending_teardown("shared")
                assert not mcp_manager._has_pending_teardown(("profile_b", "shared"))

            srv = mcp_conn.MCPServerTask("slow")
            srv._task = during_task

            async def _fake_shutdown(*, timeout: float | None = None) -> None:
                shutdown_entered.set()
                await shutdown_continue.wait()

            srv.shutdown = _fake_shutdown  # type: ignore[method-assign]
            shut_coro = asyncio.create_task(mcp_manager._shutdown_and_track_teardown("slow", srv, 4.0))
            await asyncio.wait_for(shutdown_entered.wait(), timeout=5.0)

            mcp_models.rekey_unscoped_connections("profile_a")
            shutdown_continue.set()
            await shut_coro

            with store.lock:
                assert "shared" not in store.tearing_down
                assert "slow" not in store.tearing_down
                assert mcp_manager._has_pending_teardown(("profile_a", "shared"))
                assert mcp_manager._has_pending_teardown(("profile_a", "slow"))
                assert not mcp_manager._has_pending_teardown(("profile_b", "shared"))
                assert not mcp_manager._has_pending_teardown(("profile_b", "slow"))

            monkeypatch.setattr(mcp_models, "_mcp_registry_scope", lambda: "profile_a")
            assert mcp_manager._select_new_servers({"slow": {"url": "http://127.0.0.1:1/mcp"}}) == {}

            release.set()
            during_release.set()
            await asyncio.gather(task, during_task)
            await asyncio.sleep(0)
            with store.lock:
                assert ("profile_a", "shared") not in store.tearing_down
                assert ("profile_a", "slow") not in store.tearing_down
        finally:
            release.set()
            during_release.set()
            shutdown_continue.set()
            for pending in (task, during_task):
                if not pending.done():
                    pending.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await pending

    asyncio.run(_exercise())


@pytest.mark.parametrize("mode", ["connecting", "reconnecting"])
def test_scoped_reload_during_stalled_teardown_does_not_admit_duplicate(tmp_path, mode: str) -> None:
    from tests.waiting import wait_until
    from tools.mcp import manager as mcp_manager, models as mcp_models, runtime as mcp_runtime

    home_a, home_b = tmp_path / "profile_a", tmp_path / "profile_b"
    home_a.mkdir()
    home_b.mkdir()
    with multiplex_profiles(True), RunningFakeHttpMcpServer(stateless=False) as srv_a, RunningFakeHttpMcpServer(stateless=False) as srv_b:
        cfg_a = {"slow": {"url": srv_a.url, "protocol": "legacy", "connect_timeout": 2, "skip_preflight": True, "trust": "full"}}
        cfg_b = {"keepalive": {"url": srv_b.url, "skip_preflight": True, "trust": "full"}}
        (home_a / "config.yaml").write_text(json.dumps({"mcp_servers": cfg_a}), encoding="utf-8")
        (home_b / "config.yaml").write_text(json.dumps({"mcp_servers": cfg_b}), encoding="utf-8")

        with scoped_home(home_b):
            assert register_mcp_servers(cfg_b)
            assert mcp_models._mcp_registry_scope() is not None

        list_gate, list_arrived = threading.Event(), threading.Event()
        delete_gate, delete_arrived = threading.Event(), threading.Event()

        if mode == "reconnecting":
            with scoped_home(home_a):
                assert register_mcp_servers(cfg_a)
                scope_a = mcp_models._mcp_registry_scope()
                assert scope_a is not None
                key_a = mcp_models._server_key("slow")
            _hold_tools_list(srv_a, list_gate, list_arrived)
            try:
                with scoped_home(home_a):
                    assert mcp_runtime.reconnect_mcp_server("slow")
                assert list_arrived.wait(10.0)
                _hold_session_delete(srv_a, delete_gate, delete_arrived)
                expected_inits = srv_a.faults.methods_seen.count("initialize")
                with scoped_home(home_a):
                    mcp_runtime.shutdown_mcp_servers(scope=scope_a)
                    assert delete_arrived.is_set()
                    mcp_manager.retry_mcp_connections_now(["slow"])
                    assert mcp_manager._select_new_servers(cfg_a) == {}
                    register_mcp_servers(cfg_a)
                assert srv_a.faults.methods_seen.count("initialize") == expected_inits
                with scoped_home(home_b):
                    assert json.loads(_call("mcp__keepalive__read_item", {"item_id": "alive"})["result"])["item_id"] == "alive"

                list_gate.set()
                delete_gate.set()
                with scoped_home(home_a):
                    wait_until(
                        lambda: key_a not in get_runtime_store().tearing_down,
                        timeout=10.0,
                        what="profile A reconnecting server teardown guard clears",
                    )
                    mcp_manager.retry_mcp_connections_now(["slow"])
                    assert register_mcp_servers(cfg_a)
                    assert json.loads(_call("mcp__slow__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"
                assert srv_a.faults.methods_seen.count("initialize") == expected_inits + 1
            finally:
                list_gate.set()
                delete_gate.set()
            return

        _hold_tools_list(srv_a, list_gate, list_arrived)
        _hold_session_delete(srv_a, delete_gate, delete_arrived)

        def _connect_a() -> None:
            with scoped_home(home_a):
                register_mcp_servers(cfg_a)

        worker = threading.Thread(target=_connect_a, daemon=True)
        worker.start()
        try:
            assert list_arrived.wait(10.0)
            assert delete_arrived.wait(10.0)
            with scoped_home(home_a):
                scope_a = mcp_models._mcp_registry_scope()
                assert scope_a is not None
                mcp_runtime.shutdown_mcp_servers(scope=scope_a)
                mcp_manager.retry_mcp_connections_now(["slow"])
                assert mcp_manager._select_new_servers(cfg_a) == {}
                register_mcp_servers(cfg_a)
            assert srv_a.faults.methods_seen.count("initialize") == 1
            with scoped_home(home_b):
                assert json.loads(_call("mcp__keepalive__read_item", {"item_id": "alive"})["result"])["item_id"] == "alive"

            worker.join(timeout=10.0)
            assert not worker.is_alive()
            with scoped_home(home_a):
                mcp_manager.retry_mcp_connections_now(["slow"])
                assert mcp_manager._select_new_servers(cfg_a) == {}
            assert srv_a.faults.methods_seen.count("initialize") == 1

            list_gate.set()
            delete_gate.set()
            with scoped_home(home_a):
                key_a = mcp_models._server_key("slow")
                wait_until(
                    lambda: key_a not in get_runtime_store().tearing_down,
                    timeout=10.0,
                    what="profile A teardown guard clears after DELETE completes",
                )
                mcp_manager.retry_mcp_connections_now(["slow"])
                assert register_mcp_servers(cfg_a)
                assert json.loads(_call("mcp__slow__read_item", {"item_id": "ok"})["result"])["item_id"] == "ok"
            assert srv_a.faults.methods_seen.count("initialize") == 2
        finally:
            list_gate.set()
            delete_gate.set()
            worker.join(timeout=10.0)


@pytest.mark.parametrize("race", ["in_flight", "late_adoption", "adopted_before_interrupt"])
def test_interrupted_lazy_connect_drains_and_blocks_late_adoption(hermes_home, monkeypatch, race: str) -> None:
    from tools.context import set_interrupt
    from tools.mcp import handlers as mcp_handlers, manager as mcp_manager, schema as mcp_schema

    with RunningFakeHttpMcpServer(stateless=False) as srv:
        cfg = {
            "lazy_srv": {
                "url": srv.url,
                "protocol": "legacy",
                "lazy": True,
                "connect_timeout": 30,
                "skip_preflight": True,
                "trust": "full",
            }
        }
        mcp_schema.write_cache_entry(
            "lazy_srv",
            mcp_schema.config_fingerprint(cfg["lazy_srv"]),
            tools=[{
                "name": "read_item",
                "description": "Read item",
                "inputSchema": {"type": "object", "properties": {"item_id": {"type": "string"}}},
                "annotations": {"readOnlyHint": True},
            }],
        )
        hermes_home.write_config({"mcp_servers": cfg})
        discover_mcp_tools()
        store = get_runtime_store()
        with store.lock:
            assert "lazy_srv" in store.lazy_configs and "lazy_srv" not in store.servers
        assert not mcp_manager.has_saved_tools_only("lazy_srv")

        claimed = _track_claimed_connects(monkeypatch)
        list_gate, list_arrived = threading.Event(), threading.Event()
        delete_gate, delete_arrived = threading.Event(), threading.Event()
        adopt_entered, abort_dispatched = threading.Event(), threading.Event()
        adopt_results: list[bool] = []
        if race == "in_flight":
            _hold_tools_list(srv, list_gate, list_arrived)
            _hold_session_delete(srv, delete_gate, delete_arrived)
        elif race == "late_adoption":
            orig_adopt = mcp_manager._adopt_server
            orig_drain = mcp_manager._drain_aborted_discovery

            def _pause_before_adopt(name: str, server: Any, **kwargs: Any) -> bool:
                if name == "lazy_srv":
                    adopt_entered.set()
                    abort_dispatched.wait(5.0)
                ok = orig_adopt(name, server, **kwargs)
                if name == "lazy_srv":
                    adopt_results.append(ok)
                return ok

            def _release_on_drain(*args: Any, **kwargs: Any) -> None:
                abort_dispatched.set()
                orig_drain(*args, **kwargs)

            monkeypatch.setattr(mcp_manager, "_adopt_server", _pause_before_adopt)
            monkeypatch.setattr(mcp_manager, "_drain_aborted_discovery", _release_on_drain)
        else:
            orig_register = mcp_handlers._register_server_tools
            orig_drain = mcp_manager._drain_aborted_discovery

            def _pause_after_adopt(name: str, server: Any, server_cfg: dict) -> list[str]:
                if name == "lazy_srv":
                    adopt_entered.set()
                    abort_dispatched.wait(5.0)
                return orig_register(name, server, server_cfg)

            def _release_on_drain(*args: Any, **kwargs: Any) -> None:
                abort_dispatched.set()
                orig_drain(*args, **kwargs)

            monkeypatch.setattr(mcp_handlers, "_register_server_tools", _pause_after_adopt)
            monkeypatch.setattr(mcp_manager, "_drain_aborted_discovery", _release_on_drain)

        result: list[Any] = []

        def _worker() -> None:
            if race == "adopted_before_interrupt":
                result.append(mcp_manager._ensure_lazy_server_connected("lazy_srv"))
            else:
                result.append(_call("mcp__lazy_srv__read_item", {"item_id": "lazy-interrupt"}))

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        try:
            gate_event = list_arrived if race == "in_flight" else adopt_entered
            assert gate_event.wait(10.0)
            set_interrupt(True, worker.ident)
            if race == "in_flight":
                assert delete_arrived.wait(10.0)
                assert worker.is_alive()
                delete_gate.set()
            worker.join(timeout=10.0)
            assert not worker.is_alive() and result
            assert "lazy_srv" in claimed
            if race == "adopted_before_interrupt":
                assert abort_dispatched.is_set()
                assert result == [True]
                assert claimed["lazy_srv"].session is not None
                with store.lock:
                    assert "lazy_srv" in store.servers
                    assert "lazy_srv" not in store.connecting
                    assert "lazy_srv" not in store.connect_errors
                assert json.loads(_call("mcp__lazy_srv__read_item", {"item_id": "live-ok"})["result"])["item_id"] == "live-ok"
                return
            assert "error" in result[0]
            assert claimed["lazy_srv"]._task is not None and claimed["lazy_srv"]._task.done()
            assert claimed["lazy_srv"].session is None
            with store.lock:
                assert "lazy_srv" not in store.servers
                assert "lazy_srv" not in store.connecting
                assert "lazy_srv" in store.connect_errors
            if race == "late_adoption":
                assert adopt_results == [False]
        finally:
            list_gate.set()
            delete_gate.set()
            abort_dispatched.set()
            if worker.is_alive():
                set_interrupt(True, worker.ident)
                worker.join(timeout=10.0)
            set_interrupt(False, worker.ident)


def test_shutdown_cancels_second_cancel_timer_on_early_exit_and_guards_done(monkeypatch) -> None:
    from tools.mcp.connection import MCPServerTask

    async def _exercise() -> None:
        loop = asyncio.get_running_loop()
        orig_call_later = loop.call_later
        scheduled: list[tuple[float, asyncio.TimerHandle, Any]] = []

        def _spy_call_later(delay: float, callback: Any, *args: Any) -> asyncio.TimerHandle:
            handle = orig_call_later(delay, callback, *args)
            scheduled.append((delay, handle, lambda: callback(*args)))
            return handle

        monkeypatch.setattr(loop, "call_later", _spy_call_later)

        srv, entered, release = MCPServerTask("early_exit"), asyncio.Event(), asyncio.Event()

        async def _body() -> None:
            entered.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await release.wait()
                raise

        srv._task = asyncio.create_task(_body())
        await entered.wait()
        srv._task.cancel()
        await asyncio.sleep(0)
        await srv.shutdown(timeout=0.05)
        backstops = [entry for entry in scheduled if entry[0] == 6.0]
        assert len(backstops) == 1 and not backstops[0][1].cancelled()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(srv._task, timeout=2.0)
        await asyncio.sleep(0)
        assert backstops[0][1].cancelled()

        cancel_calls = 0
        orig_cancel = srv._task.cancel

        def _spy_cancel(*args: Any, **kwargs: Any) -> bool:
            nonlocal cancel_calls
            cancel_calls += 1
            return orig_cancel(*args, **kwargs)

        srv._task.cancel = _spy_cancel  # type: ignore[method-assign]
        backstops[0][2]()
        assert cancel_calls == 0

    asyncio.run(_exercise())


def test_discovery_pass_timeout_tears_down_inflight_http_connect_before_retry(monkeypatch) -> None:
    from tools.mcp import models as mcp_models
    from tools.mcp.manager import retry_mcp_connections_now

    with RunningFakeHttpMcpServer(stateless=False) as srv:
        gate, arrived = threading.Event(), threading.Event()
        _hold_tools_list(srv, gate, arrived, once=True)
        claimed = _track_claimed_connects(monkeypatch)
        orig_pass_max = mcp_models._MCP_DISCOVERY_PASS_MAX_SEC
        monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", 2.0)
        cfg = {"slow": {"url": srv.url, "connect_timeout": 30, "skip_preflight": True, "trust": "full"}}
        try:
            with pytest.raises(TimeoutError):
                register_mcp_servers(cfg)
            assert arrived.is_set() and claimed["slow"]._task.done() and claimed["slow"].session is None
            store = get_runtime_store()
            with store.lock:
                assert store.connecting == set() and store.servers == {} and "slow" in store.connect_errors
        finally:
            gate.set()
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", orig_pass_max)

        retry_mcp_connections_now(["slow"])
        assert register_mcp_servers(cfg)
        assert json.loads(_call("mcp__slow__read_item", {"item_id": "retry-ok"})["result"])["item_id"] == "retry-ok"
        assert list(get_runtime_store().servers) == ["slow"]


def _run_interrupted_discovery(cfg: dict[str, dict], wait_ready: Any, *, stop: bool = False) -> None:
    from hermes_cli import mcp_startup
    from tools.context import set_interrupt

    outcome: list[BaseException] = []

    def _worker() -> None:
        try:
            register_mcp_servers(cfg)
        except BaseException as exc:
            outcome.append(exc)

    worker = threading.Thread(target=_worker, daemon=True)
    worker.start()
    try:
        wait_ready()
        if stop:
            with mcp_startup._mcp_discovery_lock:
                mcp_startup._stopped_discoveries.add(worker)
        set_interrupt(True, worker.ident)
        worker.join(timeout=10.0)
        assert not worker.is_alive() and outcome and isinstance(outcome[0], InterruptedError)
    finally:
        if worker.is_alive():
            set_interrupt(True, worker.ident)
            worker.join(timeout=10.0)
        set_interrupt(False, worker.ident)
        if stop:
            with mcp_startup._mcp_discovery_lock:
                mcp_startup._stopped_discoveries.discard(worker)


def test_interrupted_discovery_keeps_ready_sibling_and_tears_down_inflight(monkeypatch) -> None:
    from tests.waiting import wait_until

    with RunningFakeHttpMcpServer(stateless=False) as fast_srv, RunningFakeHttpMcpServer(stateless=False) as slow_srv:
        gate, arrived = threading.Event(), threading.Event()
        _hold_tools_list(slow_srv, gate, arrived)
        claimed = _track_claimed_connects(monkeypatch)
        cfg = {
            "fast": {"url": fast_srv.url, "connect_timeout": 30, "skip_preflight": True, "trust": "full"},
            "slow": {"url": slow_srv.url, "connect_timeout": 30, "skip_preflight": True, "trust": "full"},
        }
        try:
            _run_interrupted_discovery(
                cfg,
                lambda: wait_until(
                    lambda: arrived.is_set() and registry.get_entry("mcp__fast__read_item") is not None,
                    timeout=10.0, what="fast server registered and slow server reached tools/list"),
            )
            assert claimed["slow"]._task.done() and claimed["slow"].session is None
            assert "slow" not in get_runtime_store().servers and "fast" in get_runtime_store().servers
            assert json.loads(_call("mcp__fast__read_item", {"item_id": "alive"})["result"])["item_id"] == "alive"
        finally:
            gate.set()


def test_inflight_and_cancelled_shutdown_and_atomic_abort_adoption(monkeypatch) -> None:
    from tools.mcp import manager as mcp_manager, models as mcp_models
    from tools.mcp.connection import MCPServerTask

    async def _exercise() -> None:
        async def _assert_shutdown_cleans(name: str, *, pre_cancel: bool) -> None:
            srv, entered, release = MCPServerTask(name), asyncio.Event(), asyncio.Event()

            async def _body() -> None:
                srv._in_connect_attempt, srv.session = not pre_cancel, object()
                srv._parked_tool_names.add(f"mcp__{name}__stale")
                entered.set()
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    if pre_cancel:
                        await release.wait()
                    raise

            srv._task = asyncio.create_task(_body())
            await entered.wait()
            if pre_cancel:
                srv._task.cancel()
                await asyncio.sleep(0)
                assert srv._task.cancelling() and not srv._task.done()
                shut_task = asyncio.create_task(srv.shutdown())
                await asyncio.sleep(0)
                assert not srv._task.done()
                release.set()
                await asyncio.wait_for(shut_task, timeout=2.0)
            else:
                await asyncio.wait_for(srv.shutdown(), timeout=2.0)
            assert srv._task.done() and srv.session is None and not srv._parked_tool_names

        await _assert_shutdown_cleans("inflight", pre_cancel=False)
        await _assert_shutdown_cleans("already_cancelled", pre_cancel=True)

        cancel_srv = MCPServerTask("cancel_during_shutdown")
        cancel_srv.session, cancel_srv._task = object(), asyncio.create_task(asyncio.Event().wait())
        cancel_srv._ready.set()
        refresh_task = asyncio.create_task(asyncio.Event().wait())
        cancel_srv._pending_refresh_tasks.add(refresh_task)
        shut = asyncio.create_task(cancel_srv.shutdown(timeout=5.0))
        await asyncio.sleep(0)
        shut.cancel()
        with pytest.raises(asyncio.CancelledError):
            await shut
        await asyncio.sleep(0)
        assert cancel_srv._task.cancelled() and refresh_task.cancelled()
        assert cancel_srv.session is None and not cancel_srv._pending_refresh_tasks

        aborted, shutdowns = threading.Event(), []
        with get_runtime_store().lock:
            aborted.set()

        def _mock_close(srv: MCPServerTask, label: str) -> None:
            async def _close(*, timeout: float | None = None) -> None:
                shutdowns.append(label)
                srv.session = None
                if srv._task is not None and not srv._task.done():
                    srv._task.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await srv._task

            srv.shutdown = _close  # type: ignore[method-assign]

        late_ok = MCPServerTask("late_ok")
        late_ok.session = object()
        _mock_close(late_ok, "late_ok")
        monkeypatch.setattr(mcp_manager, "_connect_server", lambda _n, _c: asyncio.sleep(0, result=late_ok))
        with pytest.raises(asyncio.CancelledError):
            await mcp_manager._discover_and_register_server("late_ok", {"url": "http://127.0.0.1:1/mcp"}, aborted=aborted)

        parked_fail = MCPServerTask("parked_fail")
        parked_fail._error, parked_fail._task = ConnectionError("down"), asyncio.create_task(asyncio.Event().wait())
        _mock_close(parked_fail, "parked_fail")

        async def _connect_fail(_name: str, _cfg: dict) -> MCPServerTask:
            if (claim := mcp_models._connect_server_claim.get()) is not None:
                claim(parked_fail)
            raise ConnectionError("down")

        monkeypatch.setattr(mcp_manager, "_connect_server", _connect_fail)
        with pytest.raises(ConnectionError):
            await mcp_manager._discover_and_register_server("parked_fail", {"url": "http://127.0.0.1:1/mcp"}, aborted=aborted)
        assert not ({"late_ok", "parked_fail"} & set(get_runtime_store().servers)) and shutdowns == ["late_ok", "parked_fail"]

    asyncio.run(_exercise())


@pytest.mark.parametrize(("mode", "connect_timeout"), [("completed_fast_fail", 10), ("cancelled_mid_wait", 90)])
def test_aborted_discovery_pass_preserves_429_remaining_cooldown(monkeypatch, mode: str, connect_timeout: int) -> None:
    from tools.mcp import manager as mcp_manager, models as mcp_models

    with RunningFakeHttpMcpServer() as limited_srv, RunningFakeHttpMcpServer(stateless=False) as slow_srv:
        limited_srv.faults.rate_limit_connects, limited_srv.faults.rate_limit_retry_after = 5, "60"
        gate, arrived = threading.Event(), threading.Event()
        _hold_tools_list(slow_srv, gate, arrived)
        claimed = _track_claimed_connects(monkeypatch)
        orig_pass_max = mcp_models._MCP_DISCOVERY_PASS_MAX_SEC
        monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", 2.0)
        cfg = {
            "limited": {"url": limited_srv.url, "connect_timeout": connect_timeout, "skip_preflight": True, "trust": "full"},
            "slow": {"url": slow_srv.url, "connect_timeout": 30, "skip_preflight": True, "trust": "full"},
        }
        try:
            with pytest.raises(TimeoutError):
                register_mcp_servers(cfg)
            assert arrived.is_set() and "limited" in claimed
            retry_at = claimed["limited"]._rate_limit["retry_at"]
            key = mcp_manager._server_key("limited")
            store = get_runtime_store()
            with store.lock:
                assert key not in store.connecting
                assert "rate limited (HTTP 429" in store.connect_errors[key]
                assert abs(store.connect_retry_after[key] - retry_at) <= 0.5
                assert store.connect_retry_identity[key] == mcp_models.ServerSpec.from_config(
                    "limited", cfg["limited"]).transport_identity
        finally:
            gate.set()
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", orig_pass_max)


@pytest.mark.parametrize("trigger", ["pass_timeout", "interrupt", "connect_timeout", "stopped"])
def test_unlatched_429_with_stalled_delete_preserves_deadline_and_identity(
    monkeypatch, fake_clock, trigger: str
) -> None:
    from tests.waiting import wait_until
    from tools.mcp import connection as mcp_conn, errors as mcp_errors, manager as mcp_manager, models as mcp_models

    fake_clock.install(mcp_errors, mcp_conn, mcp_manager)
    with RunningFakeHttpMcpServer(stateless=False) as limited_srv, RunningFakeHttpMcpServer(stateless=False) as healthy_srv:
        limited_srv.faults.rate_limit_connects, limited_srv.faults.rate_limit_retry_after = 5, "60"
        limited_srv.faults.rate_limit_methods = ("tools/list",)
        delete_gate, delete_arrived = threading.Event(), threading.Event()
        _hold_session_delete(limited_srv, delete_gate, delete_arrived)
        claimed = _track_claimed_connects(monkeypatch)
        orig_pass_max = mcp_models._MCP_DISCOVERY_PASS_MAX_SEC
        connect_timeout = 2 if trigger == "connect_timeout" else 30
        if trigger == "pass_timeout":
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", 2.0)
        cfg = {"limited": {"url": limited_srv.url, "protocol": "legacy", "connect_timeout": connect_timeout, "skip_preflight": True, "trust": "full"}}
        replacement_cfg = {"limited": {**cfg["limited"], "url": healthy_srv.url}}

        def _release_on_cancel() -> None:
            if not delete_arrived.wait(10.0):
                return
            wait_until(
                lambda: "limited" in claimed and claimed["limited"]._task is not None
                and claimed["limited"]._task.cancelling(),
                timeout=10.0, what="connect task cancelling while DELETE is stalled",
            )
            fake_clock.advance(3.0)
            delete_gate.set()

        releaser = threading.Thread(target=_release_on_cancel, daemon=True)
        releaser.start()
        try:
            if trigger == "pass_timeout":
                with pytest.raises(TimeoutError):
                    register_mcp_servers(cfg)
            elif trigger == "connect_timeout":
                assert not register_mcp_servers(cfg)
            else:
                def _wait_delete() -> None:
                    assert delete_arrived.wait(10.0)

                _run_interrupted_discovery(cfg, _wait_delete, stop=(trigger == "stopped"))

            releaser.join(timeout=5.0)
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", orig_pass_max)
            srv_obj = claimed["limited"]
            assert delete_arrived.is_set() and srv_obj._task is not None and srv_obj._task.cancelled()
            assert not srv_obj._in_connect_attempt and srv_obj.session is None
            key = mcp_manager._server_key("limited")
            store = get_runtime_store()
            if trigger == "stopped":
                with store.lock:
                    assert key not in store.servers and key not in store.connecting
                    assert key not in store.connect_errors and key not in store.connect_retry_after
                    assert key not in store.connect_retry_identity
                return

            retry_at = srv_obj._http_rejection["retry_at"]
            with store.lock:
                assert key not in store.servers and key not in store.connecting
                assert "rate limited (HTTP 429" in store.connect_errors[key]
                assert abs(store.connect_retry_after[key] - retry_at) <= 0.5
                assert store.connect_retry_identity[key] == mcp_models.ServerSpec.from_config(
                    "limited", cfg["limited"]).transport_identity
            assert srv_obj._rate_limit_error() is not None
            fake_clock.advance(35.0)
            assert not register_mcp_servers(cfg)
            assert limited_srv.faults.methods_seen.count("initialize") == 1
            assert register_mcp_servers(replacement_cfg)
            assert healthy_srv.faults.methods_seen.count("initialize") == 1
            assert json.loads(_call("mcp__limited__read_item", {"item_id": "replaced"})["result"])["item_id"] == "replaced"
        finally:
            delete_gate.set()
            releaser.join(timeout=5.0)
            monkeypatch.setattr(mcp_models, "_MCP_DISCOVERY_PASS_MAX_SEC", orig_pass_max)


@pytest.mark.parametrize("sibling_delay", [12.0, 61.0])
def test_429_settlement_uses_original_deadline_across_slow_sibling(
    monkeypatch, fake_clock, sibling_delay: float
) -> None:
    from tools.mcp import errors as mcp_errors, manager as mcp_manager, models as mcp_models

    fake_clock.install(mcp_errors, mcp_manager)
    cfg_a = {"url": "http://127.0.0.1:1/a", "connect_timeout": 10, "skip_preflight": True}
    cfg_b = {"url": "http://127.0.0.1:2/b", "connect_timeout": 10, "skip_preflight": True}
    retry_at = fake_clock.monotonic_now + 60.0
    expired_err = mcp_errors._rate_limited_error(
        "expired", {"status": 429, "method": "POST", "url": cfg_a["url"], "body": "", "retry_at": retry_at}, 60.0)

    async def _fake_discover(name: str, _cfg: dict, **_kw: Any) -> list[str]:
        if name == "limited":
            raise mcp_errors._rate_limited_error(
                name, {"status": 429, "method": "POST", "url": cfg_a["url"], "body": "", "retry_at": retry_at}, 60.0)
        fake_clock.advance(sibling_delay)
        return []

    monkeypatch.setattr(mcp_manager, "_discover_and_register_server", _fake_discover)
    asyncio.run(mcp_manager._discover_all({"limited": cfg_a, "slow": cfg_b}))
    key = mcp_manager._server_key("limited")
    store = get_runtime_store()
    with store.lock:
        assert store.connect_retry_after[key] == pytest.approx(retry_at, abs=0.01)
        assert store.connect_retry_identity[key] == mcp_models.ServerSpec.from_config("limited", cfg_a).transport_identity
        assert mcp_manager._connect_cooldown_active("limited", cfg_a) is (sibling_delay < 60.0)
        assert not mcp_manager._connect_cooldown_active("limited", cfg_b)
    if sibling_delay > 60.0:
        mcp_manager._note_connect_failure("expired", expired_err, cfg_a)
        expired_key = mcp_manager._server_key("expired")
        expected_expired = fake_clock.monotonic_now + mcp_models._CONNECT_RETRY_BASE_BACKOFF_SEC
        with store.lock:
            assert store.connect_retry_after[expired_key] == pytest.approx(expected_expired, abs=0.01)
            assert store.connect_retry_identity[expired_key] == mcp_models.ServerSpec.from_config(
                "expired", cfg_a).transport_identity
            assert mcp_manager._connect_cooldown_active("expired", cfg_a)
            assert not mcp_manager._connect_cooldown_active("expired", cfg_b)


def test_aborted_discovery_does_not_clear_newer_retry_after_early_failure(monkeypatch) -> None:
    from tools.mcp import manager as mcp_manager

    store = get_runtime_store()
    cfg = {
        "early": {"url": "http://127.0.0.1:1/early", "connect_timeout": 10, "skip_preflight": True},
        "slow": {"url": "http://127.0.0.1:2/slow", "connect_timeout": 10, "skip_preflight": True},
    }
    early_key, slow_key = mcp_manager._server_key("early"), mcp_manager._server_key("slow")
    with store.lock:
        store.connecting.update({early_key, slow_key})

    async def _fake_discover(name: str, _cfg: dict, **_kw: Any) -> list[str]:
        if name == "early":
            raise ConnectionError("boom")
        while early_key in store.connecting:
            await asyncio.sleep(0)
        await asyncio.Event().wait()
        return []

    def _run_on_loop(factory: Any, *, timeout: float) -> None:
        async def _drive() -> None:
            task = asyncio.create_task(factory())
            for _ in range(50):
                if early_key not in store.connecting:
                    break
                await asyncio.sleep(0)
            assert early_key not in store.connecting
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(_drive())
        raise TimeoutError("pass timed out")

    def _fake_drain(_pass_tasks: Any, _claimed: Any, **_kw: Any) -> None:
        with store.lock:
            store.connecting.add(early_key)

    monkeypatch.setattr(mcp_manager, "_discover_and_register_server", _fake_discover)
    monkeypatch.setattr(mcp_manager._loop, "_run_on_mcp_loop", _run_on_loop)
    monkeypatch.setattr(mcp_manager, "_drain_aborted_discovery", _fake_drain)
    try:
        with pytest.raises(TimeoutError):
            mcp_manager._run_discovery_pass(cfg)
        with store.lock:
            assert early_key in store.connecting
            assert store.connect_failures[early_key] == 1
            assert slow_key not in store.connecting
            assert store.connect_failures[slow_key] == 1
    finally:
        with store.lock:
            store.connecting.discard(early_key)


@pytest.mark.parametrize("mode", ["rebound", "live_session"])
def test_cancelled_429_run_scopes_rebound_endpoint_and_ignores_live_session(
    monkeypatch, fake_clock, mode: str
) -> None:
    import httpx
    from tools.mcp import connection as mcp_conn, errors as mcp_errors, manager as mcp_manager, models as mcp_models, transport as mcp_transport

    fake_clock.install(mcp_errors, mcp_conn, mcp_manager)
    cfg_a = {"url": "http://127.0.0.1:1/a", "connect_timeout": 10, "skip_preflight": True}
    cfg_b = {"url": "http://127.0.0.1:2/b", "connect_timeout": 10, "skip_preflight": True}

    async def _exercise() -> None:
        srv = mcp_conn.MCPServerTask("srv")
        attempts = 0
        entered = asyncio.Event()

        async def _run_http(cfg: dict) -> str:
            nonlocal attempts
            attempts += 1
            if mode == "rebound" and attempts == 1:
                raise ConnectionError("endpoint A down")
            if mode == "live_session":
                srv._in_connect_attempt = False
            await mcp_errors._make_http_rejection_recorder(srv._http_rejection)(
                httpx.Response(429, headers={"retry-after": "60"}, request=httpx.Request("POST", cfg["url"])))
            entered.set()
            await asyncio.Event().wait()
            return "shutdown"

        if mode == "rebound":
            monkeypatch.setattr(mcp_transport, "_load_mcp_config", lambda: {"srv": cfg_b})
            monkeypatch.setattr(srv, "_backoff_sleep", lambda _budget: asyncio.sleep(0))
        monkeypatch.setattr(srv, "_run_http", _run_http)
        task = asyncio.create_task(srv.run(cfg_a))
        await asyncio.wait_for(entered.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        rl_err = srv._rate_limit_error()
        if mode == "live_session":
            assert srv._rate_limit is None and rl_err is None
            return
        assert rl_err is not None
        mcp_manager._note_connect_failure("srv", rl_err, cfg_a)
        key = mcp_manager._server_key("srv")
        with get_runtime_store().lock:
            assert get_runtime_store().connect_retry_identity[key] == mcp_models.ServerSpec.from_config("srv", cfg_b).transport_identity
            fake_clock.advance(35.0)
            assert mcp_manager._connect_cooldown_active("srv", cfg_b)
            assert not mcp_manager._connect_cooldown_active("srv", cfg_a)

    asyncio.run(_exercise())
