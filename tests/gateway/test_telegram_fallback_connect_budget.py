"""One request's fallback path walk shares a connect budget that ends inside the send deadline.

The adapter bounds every text send with a 30s wall-clock deadline, but httpx's connect timeout
applies per path. Three hung paths at the stock 10s connect timeout used up the whole deadline. The
deadline then fired mid-walk as a bare TimeoutError, which the send classifier treats as
"may have been delivered", so the message was dropped with no retry.
"""

import httpx
import pytest

import plugins.platforms.telegram.telegram_network as tnet


class _Clock:
    now = 1000.0

    def monotonic(self):
        return self.now


class _HangingConnect(httpx.AsyncBaseTransport):
    """An inner pool whose connect hangs for the request's whole connect timeout (advancing the
    fake clock by it), then times out."""

    def __init__(self, calls, clock):
        self.calls, self.clock = calls, clock

    async def handle_async_request(self, request):
        connect = request.extensions["timeout"]["connect"]
        self.calls.append((request.url.host, connect))
        self.clock.now += connect
        raise httpx.ConnectTimeout("connect timed out", request=request)

    async def aclose(self):
        return None


class _TimeoutThenOk(httpx.AsyncBaseTransport):
    """Times out for the listed hosts (advancing the fake clock by the connect timeout), answers
    200 for any other host."""

    def __init__(self, calls, clock, failing):
        self.calls, self.clock, self.failing = calls, clock, failing

    async def handle_async_request(self, request):
        host = request.url.host
        connect = request.extensions["timeout"]["connect"]
        self.calls.append((host, connect))
        if host in self.failing:
            self.clock.now += connect
            raise httpx.ConnectTimeout("connect timed out", request=request)
        return httpx.Response(200, request=request, text="ok")

    async def aclose(self):
        return None


class _CaptureRequest:
    """Stands in for PTB's HTTPXRequest: keeps the httpx kwargs build_ptb_requests hands it."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs


def _stock_send_request():
    request = httpx.Request("POST", "https://api.telegram.org/botTOKEN/sendMessage")
    timeouts = tnet.ptb_request_kwargs()
    request.extensions["timeout"] = {"connect": timeouts["connect_timeout"], "read": timeouts["read_timeout"],
                                     "write": timeouts["write_timeout"], "pool": timeouts["pool_timeout"]}
    return request


@pytest.mark.asyncio
@pytest.mark.parametrize("which", [0, 1], ids=["general", "getUpdates"])
async def test_built_transports_walk_every_path_within_the_send_deadline(monkeypatch, which):
    """Every path in the first walk (the stock two-seed window plus the hostname) is tried, and the
    walk ends with the underlying ConnectTimeout. It must not run into the send deadline."""
    clock = _Clock()
    monkeypatch.setattr(tnet.time, "monotonic", clock.monotonic)
    calls = []
    monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", lambda **kw: _HangingConnect(calls, clock))
    requests = tnet.build_ptb_requests(_CaptureRequest, fallback_ips=list(tnet.SEED_FALLBACK_IPS), proxy_url=None,
                                       verify=False)
    transport = requests[which].kwargs["httpx_kwargs"]["transport"]

    with pytest.raises(httpx.ConnectTimeout):
        await transport.handle_async_request(_stock_send_request())

    assert [host for host, _ in calls] == [*tnet.SEED_FALLBACK_IPS[:2], "api.telegram.org"]
    # The sticky/first path keeps the stock 10s connect; the walk total stays well inside 30s.
    assert calls[0][1] == 10.0
    assert sum(connect for _, connect in calls) == 15.0


@pytest.mark.asyncio
async def test_wider_seed_pool_rotates_two_seeds_per_walk_and_keeps_stock_shares(monkeypatch):
    """The expanded seed pool must not stretch one walk: each walk still takes only the stock two
    seeds (then the hostname), so connects keep the stock 10s/2.5s/2.5s slices of the 15s budget.
    Successive walks rotate through the rest of the pool, so every seed is reached across retries."""
    assert len(tnet.SEED_FALLBACK_IPS) > 2
    clock = _Clock()
    monkeypatch.setattr(tnet.time, "monotonic", clock.monotonic)
    calls = []
    monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", lambda **kw: _HangingConnect(calls, clock))
    transport = tnet.TelegramFallbackTransport(list(tnet.SEED_FALLBACK_IPS), connect_budget=15.0)
    request = _stock_send_request()
    walks = []
    step = tnet._SEED_FALLBACKS_PER_WALK
    for _ in range(len(tnet.SEED_FALLBACK_IPS) // step):
        calls.clear()
        clock.now = 1000.0
        with pytest.raises(httpx.ConnectTimeout):
            await transport.handle_async_request(request)
        walks.append(list(calls))

    seen = []
    for index, walk in enumerate(walks):
        start = (index * step) % len(tnet.SEED_FALLBACK_IPS)
        expected = [tnet.SEED_FALLBACK_IPS[(start + offset) % len(tnet.SEED_FALLBACK_IPS)] for offset in range(step)]
        assert [host for host, _ in walk] == [*expected, "api.telegram.org"]
        assert [connect for _, connect in walk] == [10.0, 2.5, 2.5]
        seen.extend(expected)
    assert set(seen) == set(tnet.SEED_FALLBACK_IPS)


@pytest.mark.asyncio
async def test_walk_after_a_full_timeout_recovers_through_the_next_seed_window(monkeypatch):
    """The first walk times out on seeds[0:2] and the hostname; the next request's walk rotates to
    the next two-seed window and recovers through a seed the first walk never tried."""
    clock = _Clock()
    monkeypatch.setattr(tnet.time, "monotonic", clock.monotonic)
    calls = []
    failing = {*tnet.SEED_FALLBACK_IPS[:2], "api.telegram.org"}
    monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", lambda **kw: _TimeoutThenOk(calls, clock, failing))
    transport = tnet.TelegramFallbackTransport(list(tnet.SEED_FALLBACK_IPS), connect_budget=15.0)
    request = _stock_send_request()

    with pytest.raises(httpx.ConnectTimeout):
        await transport.handle_async_request(request)
    assert [host for host, _ in calls] == [*tnet.SEED_FALLBACK_IPS[:2], "api.telegram.org"]
    assert sum(connect for _, connect in calls) == 15.0

    calls.clear()
    clock.now = 1000.0
    resp = await transport.handle_async_request(request)
    assert resp.status_code == 200
    assert [host for host, _ in calls] == [tnet.SEED_FALLBACK_IPS[2]]
    assert transport._sticky_ip == tnet.SEED_FALLBACK_IPS[2]


@pytest.mark.asyncio
async def test_sticky_seed_walk_stays_at_stock_three_paths(monkeypatch):
    """A sticky seed counts toward the two-seed window, so re-walking after the sticky path fails
    keeps the stock 3-path geometry (sticky + one other seed + hostname) and its connect slices."""
    clock = _Clock()
    monkeypatch.setattr(tnet.time, "monotonic", clock.monotonic)
    calls = []
    monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", lambda **kw: _HangingConnect(calls, clock))
    transport = tnet.TelegramFallbackTransport(list(tnet.SEED_FALLBACK_IPS), connect_budget=15.0)
    transport._sticky_ip = tnet.SEED_FALLBACK_IPS[0]

    with pytest.raises(httpx.ConnectTimeout):
        await transport.handle_async_request(_stock_send_request())

    assert [host for host, _ in calls] == [tnet.SEED_FALLBACK_IPS[0], tnet.SEED_FALLBACK_IPS[1], "api.telegram.org"]
    assert [connect for _, connect in calls] == [10.0, 2.5, 2.5]


@pytest.mark.asyncio
async def test_tighter_configured_connect_is_never_widened(monkeypatch):
    calls = []
    monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", lambda **kw: _HangingConnect(calls, _Clock()))
    transport = tnet.TelegramFallbackTransport(tnet.SEED_FALLBACK_IPS, connect_budget=15.0)
    request = _stock_send_request()
    request.extensions["timeout"]["connect"] = 1.0

    with pytest.raises(httpx.ConnectTimeout):
        await transport.handle_async_request(request)

    assert [connect for _, connect in calls] == [1.0, 1.0, 1.0]


@pytest.mark.asyncio
async def test_capped_walk_keeps_the_seed_window_at_the_tail_after_many_doh_answers(monkeypatch):
    """Discovery appends the seed IPs after the DoH answers. With more DoH answers than the FD cap,
    the walk still ends with the seed window and then the hostname: the cap trims DoH answers only."""
    clock = _Clock()
    monkeypatch.setattr(tnet.time, "monotonic", clock.monotonic)
    calls = []
    monkeypatch.setattr(tnet.httpx, "AsyncHTTPTransport", lambda **kw: _HangingConnect(calls, clock))
    doh = [f"149.154.161.{n}" for n in range(10, 10 + tnet.MAX_FALLBACK_IPS + 1)]
    request = tnet.build_ptb_requests(
        _CaptureRequest, fallback_ips=[*doh, *tnet.SEED_FALLBACK_IPS], proxy_url=None, verify=False)[0]
    transport = request.kwargs["httpx_kwargs"]["transport"]

    with pytest.raises(httpx.ConnectTimeout):
        await transport.handle_async_request(_stock_send_request())

    attempted = [host for host, _ in calls]
    assert attempted == [*doh[:tnet.MAX_FALLBACK_IPS], *tnet.SEED_FALLBACK_IPS[:2], "api.telegram.org"]
