"""Relay re-dial schedule: full jitter, a ladder that survives short-lived
connections, and a reset only after a healthy one.

The connector closes every relay socket in the same second when it restarts.
A fixed re-dial delay sends the whole fleet back in the same instant; these
tests pin the spread (distribution bounds with a seeded RNG and a fake clock,
no real sleeping) and the supervisor wiring against a real WebSocket server.
"""

from __future__ import annotations

import asyncio
import json
import random
import statistics

import pytest

from gateway.relay.redial_backoff import RedialBackoff
from gateway.relay.ws_transport import WEBSOCKETS_AVAILABLE, WebSocketRelayTransport
from tests.waiting import async_wait_until

if WEBSOCKETS_AVAILABLE:
    import websockets

DESCRIPTOR = {
    "contract_version": 1,
    "platform": "discord",
    "label": "Discord",
    "max_message_length": 2000,
    "supports_draft_streaming": False,
    "supports_edit": True,
    "supports_threads": True,
    "markdown_dialect": "discord",
    "len_unit": "chars",
}


class _Clock:
    """Fake monotonic clock. ``step`` advances it on every read, so the time
    between a connection's handshake and its close is exactly ``step``."""

    def __init__(self, step: float = 0.0) -> None:
        self.now = 1000.0
        self.step = step

    def __call__(self) -> float:
        self.now += self.step
        return self.now


def _backoff(seed: int = 7, clock: _Clock | None = None) -> RedialBackoff:
    return RedialBackoff(rng=random.Random(seed), clock=clock or _Clock())


# ── distribution ─────────────────────────────────────────────────────────────


def test_first_redial_after_a_drop_is_spread_over_the_first_window():
    """One fleet-wide drop: every agent's first wait is uniform in [0, 5 s], so
    the re-dials spread over 5 s, while one dropped socket still comes back in
    ~2.5 s at the median."""
    firsts = [_backoff(seed).next_delay() for seed in range(5000)]
    assert all(0.0 <= d <= 5.0 for d in firsts)
    assert 2.25 <= statistics.median(firsts) <= 2.75
    # Spread, not a constant: no 100 ms slice holds more than ~3x its fair share
    # (2% of agents per slice when uniform).
    buckets = [0] * 50
    for d in firsts:
        buckets[min(int(d / 0.1), 49)] += 1
    assert max(buckets) <= 0.06 * len(firsts)
    assert min(firsts) < 0.1 and max(firsts) > 4.9


def test_window_doubles_per_attempt_up_to_the_cap():
    b = _backoff()
    windows = []
    for _ in range(7):
        windows.append(b.window())
        b.next_delay()
    assert windows == [5.0, 10.0, 20.0, 40.0, 60.0, 60.0, 60.0]


def test_every_rung_is_full_jitter_within_its_window():
    rng = random.Random(3)
    for attempt, window in enumerate([5.0, 10.0, 20.0, 40.0, 60.0]):
        draws = []
        for _ in range(2000):
            b = RedialBackoff(rng=rng, clock=_Clock())
            b.attempt = attempt
            draws.append(b.next_delay())
        assert all(0.0 <= d <= window for d in draws)
        # Lower half of the window is used too (full jitter, not "half jitter").
        assert sum(d < window / 2 for d in draws) >= 0.4 * len(draws)


def test_a_long_outage_does_not_overflow_the_window():
    b = _backoff()
    b.attempt = 10_000
    assert b.window() == 60.0
    assert 0.0 <= b.next_delay() <= 60.0


# ── ladder state ─────────────────────────────────────────────────────────────


def test_short_lived_connection_keeps_climbing_the_ladder():
    """A connector that accepts, answers the hello and drops the socket soon
    after is still failing: the next wait must come from a higher rung."""
    clock = _Clock()
    b = _backoff(clock=clock)
    for expected_attempt in range(1, 5):
        b.next_delay()
        b.connection_up(expected_attempt)
        clock.now += 5.0
        b.connection_down(expected_attempt, 1011)
        assert b.attempt == expected_attempt


def test_connection_that_stayed_healthy_resets_the_ladder():
    clock = _Clock()
    b = _backoff(clock=clock)
    for _ in range(4):
        b.next_delay()
    b.connection_up("conn")
    clock.now += 60.0
    b.connection_down("conn", 1006)
    assert b.attempt == 0
    assert b.window() == 5.0


def test_try_again_later_close_skips_a_rung():
    """1013 is the server asking for less traffic."""
    clock = _Clock()
    b = _backoff(clock=clock)
    b.connection_up("conn")
    clock.now += 600.0
    b.connection_down("conn", 1013)
    assert b.attempt == 1
    assert b.window() == 10.0


@pytest.mark.parametrize("code", [1001, 1012])
def test_planned_restart_close_uses_the_normal_first_window(code):
    clock = _Clock()
    b = _backoff(clock=clock)
    b.connection_up("conn")
    clock.now += 600.0
    b.connection_down("conn", code)
    assert b.attempt == 0
    assert b.window() == 5.0


@pytest.mark.parametrize("stale_code", [None, 1013])
def test_a_stale_reader_ending_does_not_touch_the_live_connection(stale_code):
    clock = _Clock()
    b = _backoff(clock=clock)
    for _ in range(3):
        b.next_delay()
    b.connection_up("new")
    clock.now += 120.0
    b.connection_down("old", stale_code)
    assert b.attempt == 3  # the old socket's end proves nothing, its close code included
    b.connection_down("new", None)
    assert b.attempt == 0  # the live one was timed from its own handshake


def test_try_again_later_before_any_handshake_still_counts():
    """A dial the server refuses with 1013 before answering the hello is the
    current connection, not a stale one: the hint applies."""
    b = _backoff()
    b.next_delay()
    b.connection_down("never-answered", 1013)
    assert b.attempt == 2


# ── supervisor wiring ────────────────────────────────────────────────────────


class _FlappingConnector:
    """Accepts every upgrade, answers the hello with a descriptor, then closes
    with ``close_code``. ``dials`` counts connections."""

    def __init__(self, close_code: int) -> None:
        self._server = None
        self.url = ""
        self.dials = 0
        self._close_code = close_code

    async def start(self) -> None:
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        port = next(iter(self._server.sockets)).getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, ws) -> None:
        self.dials += 1
        async for raw in ws:
            if any(json.loads(line).get("type") == "hello" for line in str(raw).split("\n") if line.strip()):
                await ws.send(json.dumps({"type": "descriptor", "descriptor": DESCRIPTOR}) + "\n")
                await ws.close(code=self._close_code)
                return


def _transport(
    url: str, clock: _Clock, waits: list[tuple[float, float]], *, park_after: int
) -> WebSocketRelayTransport:
    t = WebSocketRelayTransport(url, "discord", "appShared", reconnect=True)
    t._redial = RedialBackoff(rng=random.Random(11), clock=clock)
    parked = asyncio.Event()  # never set: disconnect() cancels the parked wait

    async def recorded_sleep(delay: float) -> None:
        # (delay, window it was drawn from) — the window is one rung below the
        # current one because next_delay() already climbed.
        waits.append((delay, t._redial.first_window_s * 2 ** (t._redial.attempt - 1)))
        if len(waits) > park_after:
            # Enough samples: park the supervisor between dials so teardown never
            # races a half-open socket.
            await parked.wait()
        await asyncio.sleep(0)

    t._redial_sleep = recorded_sleep
    return t


pytestmark_ws = pytest.mark.skipif(not WEBSOCKETS_AVAILABLE, reason="websockets not installed")


@pytestmark_ws
@pytest.mark.asyncio
async def test_supervisor_climbs_the_jittered_ladder_across_a_connector_crash_loop():
    """Real socket: every re-dial succeeds and is dropped 20 ms later. The
    supervisor's waits come from windows 5, 10, 20, 40 s, each jittered."""
    clock = _Clock(step=5.0)  # each connection lives 5 s: short-lived
    srv = _FlappingConnector(1011)
    await srv.start()
    waits: list[tuple[float, float]] = []
    t = _transport(srv.url, clock, waits, park_after=4)
    try:
        await t.connect()
        await t.handshake()
        await async_wait_until(lambda: len(waits) >= 5, timeout=10)
        windows = [w for _, w in waits[:4]]
        assert windows == [5.0, 10.0, 20.0, 40.0]
        assert all(0.0 <= d <= w for d, w in waits[:4])
        assert len({round(d, 6) for d, _ in waits[:4]}) == 4  # jittered, not fixed
    finally:
        await t.disconnect()
        await srv.stop()


@pytestmark_ws
@pytest.mark.asyncio
async def test_supervisor_restarts_from_the_first_window_after_a_healthy_connection():
    """Real socket that stays up past the stability window before each close
    (each connection lives 61 s on the fake clock): every re-dial is drawn from
    the first window again — one dropped socket recovers fast."""
    clock = _Clock(step=61.0)
    srv = _FlappingConnector(1012)
    await srv.start()
    waits: list[tuple[float, float]] = []
    t = _transport(srv.url, clock, waits, park_after=3)
    try:
        await t.connect()
        await t.handshake()
        await async_wait_until(lambda: len(waits) >= 4, timeout=10)
        assert [w for _, w in waits[:3]] == [5.0, 5.0, 5.0]
    finally:
        await t.disconnect()
        await srv.stop()


@pytestmark_ws
@pytest.mark.asyncio
async def test_supervisor_honours_try_again_later():
    """A healthy connection closed 1013: the re-dial skips the first rung."""
    clock = _Clock(step=61.0)
    srv = _FlappingConnector(1013)
    await srv.start()
    waits: list[tuple[float, float]] = []
    t = _transport(srv.url, clock, waits, park_after=2)
    try:
        await t.connect()
        await t.handshake()
        await async_wait_until(lambda: len(waits) >= 3, timeout=10)
        assert [w for _, w in waits[:2]] == [10.0, 10.0]
    finally:
        await t.disconnect()
        await srv.stop()


def test_production_defaults_spread_the_first_redial():
    """The transport production builds (no backoff arguments) uses the
    jittered schedule, not a fixed 1 s."""
    if not WEBSOCKETS_AVAILABLE:
        pytest.skip("websockets not installed")
    t = WebSocketRelayTransport("ws://127.0.0.1:1", "discord", "bot", reconnect=True)
    assert t._redial.window() == 5.0
    assert t._redial.max_window_s == 60.0


@pytest.mark.asyncio
async def test_failed_wake_redial_keeps_the_dormant_cadence_not_the_outage_ladder():
    """A wake after go_dormant() whose first dial fails retries on the dormant
    cadence (1 s, then 2 s), even when earlier short-lived connections left the
    outage ladder at its cap: the outbound waiting on the wake has seconds."""
    if not WEBSOCKETS_AVAILABLE:
        pytest.skip("websockets not installed")
    t = WebSocketRelayTransport("ws://127.0.0.1:1", "discord", "bot", reconnect=True)
    t._redial = RedialBackoff(rng=random.Random(5), clock=_Clock())
    t._redial.attempt = 5  # window already at the 60 s cap
    t._dormant = True
    t._dormant_redial_s = 1.0
    waits: list[float] = []
    dials = 0

    async def recorded_sleep(delay: float) -> None:
        waits.append(delay)

    async def dial() -> None:
        nonlocal dials
        dials += 1
        if dials == 1:
            raise ConnectionError("transient wake dial failure")

    t._redial_sleep = recorded_sleep
    t._dial_and_start = dial
    await asyncio.wait_for(t._reconnect_loop(), timeout=5)
    assert waits == [1.0, 2.0]
    assert dials == 2
