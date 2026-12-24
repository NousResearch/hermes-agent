"""FanoutTransport drains loop-bound peers directly on their asyncio loop without spawning threads."""
from __future__ import annotations

import asyncio
import threading
import pytest

from tests.waiting import async_wait_until
from tui_gateway.transport import FanoutTransport


class _FakeAsyncTransport:
    def __init__(self, loop: asyncio.AbstractEventLoop, gate: asyncio.Event | None = None) -> None:
        self._loop = loop
        self._gate = gate
        self.received: list[dict] = []
        self.batches: list[int] = []
        self.in_flight = asyncio.Event()
        self.closed = False
        self.aborted = False

    async def write_many_if_current_async(self, batch, is_current) -> bool:
        self.in_flight.set()
        if self._gate is not None:
            await self._gate.wait()
        if not is_current():
            return True
        frames = list(batch)
        self.batches.append(len(frames))
        self.received.extend(frames)
        return True

    def write(self, obj: dict) -> bool:  # pragma: no cover - async path used
        raise AssertionError("sync write must not be called for loop-bound transport")

    def close(self) -> None:
        self.closed = True

    def abort(self) -> None:
        self.aborted = True


@pytest.mark.asyncio
async def test_fanout_async_peer_spawns_zero_threads_and_preserves_order(monkeypatch):
    loop = asyncio.get_running_loop()
    peer = _FakeAsyncTransport(loop)
    fanout = FanoutTransport(peer)

    spawned: list[str] = []
    real_start = threading.Thread.start

    def _spy_start(self):
        spawned.append(self.name)
        return real_start(self)

    monkeypatch.setattr(threading.Thread, "start", _spy_start)

    for i in range(60):
        fanout.write({"seq": i})
    await async_wait_until(lambda: len(peer.received) == 60, timeout=3.0, what="first burst")

    # Second separate burst after idle also spawns zero threads.
    for i in range(60, 100):
        fanout.write({"seq": i})
    await async_wait_until(lambda: len(peer.received) == 100, timeout=3.0, what="second burst")

    assert spawned == []
    assert [f["seq"] for f in peer.received] == list(range(100))


@pytest.mark.asyncio
async def test_fanout_cancelled_drain_resets_writing_and_allows_reattach():
    loop = asyncio.get_running_loop()
    gate = asyncio.Event()
    peer = _FakeAsyncTransport(loop, gate=gate)
    fanout = FanoutTransport(peer)

    fanout.write({"seq": 1})
    await asyncio.wait_for(peer.in_flight.wait(), timeout=2.0)

    # Cancel the active drain task (simulating loop shutdown / task cancellation).
    task = fanout._peers[0].task
    assert task is not None
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert fanout._peers == []
    assert not fanout.contains(peer)

    # Re-attaching the same transport later must drain cleanly (writing flag not stranded).
    peer._gate = None
    assert fanout.attach(peer) is True
    fanout.write({"seq": 2})
    await async_wait_until(lambda: peer.received == [{"seq": 2}], timeout=2.0, what="reattached drain")


@pytest.mark.asyncio
async def test_fanout_slow_peer_does_not_block_fast_peer_and_overflow_bounds_queue():
    loop = asyncio.get_running_loop()
    slow_gate = asyncio.Event()
    slow = _FakeAsyncTransport(loop, gate=slow_gate)
    fast = _FakeAsyncTransport(loop)
    fanout = FanoutTransport(slow, fast)

    fanout.write({"seq": 0})
    await asyncio.wait_for(slow.in_flight.wait(), timeout=2.0)

    # Fast peer keeps draining while slow peer is wedged.
    for i in range(1, 20):
        fanout.write({"seq": i})
    await async_wait_until(lambda: len(fast.received) == 20, timeout=2.0, what="fast peer receives")
    assert slow.received == []

    # Exceeding _MAX_PENDING_BYTES drops the slow peer cleanly with an overflow notice
    # while the fast peer drains each chunk on its loop task.
    chunk = "x" * (512 * 1024)
    notices: list[dict] = []
    for i in range(12):
        fanout.write({"pad": chunk, "i": i}, overflow=lambda _t: notices.append({"gap": True}) or {"gap": True})
        await async_wait_until(lambda n=21 + i: len(fast.received) == n, timeout=2.0, what=f"fast chunk {i}")
    assert not fanout.contains(slow)
    assert fanout.contains(fast)
    assert notices == [{"gap": True}]
    slow_gate.set()
    await async_wait_until(lambda: any(f.get("gap") for f in slow.received), timeout=2.0, what="overflow notice")


def test_fanout_closed_loop_prunes_peer_without_raising():
    closed_loop = asyncio.new_event_loop()
    closed_loop.close()
    peer = _FakeAsyncTransport(closed_loop)
    fanout = FanoutTransport(peer)
    assert fanout.write({"seq": 1}) is False
    assert fanout._peers == []


def test_fanout_sync_transport_stays_on_daemon_thread():
    done = threading.Event()
    was_daemon: list[bool] = []

    class _SyncTransport:
        def write(self, obj: dict) -> bool:
            was_daemon.append(threading.current_thread().daemon)
            done.set()
            return True

        def close(self) -> None:
            return None

    fanout = FanoutTransport(_SyncTransport())
    fanout.write({"hello": "sync"})
    assert done.wait(timeout=2.0)
    assert was_daemon == [True]


@pytest.mark.asyncio
async def test_async_drain_cancelled_before_first_step_cleans_up_for_reattach():
    loop = asyncio.get_running_loop()
    peer = _FakeAsyncTransport(loop)
    fanout = FanoutTransport(peer)
    assert fanout.write({"seq": 1}) is True
    # Let call_soon_threadsafe(_spawn_async_drain) run, but cancel the task BEFORE its first step.
    spawned: list[asyncio.Task] = []
    real_create = loop.create_task

    def _spy_create(coro, **kw):
        t = real_create(coro, **kw)
        spawned.append(t)
        t.cancel()
        return t

    loop.create_task = _spy_create  # type: ignore[method-assign]
    try:
        await async_wait_until(lambda: bool(spawned), timeout=2.0, what="drain task creation")
    finally:
        loop.create_task = real_create  # type: ignore[method-assign]
    await async_wait_until(lambda: not fanout.contains(peer), timeout=2.0, what="cancelled peer cleanup")
    fanout.detach(peer)
    fanout.attach(peer)
    assert fanout.write({"seq": 2}) is True
    await async_wait_until(lambda: any(f.get("seq") == 2 for f in peer.received), timeout=2.0,
                           what="reattached peer to drain seq 2")


@pytest.mark.asyncio
async def test_async_drain_yields_to_event_loop_between_batches():
    loop = asyncio.get_running_loop()
    ticks = 0
    stop = False

    def _ticker():
        nonlocal ticks
        ticks += 1
        if not stop:
            loop.call_soon(_ticker)

    class _ImmediateWS:
        def __init__(self) -> None:
            self._loop = loop
            self.batches = 0
            self.received: list[dict] = []
            self.ticks_at_send: list[int] = []

        async def write_many_if_current_async(self, batch, is_current):
            self.batches += 1
            self.ticks_at_send.append(ticks)
            self.received.extend(batch)
            if self.batches < 5:
                # Synchronously refill the mailbox before returning (no await).
                fanout.write({"batch": self.batches + 1})
            return True

    peer = _ImmediateWS()
    fanout = FanoutTransport(peer)
    try:
        loop.call_soon(_ticker)
        assert fanout.write({"batch": 1}) is True
        await async_wait_until(lambda: peer.batches == 5, timeout=2.0, what="5 immediate batches")
    finally:
        stop = True
    assert all(b > a for a, b in zip(peer.ticks_at_send, peer.ticks_at_send[1:])), (
        f"expected a loop tick between every immediate batch, got ticks_at_send={peer.ticks_at_send}"
    )
