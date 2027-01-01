"""Loopback keepalive, proxy bypass, and dead-socket cleanup for WsPublisherTransport."""
from __future__ import annotations

import asyncio
import json
import queue
import threading
import time

import pytest
from websockets.asyncio.client import connect as async_ws_connect
from websockets.asyncio.server import serve
from websockets.sync.client import connect as sync_ws_connect

from tests.waiting import wait_until
from tui_gateway import event_publisher
from tui_gateway.transport import TeeTransport


class _StalledSocket:
    """Socket whose ``send`` blocks until the test releases it (always released by the test)."""

    def __init__(self) -> None:
        self.send_started = threading.Event()
        self.release = threading.Event()
        self.closed = threading.Event()

    def send(self, _data: str) -> None:
        self.send_started.set()
        self.release.wait(30)

    def close(self) -> None:
        self.closed.set()


class _NoopTransport:
    def write(self, _obj: dict) -> bool:
        return True

    def close(self) -> None:
        pass


def _stalled_publisher(monkeypatch) -> tuple[event_publisher.WsPublisherTransport, _StalledSocket]:
    sock = _StalledSocket()
    monkeypatch.setattr(event_publisher, "ws_connect", lambda *_a, **_k: sock)
    publisher = event_publisher.WsPublisherTransport("ws://127.0.0.1:9119/api/pub")
    assert publisher.write({"event": "x"}) is True
    assert sock.send_started.wait(5), "fake send never started"
    return publisher, sock


@pytest.mark.parametrize(
    ("url", "expect_local"),
    [
        ("ws://127.0.0.1:9119/api/pub?channel=c", True),
        ("ws://localhost:9119/api/pub?channel=c", True),
        ("ws://LOCALHOST.:9119/api/pub?channel=c", True),
        ("ws://[::1]:9119/api/pub?channel=c", True),
        ("wss://dashboard.example.com/api/pub?channel=c", False),
        ("ws://192.168.1.20:9119/api/pub?channel=c", False),
    ],
)
def test_sidecar_disables_keepalive_and_proxy_only_on_loopback(monkeypatch, url, expect_local):
    captured: dict[str, object] = {}

    def fake_connect(target_url, **kwargs):
        captured["url"] = target_url
        captured.update(kwargs)
        raise OSError("fixture does not dial")

    monkeypatch.setattr(event_publisher, "ws_connect", fake_connect)
    transport = event_publisher.WsPublisherTransport(url, connect_timeout=1.5)
    assert transport._dead is True
    assert captured["open_timeout"] == 1.5
    assert captured["max_size"] is None
    if expect_local:
        assert captured["ping_interval"] is None
        assert captured["ping_timeout"] is None
        assert captured["proxy"] is None
    else:
        assert "ping_interval" not in captured
        assert "ping_timeout" not in captured
        assert "proxy" not in captured


@pytest.mark.asyncio
async def test_loopback_sidecar_survives_stalled_dashboard_event_loop(monkeypatch):
    """A stalled local dashboard loop must not drop the sidecar publisher with 1011."""
    ready: queue.Queue = queue.Queue()
    entered = threading.Event()
    release = threading.Event()
    received: list[dict] = []
    got_second = threading.Event()

    async def peer(ws):
        async for raw in ws:
            msg = json.loads(raw)
            received.append(msg)
            if msg.get("kind") == "stall":
                entered.set()
                if not release.wait(10):
                    raise AssertionError("test did not release stalled dashboard loop")
            elif msg.get("kind") == "after":
                got_second.set()

    async def server_main():
        async with serve(peer, "127.0.0.1", 0, ping_interval=None) as server:
            stopped = asyncio.Event()
            ready.put((next(iter(server.sockets)).getsockname()[1], asyncio.get_running_loop(), stopped))
            await stopped.wait()

    worker = threading.Thread(target=lambda: asyncio.run(server_main()), name="sidecar-stall-server")
    worker.start()
    port, loop, stopped = await asyncio.to_thread(ready.get, True, 10)

    def accelerated_sync_connect(*args, **kwargs):
        kwargs.setdefault("ping_interval", 0.05)
        kwargs.setdefault("ping_timeout", 0.05)
        kwargs.setdefault("close_timeout", 0.05)
        return sync_ws_connect(*args, **kwargs)

    monkeypatch.setattr(event_publisher, "ws_connect", accelerated_sync_connect)
    transport = None
    try:
        transport = event_publisher.WsPublisherTransport(f"ws://127.0.0.1:{port}/api/pub")
        async with async_ws_connect(
            f"ws://127.0.0.1:{port}/api/pub",
            proxy=None,
            ping_interval=0.05,
            ping_timeout=0.05,
            close_timeout=0.05,
        ) as control:
            assert transport.write({"kind": "stall"}) is True
            assert await asyncio.to_thread(entered.wait, 5)
            await asyncio.wait_for(control.wait_closed(), 5)
            assert control.protocol.close_sent.reason == "keepalive ping timeout"
            release.set()
            assert transport.write({"kind": "after"}) is True
            assert await asyncio.to_thread(got_second.wait, 5)
            assert transport._dead is False
            assert received == [{"kind": "stall"}, {"kind": "after"}]
    finally:
        release.set()
        if transport is not None:
            transport.close()
        loop.call_soon_threadsafe(stopped.set)
        await asyncio.to_thread(worker.join, 10)
        assert not worker.is_alive()


def _close_within(close, budget: float = 10.0) -> float:
    """Run ``close`` on a thread and return how long it took; fail if it outlives ``budget``."""
    closer = threading.Thread(target=close, name="test-close", daemon=True)
    started = time.monotonic()
    closer.start()
    closer.join(budget)
    assert not closer.is_alive(), "close() blocked on a stalled secondary send"
    return time.monotonic() - started


def test_close_returns_while_stalled_send_holds_the_publisher_lock(monkeypatch):
    """A wedged send must not extend close() past the join grace, and must stay idempotent."""
    publisher, sock = _stalled_publisher(monkeypatch)
    try:
        # The 3 s sentinel grace plus scheduling slack; an unbounded lock wait never comes back.
        assert _close_within(publisher.close) < 6
        assert sock.closed.is_set() is False, "socket close raced the in-flight send"
        assert publisher.write({"event": "y"}) is False
        assert _close_within(publisher.close) < 2  # a second close is a no-op, not a new join
    finally:
        sock.release.set()
    wait_until(sock.closed.is_set, timeout=10, what="socket closed once the stalled send returned")
    assert publisher._ws is None


def test_tee_close_returns_while_secondary_send_is_stalled(monkeypatch):
    """TeeTransport.close() waits on the publisher; a stalled secondary send must not hang it."""
    publisher, sock = _stalled_publisher(monkeypatch)
    tee = TeeTransport(_NoopTransport(), publisher)
    try:
        assert _close_within(tee.close) < 6
        assert sock.send_started.is_set()
        assert publisher.write({"event": "y"}) is False
    finally:
        sock.release.set()
    wait_until(sock.closed.is_set, timeout=10, what="secondary socket closed after teardown")


def test_full_queue_drops_the_stop_sentinel_without_leaking_worker_or_socket(monkeypatch):
    """A stalled send fills the queue, so close() cannot enqueue _DRAIN_STOP; the drain must still
    flush and exit instead of blocking on an empty queue with the socket open."""
    publisher, sock = _stalled_publisher(monkeypatch)
    worker = publisher._worker
    assert worker is not None
    try:
        while publisher.write({"pad": True}):
            pass
        assert _close_within(publisher.close) < 6
        assert worker.is_alive(), "the worker was no longer inside the stalled send"
        assert sock.closed.is_set() is False
    finally:
        sock.release.set()
    wait_until(lambda: not worker.is_alive(), timeout=10, what="drain worker exiting")
    wait_until(sock.closed.is_set, timeout=10, what="socket closed after the queue drained")


def test_write_failure_closes_dead_socket_and_stops_worker(monkeypatch):
    """A send error must close the underlying socket and exit the drain thread cleanly."""
    closed = threading.Event()
    close_calls = 0

    class BrokenSocket:
        def send(self, _data: str) -> None:
            raise OSError("broken pipe")

        def close(self) -> None:
            nonlocal close_calls
            close_calls += 1
            closed.set()

    monkeypatch.setattr(event_publisher, "ws_connect", lambda *_a, **_k: BrokenSocket())
    transport = event_publisher.WsPublisherTransport("ws://127.0.0.1:9119/api/pub")
    try:
        assert transport.write({"event": "x"}) is True
        assert closed.wait(5), "failed socket was not closed on write error"
        assert transport._worker is not None
        wait_until(lambda: not transport._worker.is_alive(), timeout=5, what="drain worker exiting")
        assert transport._dead is True
        assert close_calls == 1
        assert transport.write({"event": "y"}) is False
    finally:
        transport.close()
