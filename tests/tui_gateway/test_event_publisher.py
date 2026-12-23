"""Loopback keepalive, proxy bypass, and dead-socket cleanup for WsPublisherTransport."""
from __future__ import annotations

import asyncio
import json
import queue
import threading

import pytest
from websockets.asyncio.client import connect as async_ws_connect
from websockets.asyncio.server import serve
from websockets.sync.client import connect as sync_ws_connect

from tests.waiting import wait_until
from tui_gateway import event_publisher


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
