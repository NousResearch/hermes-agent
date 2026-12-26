"""One client that stopped reading must not hold up what every other client is sent (#106141).

A sleeping laptop keeps its socket open and drains nothing. Events for all clients were written to each socket
in turn, waiting for it, so the clients after the sleeping one got them ten seconds late.
"""
import asyncio
import json
import threading

import pytest

from tui_gateway import server, ws as ws_mod
from tui_gateway.ws import WSTransport


class _Socket:
    """``send_text`` parks while ``reading`` is clear, as a full kernel buffer does."""

    def __init__(self, reading=True):
        self.reading, self.sent, self.closed_with = asyncio.Event(), [], []
        if reading:
            self.reading.set()

    async def send_text(self, line):
        await self.reading.wait()
        self.sent.append(json.loads(line))

    async def close(self, code=1000):
        self.closed_with.append(code)


def _order(socket):
    return [f["params"]["payload"]["n"] for f in socket.sent]


async def _until(condition):
    async with asyncio.timeout(10):
        while not condition():
            await asyncio.sleep(0)


@pytest.fixture
def clients(monkeypatch):
    def connect(*sockets):
        peers = [WSTransport(s, asyncio.get_running_loop()) for s in sockets]
        monkeypatch.setattr(server, "_live_transports", dict.fromkeys(peers))  # an ordered set: the stalled one first
        return peers
    # A publisher that waits on the stalled socket never returns inside this test.
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 60.0)
    return connect


def test_a_stalled_client_delays_no_other_and_gets_everything_in_order_when_it_wakes(clients):
    async def run():
        asleep, awake = _Socket(reading=False), _Socket()
        sleeper, _ = clients(asleep, awake)

        def publish():
            for n in range(0, 40, 4):
                server._broadcast_global_event("cron.changed", {"n": n})
                server._write_skin_frame(list(server._live_transports), {"n": n + 1})
                sleeper.write({"params": {"type": "message.delta", "payload": {"n": n + 2}}})  # its own streamed text
                server._broadcast_global_event("cron.changed", {"n": n + 3})

        publisher = threading.Thread(target=publish, daemon=True)
        publisher.start()
        await _until(lambda: len(awake.sent) == 30)
        assert _order(awake) == [n for n in range(40) if n % 4 != 2]
        assert asleep.sent == [], "nothing reached the stalled socket yet"
        await _until(lambda: not publisher.is_alive())

        reply = asyncio.create_task(sleeper.write_async({"params": {"payload": {"n": 40}}}))
        asleep.reading.set()
        assert await reply is True
        assert _order(asleep) == list(range(41)), "every event, in order, and the later reply behind them"
        assert asleep.closed_with == []

        server._broadcast_global_event("cron.changed", {"n": 41})  # from the loop thread, then a direct write
        sleeper.write({"params": {"type": "tool.start", "payload": {"n": 42}}})
        await _until(lambda: len(asleep.sent) == 43)
        assert _order(asleep)[-2:] == [41, 42]

    asyncio.run(run())


def test_a_client_too_far_behind_is_closed_to_resync_instead_of_growing_or_skipping(clients, monkeypatch):
    monkeypatch.setattr(ws_mod, "MAX_PENDING_BYTES", 4000)

    async def run():
        asleep, awake = _Socket(reading=False), _Socket()
        sleeper, _ = clients(asleep, awake)
        async with asyncio.timeout(10):
            for n in range(100):
                await asyncio.to_thread(server._broadcast_global_event, "cron.changed", {"n": n, "pad": "x" * 100})
        await _until(lambda: len(awake.sent) == 100 and asleep.closed_with)
        assert sleeper.closed and asleep.closed_with == [1011]
        assert sum(map(len, sleeper._pending_tokens)) <= 4000
        asleep.reading.set()
        await _until(lambda: not sleeper._send_lock.locked())
        assert _order(asleep) in ([], [0]), "nothing after the gap: the client must resync, not skip"

    asyncio.run(run())
