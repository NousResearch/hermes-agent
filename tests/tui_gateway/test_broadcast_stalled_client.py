"""One client that stopped reading must not hold up what every other client is sent (#106141).

A sleeping laptop keeps its socket open and drains nothing. Events for all clients were written to each socket
in turn, waiting for it, so the clients after the sleeping one got them ten seconds late.
"""
import asyncio
import itertools
import json
import random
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
        assert sleeper._posted_bytes <= 4000
        asleep.reading.set()
        await _until(lambda: len(asyncio.all_tasks()) == 1)  # nothing is sending any more
        assert _order(asleep) in ([], [0]), "nothing after the gap: the client must resync, not skip"

    asyncio.run(run())


class _Producers:
    """Every way the gateway hands one client a frame, stamped when the call began and when it was handed over."""

    def __init__(self, transport):
        self.transport, self.clock, self.began, self.handed = transport, itertools.count(), {}, {}
        self.numbers, self.pending = itertools.count(), []

    def frame(self, kind="cron.changed"):
        n = next(self.numbers)
        self.began[n] = next(self.clock)
        return n, {"params": {"type": kind, "payload": {"n": n}}}

    def call(self, method, kind="cron.changed"):
        n, frame = self.frame(kind)
        assert method(frame)
        self.handed[n] = next(self.clock)

    async def awaited(self, count):
        frames = [self.frame() for _ in range(count)]
        assert await self.transport.write_many_if_current_async([f for _n, f in frames], lambda: True)
        for n, _frame in frames:
            self.handed.setdefault(n, next(self.clock))

    def thread(self, target, *args, join=True):
        worker = threading.Thread(target=target, args=args, daemon=True)
        worker.start()
        if join:  # holds the loop too: whatever this scheduled has not started when the next step runs
            worker.join()
        else:
            self.pending.append(worker)

    async def step(self, rng, reading):
        t = self.transport
        kind = rng.choice(["post", "post", "loop post", "token", "loop write", "worker write", "reply", "flood"])
        if kind == "post":
            self.thread(self.call, t.post)
        elif kind == "token":
            self.thread(self.call, t.write, "message.delta")
        elif kind == "worker write":  # returns only once sent
            self.thread(self.call, t.write, join=False)
        elif kind == "flood":  # races the loop and every other thread
            self.thread(lambda: [self.call(t.post) for _ in range(10)], join=False)
        elif kind == "reply" and reading:
            await self.awaited(rng.randint(1, 3))
        elif kind == "reply":
            self.pending.append(asyncio.create_task(self.awaited(rng.randint(1, 3))))
        else:
            self.call(t.post if kind == "loop post" else t.write)


def test_a_client_gets_its_frames_in_the_order_the_gateway_produced_them(monkeypatch):
    """Whatever thread produced them and whatever send has not started yet: a frame handed over before another
    was begun arrives before it, once, on a socket that stalls and recovers."""
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 60.0)

    async def run(seed):
        rng, socket = random.Random(seed), _Socket()
        made = _Producers(WSTransport(socket, asyncio.get_running_loop()))
        for _ in range(40):
            if rng.random() < 0.15:
                (socket.reading.clear if socket.reading.is_set() else socket.reading.set)()
            await made.step(rng, socket.reading.is_set())
            for _ in range(rng.choice([0, 0, 1, 3])):
                await asyncio.sleep(0)
        socket.reading.set()
        await _until(lambda: all(p.done() if isinstance(p, asyncio.Task) else not p.is_alive() for p in made.pending))
        await _until(lambda: len(socket.sent) >= len(made.began))
        arrived = _order(socket)
        assert sorted(arrived) == sorted(made.began), "each frame once"
        latest_begun = -1
        for n in arrived:  # nothing that arrived earlier may have begun after this one was handed over
            assert latest_begun < made.handed[n], f"seed {seed}: frame {n} was overtaken in {arrived}"
            latest_begun = max(latest_begun, made.began[n])

    for seed in range(60):
        asyncio.run(run(seed))
