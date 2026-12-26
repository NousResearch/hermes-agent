"""Large WebSocket messages are compressed in a worker on listeners that use permessage-deflate.

The compressor's window spans messages: a reordered or half-sent one leaves every later message of that
connection undecodable. So these drive the production listener with a real ``websockets`` client and
hold the worker where it matters.
"""
import asyncio
import random
import threading

import pytest
from fastapi import WebSocket
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from hermes_cli import web_server_keepalive
from hermes_cli.web_server_keepalive import WS_DEFLATE_OFFLOAD_BYTES
from tests.tui_gateway.test_ws_long_reply import _listener
from tests.waiting import async_wait_until

LARGE = "".join(random.Random(4).choices("abcdefgh é🚀", k=WS_DEFLATE_OFFLOAD_BYTES * 3))


@pytest.fixture
def held(monkeypatch):
    """A compression worker that starts each job and waits for ``release`` before doing it."""
    pool, started, release = web_server_keepalive._deflate_pool, threading.Event(), threading.Event()

    class Held:
        def submit(self, job, *args):
            def run():
                started.set()
                assert release.wait(10)
                return job(*args)
            return pool.submit(run)

    monkeypatch.setattr(web_server_keepalive, "_deflate_pool", Held())
    yield started, release
    release.set()


@pytest.mark.asyncio
async def test_messages_of_every_size_arrive_intact_and_in_order():
    rng = random.Random(2)
    sizes = [10, WS_DEFLATE_OFFLOAD_BYTES - 1, WS_DEFLATE_OFFLOAD_BYTES, 5, len(LARGE), 1, 1, len(LARGE), 0, 40]
    messages = [LARGE[:size] for size in sizes] + [LARGE[: rng.choice(sizes)].encode() for _ in range(20)]

    async def endpoint(ws: WebSocket):
        await ws.accept()
        # All at once: call order is wire order, whichever of them go through the worker.
        await asyncio.gather(*(ws.send_text(m) if isinstance(m, str) else ws.send_bytes(m) for m in messages))
        await ws.receive_text()

    async with _listener(endpoint, compressed=True) as url:
        async with connect(url, proxy=None, max_size=None) as client:
            assert client.protocol.extensions
            assert [await asyncio.wait_for(client.recv(), 20) for _ in messages] == messages
            await client.send("done")


@pytest.mark.asyncio
async def test_the_loop_answers_pings_while_a_message_compresses_and_a_tiny_one_waits_behind_it(held):
    started, release = held
    queued = asyncio.Event()

    async def endpoint(ws: WebSocket):
        await ws.accept()
        large = asyncio.create_task(ws.send_text(LARGE))
        await async_wait_until(started.is_set)
        tiny = asyncio.create_task(ws.send_text("tiny"))
        await asyncio.sleep(0)  # it runs until it has to wait: unordered, it would be on the wire now
        queued.set()
        await asyncio.gather(large, tiny)
        await ws.receive_text()

    async with _listener(endpoint, compressed=True) as url:
        async with connect(url, proxy=None, max_size=None) as client:
            await asyncio.wait_for(queued.wait(), 10)
            await asyncio.wait_for(await client.ping(), 5)
            release.set()
            assert [await client.recv(), await client.recv()] == [LARGE, "tiny"]
            await client.send("done")


@pytest.mark.asyncio
@pytest.mark.parametrize("text, offloaded", [
    ("a" * (WS_DEFLATE_OFFLOAD_BYTES - 1), False), ("é" * (WS_DEFLATE_OFFLOAD_BYTES // 2 - 1), False),
    ("a" * WS_DEFLATE_OFFLOAD_BYTES, True), ("界" * 12000, True), ("🚀" * (WS_DEFLATE_OFFLOAD_BYTES // 4), True),
], ids=["ascii-below", "two-byte-below", "ascii-at", "three-byte-above", "four-byte-at"])
async def test_the_worker_cutoff_counts_utf8_bytes_not_characters(held, text, offloaded):
    started, release = held
    release.set()

    async def endpoint(ws: WebSocket):
        await ws.accept()
        await ws.send_text(text)
        await ws.receive_text()

    async with _listener(endpoint, compressed=True) as url:
        async with connect(url, proxy=None, max_size=None) as client:
            assert await asyncio.wait_for(client.recv(), 20) == text
            assert started.is_set() is offloaded
            await client.send("done")


@pytest.mark.asyncio
@pytest.mark.parametrize("text", [
    "a" * (WS_DEFLATE_OFFLOAD_BYTES - 1), "é" * (WS_DEFLATE_OFFLOAD_BYTES // 2 - 1),
    "界" * (WS_DEFLATE_OFFLOAD_BYTES // 3), "界" * 12000,
], ids=["ascii-below", "two-byte-below", "three-byte-below", "three-byte-above"])
async def test_a_text_message_is_encoded_once(text):
    encodes = []

    class Counted(str):
        def encode(self, *args, **kwargs):
            encodes.append(len(self))
            return super().encode(*args, **kwargs)

    async def endpoint(ws: WebSocket):
        await ws.accept()
        message = {"type": "websocket.send", "text": Counted(text)}
        await ws.send(message)
        assert message == {"type": "websocket.send", "text": text}  # the caller's own dict is left alone
        await ws.receive_text()

    async with _listener(endpoint, compressed=True) as url:
        async with connect(url, proxy=None, max_size=None) as client:
            assert await asyncio.wait_for(client.recv(), 20) == text
            assert encodes == [len(text)]
            await client.send("done")


@pytest.mark.asyncio
async def test_a_sender_cancelled_mid_compression_leaves_the_stream_decodable(held):
    started, release = held

    async def endpoint(ws: WebSocket):
        await ws.accept()
        sender = asyncio.create_task(ws.send_text(LARGE))
        await async_wait_until(started.is_set)
        sender.cancel()
        with pytest.raises(asyncio.CancelledError):
            await sender
        release.set()
        await ws.send_text(LARGE[:300])  # refers back into the window the cancelled message filled
        await ws.receive_text()

    async with _listener(endpoint, compressed=True) as url:
        async with connect(url, proxy=None, max_size=None) as client:
            assert [await asyncio.wait_for(client.recv(), 20) for _ in range(2)] == [LARGE, LARGE[:300]]
            await client.send("done")


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["client", "app"])
async def test_a_connection_closed_mid_compression_ends_cleanly(held, who):
    started, release = held
    outcome = asyncio.get_running_loop().create_future()

    async def endpoint(ws: WebSocket):
        await ws.accept()
        sender = asyncio.create_task(ws.send_text(LARGE))
        await async_wait_until(started.is_set)
        if who == "app":
            closing = asyncio.create_task(ws.close(code=1011))
            await asyncio.sleep(0)
            release.set()
            await closing
        else:
            while (await ws.receive())["type"] != "websocket.disconnect":
                pass
            release.set()
        outcome.set_result((await asyncio.gather(sender, return_exceptions=True))[0])

    async with _listener(endpoint, compressed=True) as url:
        client = await connect(url, proxy=None, max_size=None)
        await async_wait_until(started.is_set)
        if who == "client":
            await client.close()
            assert type(await asyncio.wait_for(outcome, 10)).__name__ in ("WebSocketDisconnect", "ClientDisconnected")
        else:  # the close waits its turn: the message sent before it still arrives
            assert await asyncio.wait_for(client.recv(), 10) == LARGE
            with pytest.raises(ConnectionClosed) as closed:
                await client.recv()
            assert closed.value.rcvd.code == 1011
            assert await asyncio.wait_for(outcome, 10) is None
            await client.close()
