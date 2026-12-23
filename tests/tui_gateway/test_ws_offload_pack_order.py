"""Large WebSocket responses (e.g. session.resume) pack off the event loop in strict wire order."""
from __future__ import annotations

import asyncio
import json
import threading

import pytest


class _FakeWS:
    def __init__(self) -> None:
        self.sent: list[dict] = []

    async def send_text(self, text: str) -> None:
        self.sent.append(json.loads(text))


@pytest.mark.asyncio
async def test_write_async_offloads_large_resume_frame_and_preserves_order(monkeypatch):
    from tui_gateway import ws as ws_mod

    loop = asyncio.get_running_loop()
    loop_thread_id = threading.get_ident()
    fake_ws = _FakeWS()
    transport = ws_mod.WSTransport(fake_ws, loop, peer="test-peer")

    # Buffer a streaming token BEFORE write_async(large) starts.
    tok_type = next(iter(ws_mod.STREAMING_EVENT_TYPES))
    assert transport.write({"jsonrpc": "2.0", "method": "event", "params": {"type": tok_type, "tag": "before"}})

    entered = threading.Event()
    release = threading.Event()
    pack_thread_ids: list[int] = []
    real_pack = ws_mod._pack_ws_frame

    def _gated_pack(obj, peer):
        pack_thread_ids.append(threading.get_ident())
        entered.set()
        assert release.wait(timeout=5.0), "timed out waiting to release off-loop packer"
        return real_pack(obj, peer)

    monkeypatch.setattr(ws_mod, "_pack_ws_frame", _gated_pack)

    large_frame = {
        "jsonrpc": "2.0",
        "id": "resume-1",
        "result": {"session_id": "s1", "messages": [{"role": "user", "content": f"m-{i}"} for i in range(150)]},
    }
    t_large = asyncio.create_task(transport.write_async(large_frame))

    # Wait on the event loop until the worker thread enters _pack_ws_frame (must NOT block the loop).
    deadline = loop.time() + 3.0
    while not entered.is_set():
        assert loop.time() < deadline, "_pack_ws_frame did not run off the event loop"
        await asyncio.sleep(0.002)

    assert pack_thread_ids and pack_thread_ids[0] != loop_thread_id
    # The earlier buffered token must already be flushed ahead of the large frame, and the large frame not yet sent.
    assert [f.get("params", {}).get("tag") for f in fake_ws.sent] == ["before"]

    # Enqueue later frames while large_frame is still packing:
    # 1. A streaming token (must not block on _token_lock).
    assert transport.write({"jsonrpc": "2.0", "method": "event", "params": {"type": tok_type, "tag": "mid-tok"}})
    # 2. A non-streaming frame via write().
    assert transport.write({"jsonrpc": "2.0", "id": "after-1", "result": {"ok": True}})
    # 3. A second write_async() call.
    t_after2 = asyncio.create_task(transport.write_async({"jsonrpc": "2.0", "id": "after-2", "result": {"ok": True}}))

    for _ in range(10):
        await asyncio.sleep(0)
    # None of the later frames may overtake large_frame!
    assert len(fake_ws.sent) == 1

    release.set()
    assert await t_large is True
    assert await t_after2 is True
    # Wait for any queued write() task to drain without sleeping on a fixed timer.
    from tests.waiting import async_wait_until
    await async_wait_until(lambda: len(fake_ws.sent) == 5, timeout=3.0, what="queued ws frames to drain")
    transport.close()

    tags = [f.get("id") or f.get("params", {}).get("tag") for f in fake_ws.sent]
    assert tags == ["before", "resume-1", "mid-tok", "after-1", "after-2"], f"wrong wire order: {tags}"


def test_pack_ws_frame_matches_serialize_frame_and_sanitizes_surrogates():
    from tui_gateway.transport import serialize_frame
    from tui_gateway.ws import _log, _pack_ws_frame, _sanitize_ws_text

    cases = [
        {"jsonrpc": "2.0", "id": 1, "result": {"messages": [{"role": "user", "content": f"ascii {i}"} for i in range(150)]}},
        {"jsonrpc": "2.0", "id": 2, "result": {"messages": [{"role": "assistant", "content": f"utf8 — … 🚀 {i}"} for i in range(150)]}},
        {"jsonrpc": "2.0", "id": 3, "result": {"messages": [{"role": "user", "content": f"bad \ud800 {i}"} for i in range(130)]}},
        {"jsonrpc": "2.0", "id": 4, "result": {"note": "__HERMES_WS_PACK_SLOT_messages__", "messages": [{"content": "__HERMES_WS_PACK_SLOT_messages__"}] * 100}},
        {"jsonrpc": "2.0", "id": 5, "result": {"messages": [{"bad": object()}] * 80}},
        {"jsonrpc": "2.0", "id": 6, "result": {"messages": [{"c": f"m{i}"} for i in range(90)], "display_messages": [{"c": f"d{i}"} for i in range(90)]}},
    ]
    for obj in cases:
        expected = _sanitize_ws_text(serialize_frame(obj, "peer", _log))
        got = _pack_ws_frame(obj, "peer")
        assert got == expected
        # Must always be valid UTF-8.
        got.encode("utf-8")


@pytest.mark.asyncio
async def test_write_async_small_frame_stays_inline(monkeypatch):
    from tui_gateway import ws as ws_mod

    loop = asyncio.get_running_loop()
    fake_ws = _FakeWS()
    transport = ws_mod.WSTransport(fake_ws, loop, peer="test-peer")

    def _forbid_to_thread(*a, **k):
        raise AssertionError("small frame should not hop to a worker thread")

    monkeypatch.setattr(ws_mod.asyncio, "to_thread", _forbid_to_thread)
    assert await transport.write_async({"jsonrpc": "2.0", "id": "small-1", "result": {"messages": [{"content": "hi"}]}})
    assert fake_ws.sent == [{"jsonrpc": "2.0", "id": "small-1", "result": {"messages": [{"content": "hi"}]}}]
    transport.close()


@pytest.mark.asyncio
async def test_write_async_preserves_order_behind_busy_send_lock():
    from tui_gateway import ws as ws_mod

    loop = asyncio.get_running_loop()
    first_started = asyncio.Event()
    release_first = asyncio.Event()

    class _GatedWS(_FakeWS):
        async def send_text(self, text: str) -> None:
            frame = json.loads(text)
            if frame.get("id") == "first":
                first_started.set()
                await release_first.wait()
            self.sent.append(frame)

    fake_ws = _GatedWS()
    transport = ws_mod.WSTransport(fake_ws, loop, peer="test-peer")
    t_first = asyncio.create_task(transport.write_async({"jsonrpc": "2.0", "id": "first", "result": {}}))
    await first_started.wait()

    # While _send_lock is held by "first", buffer a token, then queue a large offloaded reply, then a small reply.
    tok_type = next(iter(ws_mod.STREAMING_EVENT_TYPES))
    assert transport.write({"jsonrpc": "2.0", "method": "event", "params": {"type": tok_type, "tag": "pre"}})
    large = {"jsonrpc": "2.0", "id": "large", "result": {"messages": [{"c": i} for i in range(150)]}}
    t_large = asyncio.create_task(transport.write_async(large))
    await asyncio.sleep(0)  # let t_large drain "pre" and enter _send_lock's FIFO waiter queue
    t_after = asyncio.create_task(transport.write_async({"jsonrpc": "2.0", "id": "after", "result": {}}))
    await asyncio.sleep(0)

    release_first.set()
    await asyncio.gather(t_first, t_large, t_after)
    transport.close()
    tags = [f.get("id") or f.get("params", {}).get("tag") for f in fake_ws.sent]
    assert tags == ["first", "pre", "large", "after"], f"wrong queued wire order: {tags}"
