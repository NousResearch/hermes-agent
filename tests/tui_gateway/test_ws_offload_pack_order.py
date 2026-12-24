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
    from tests.waiting import async_wait_until
    await async_wait_until(entered.is_set, timeout=3.0, what="_pack_ws_frame to run off the event loop")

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
        # Cross-key marker literal inside an earlier list must not be replaced by the later list.
        {"jsonrpc": "2.0", "id": 7, "result": {
            "messages": [{"content": "__HERMES_WS_PACK_SLOT_display_messages__"}] + [{"content": f"m{i}"} for i in range(63)],
            "display_messages": [{"content": f"d{i}"} for i in range(64)],
        }},
        {"jsonrpc": "2.0", "id": 8, "result": {
            "messages": [{"content": "__HERMES_WS_PACK_SLOT_events__"}] + [{"content": f"m{i}"} for i in range(63)],
            "events": [{"type": "x"} for _ in range(64)],
        }},
        # Non-string key in result dict must still match json.dumps via fallback.
        {"jsonrpc": "2.0", "id": 9, "result": {1: "one", "messages": [{"c": i} for i in range(64)]}},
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

    def _forbid_offload(*a, **k):
        raise AssertionError("small frame should not hop to a worker thread")

    monkeypatch.setattr(ws_mod, "_ws_pack_executor", _forbid_offload)
    monkeypatch.setattr(ws_mod.asyncio, "to_thread", _forbid_offload)
    assert await transport.write_async({"jsonrpc": "2.0", "id": "small-1", "result": {"messages": [{"c": i} for i in range(63)]}})
    assert fake_ws.sent == [{"jsonrpc": "2.0", "id": "small-1", "result": {"messages": [{"c": i} for i in range(63)]}}]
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


@pytest.mark.asyncio
async def test_write_async_does_not_deadlock_when_default_executor_is_saturated():
    import concurrent.futures
    from tui_gateway import ws as ws_mod

    loop = asyncio.get_running_loop()
    prev_executor = getattr(loop, "_default_executor", None)
    tiny = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="tiny-default")
    loop.set_default_executor(tiny)
    fake_ws = _FakeWS()
    transport = ws_mod.WSTransport(fake_ws, loop, peer="test-peer")
    worker_started = threading.Event()
    worker_done = threading.Event()

    def _blocking_sync_write():
        worker_started.set()
        transport.write({"jsonrpc": "2.0", "id": "sync-from-default-pool", "result": {"ok": True}})
        worker_done.set()

    try:
        # Hold _send_lock via a gated send, occupy the sole default worker with sync write(), then pack a large frame.
        gate = asyncio.Event()
        entered = asyncio.Event()

        class _GateWS(_FakeWS):
            async def send_text(self, text: str) -> None:
                frame = json.loads(text)
                if frame.get("id") == "hold":
                    entered.set()
                    await gate.wait()
                self.sent.append(frame)

        transport._ws = _GateWS()
        t_hold = asyncio.create_task(transport.write_async({"jsonrpc": "2.0", "id": "hold", "result": {}}))
        await entered.wait()
        large = {"jsonrpc": "2.0", "id": "large-pack", "result": {"messages": [{"c": i} for i in range(64)]}}
        t_large = asyncio.create_task(transport.write_async(large))
        await asyncio.sleep(0)
        fut = loop.run_in_executor(None, _blocking_sync_write)
        from tests.waiting import async_wait_until
        await async_wait_until(worker_started.is_set, timeout=2.0, what="default executor worker to start")
        await async_wait_until(lambda: worker_done.is_set() or len(getattr(transport._send_lock, "_waiters", None) or ()) >= 2,
                               timeout=2.0, what="sync write queued behind send lock")
        gate.set()
        await asyncio.wait_for(asyncio.gather(t_hold, t_large, fut), timeout=3.0)
        ids = [f.get("id") for f in transport._ws.sent]
        assert ids[:2] == ["hold", "large-pack"] and "sync-from-default-pool" in ids
    finally:
        transport.close()
        if prev_executor is not None:
            loop.set_default_executor(prev_executor)
        else:
            loop._default_executor = None  # type: ignore[attr-defined]
        tiny.shutdown(wait=False)


@pytest.mark.asyncio
async def test_write_async_preserves_contextvars_on_pack_executor(tmp_path):
    """Large-frame packing copies ContextVars so serialization errors carry the owning profile home."""
    import contextvars
    import threading
    from hermes_constants import get_hermes_home, set_hermes_home_override
    from tui_gateway import ws as ws_mod

    loop = asyncio.get_running_loop()
    profile_b = tmp_path / "profile-b"
    profile_b.mkdir()
    seen: list[tuple[str, str]] = []
    real_pack = ws_mod._pack_ws_frame

    class _Bad:
        def __repr__(self) -> str:
            return "bad"

    def _spy_pack(obj, peer):
        seen.append((threading.current_thread().name, str(get_hermes_home())))
        return real_pack(obj, peer)

    fake_ws = _FakeWS()
    transport = ws_mod.WSTransport(fake_ws, loop, peer="profile-b-peer")
    orig_pack = ws_mod._pack_ws_frame
    token = set_hermes_home_override(profile_b)
    try:
        ws_mod._pack_ws_frame = _spy_pack
        bad_large = {"jsonrpc": "2.0", "id": "large-bad", "result": {"messages": [{"c": i} for i in range(63)] + [{"bad": _Bad()}]}}
        assert await transport.write_async(bad_large)
        assert len(seen) == 1
        assert seen[0][0].startswith("ws-pack")
        assert seen[0][1] == str(profile_b)
        assert fake_ws.sent[0]["error"]["code"] == -32603
        # A subsequent call from a different context does not leak profile-b onto the reused worker thread.
        other_ctx = contextvars.copy_context()
        profile_c = tmp_path / "profile-c"
        profile_c.mkdir()

        async def _send_c():
            set_hermes_home_override(profile_c)
            return await transport.write_async({"jsonrpc": "2.0", "id": "large-c", "result": {"messages": [{"c": i} for i in range(64)]}})

        assert await asyncio.create_task(_send_c(), context=other_ctx)
        assert seen[1][1] == str(profile_c)
    finally:
        ws_mod._pack_ws_frame = orig_pack
        transport.close()
        from hermes_constants import reset_hermes_home_override
        reset_hermes_home_override(token)
