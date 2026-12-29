"""Shared-session routing and backpressure, exercised through real OS pipes."""
import asyncio
import json
import os
import queue
import socket
import threading
import time
from contextlib import ExitStack, suppress

import pytest

from tests.waiting import wait_until
from tui_gateway import server
from tui_gateway.transport import FanoutTransport, StdioTransport
from tui_gateway.ws import WSTransport


@pytest.fixture(autouse=True)
def _small_backlog(monkeypatch):
    """Overflow after 256 frames, not 16384: every overflow test paces one frame per receipt."""
    monkeypatch.setattr(FanoutTransport, "_MAX_PENDING_FRAMES", 256)


class RecordingTransport:
    """In-process Transport: optional write gate lets one peer overflow without a kernel pipe."""

    def __init__(self, *, delay=0.0):
        self.frames, self.closed, self.write_delay = [], False, delay
        self._released = threading.Event()

    def write(self, obj):
        if self.write_delay:
            self._released.wait(timeout=self.write_delay)
        self.frames.append(obj)
        return True

    def close(self):
        self.closed = True
        self._released.set()

    def release(self):
        self._released.set()


def _await_frame_count(transport, count, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if len(transport.frames) >= count:
            return
        time.sleep(0.001)
    raise AssertionError(f"expected {count} frames, got {len(transport.frames)}")


def _overflow_slow_peer(fan, healthy, slow):
    """Emit non-streaming frames (a WS peer blocks on each) until the slow mailbox overflows. Its writer
    takes all that is queued as one batch before it blocks, so up to two mailboxes full can go in."""
    for n in range(2 * FanoutTransport._MAX_PENDING_FRAMES + 2):
        frame = {"params": {"type": "tool.progress", "n": n}}
        assert fan.write(frame)
        _await_frame_count(healthy, n + 1)
        if not fan.contains(slow):
            return n
    raise AssertionError("slow peer never overflowed")


class PipeClient:
    def __init__(self, stack, *, reading=True):
        read_fd, write_fd = os.pipe()
        self.reader = stack.enter_context(os.fdopen(read_fd, "r", encoding="utf-8"))
        self.writer = os.fdopen(write_fd, "w", encoding="utf-8")
        stack.callback(self._cleanup)
        self.transport = StdioTransport(lambda: self.writer, threading.Lock())
        self._closed = False
        self.writes = 0
        self.frames = queue.Queue()
        if reading:
            self.thread = threading.Thread(target=self._read, daemon=True)
            self.thread.start()

    def _cleanup(self):
        with suppress(BrokenPipeError):
            self.writer.close()
        if hasattr(self, "thread"):
            self.thread.join(timeout=5)
            assert not self.thread.is_alive()

    def _read(self):
        for line in self.reader:
            self.frames.put(json.loads(line))

    def write(self, obj):
        self.writes += 1
        return self.transport.write(obj)

    def close(self):
        self._closed = True

    def receive(self):
        return self.frames.get(timeout=5)


class _SocketWS:
    """ASGI-ws stand-in: send goes to the socketpair (or never completes when client is None);
    close records its code."""
    def __init__(self, client=None):
        self.client, self.close_codes = client, []

    async def send_text(self, payload):
        if self.client is None:
            await asyncio.Event().wait()
        await self.client.send_text(payload)

    async def close(self, code=1000):
        self.close_codes.append(code)


class SocketClient(WSTransport):
    """Real WSTransport with its ASGI send backed by a kernel socketpair."""
    def __init__(self, stack, *, reading=True):
        self.reader, self.writer = socket.socketpair()
        self.writer.setblocking(False)
        loop = asyncio.new_event_loop()
        super().__init__(_SocketWS(self), loop)
        self.writes = 0
        self.loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
        self.loop_thread.start()
        self.frames = queue.Queue()
        self.read_thread = None
        if reading:
            self.read_thread = threading.Thread(target=self._read, daemon=True)
            self.read_thread.start()
        stack.callback(self._cleanup)

    async def send_text(self, payload):
        self.writes += 1
        await self._loop.sock_sendall(self.writer, (payload + "\n").encode())

    def _read(self):
        with self.reader.makefile("r", encoding="utf-8") as stream:
            for line in stream:
                self.frames.put(json.loads(line))

    def receive(self):
        return self.frames.get(timeout=5)

    def _cleanup(self):
        async def cancel_sends():
            self.close()
            tasks = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        asyncio.run_coroutine_threadsafe(cancel_sends(), self._loop).result(timeout=5)
        self.writer.close()
        if self.read_thread:
            self.read_thread.join(timeout=5)
            assert not self.read_thread.is_alive()
        self.reader.close()
        self._loop.call_soon_threadsafe(self._loop.stop)
        self.loop_thread.join(timeout=5)
        self._loop.close()


def _session(transport):
    return dict(transport=transport, agent=None, session_key="fanout-invariant",
                history=[], history_lock=threading.Lock(), history_version=0,
                running=False, attached_images=[])


@pytest.mark.parametrize("attachment", ["direct", "flattened"])
def test_membership_preserves_terminal_delivery_and_revokes_departed_peers(monkeypatch, attachment):
    with ExitStack() as stack:
        a, b, stranger = [PipeClient(stack) for _ in range(3)]
        session = _session(a)
        monkeypatch.setitem(server._sessions, "fanout-invariant", session)
        newcomer = b if attachment == "direct" else FanoutTransport(a, b)
        assert server._attach_session_transport(session, newcomer)
        assert server._attach_session_transport(session, b)
        for kind in ("message.delta", "reasoning.delta", "message.complete"):
            server._emit(kind, "fanout-invariant", {"text": "α"})
            first, second = a.receive(), b.receive()
            assert first == second
            assert first["params"]["type"] == kind
        for client, allowed in ((a, True), (b, True), (stranger, False)):
            token = server.bind_transport(client)
            try:
                assert (server._current_session_steer_authority("fanout-invariant")[0] is client) == allowed
            finally:
                server.reset_transport(token)
        # RPC replies stay on their request transport, never the subscriber set.
        token = server.bind_transport(a)
        try:
            assert server.write_json({"jsonrpc": "2.0", "id": "private", "result": "owner only"})
        finally:
            server.reset_transport(token)
        assert a.receive()["id"] == "private"
        assert b.frames.empty()
        session["viewers"] = {b: object(), stranger: object()}
        assert server._detach_session_transport(session, b)
        assert not session["viewers"]
        assert not server._session_transport_contains(session, b)
        server._emit("message.complete", "fanout-invariant", {"text": "only A"})
        assert a.receive()["params"]["payload"]["text"] == "only A"
        assert b.frames.empty()
        assert server._attach_session_transport(session, b)
        server._emit("message.complete", "fanout-invariant", {"text": "reattached"})
        assert a.receive() == b.receive()
        b.close()
        # A stale queued envelope must not restore a dead peer's authority.
        assert not server._attach_session_transport(session, b)
        assert not server._session_transport_contains(session, b)
        assert not server._attach_session_transport(session, server._stdio_transport)
        assert server._close_sessions_for_transport(b) == (0, 0)
        assert server._close_sessions_for_transport(a) == (0, 1)
        assert session["transport"] is server._detached_ws_transport


@pytest.mark.platforms("linux")
@pytest.mark.parametrize("client_type", [PipeClient, SocketClient])
@pytest.mark.parametrize("slow_first", [True, False])
@pytest.mark.parametrize("on_loop", [True, False])
def test_backpressure_never_blocks_later_frames_or_other_subscribers(slow_first, on_loop, client_type, monkeypatch):
    monkeypatch.setattr("tui_gateway.ws._WS_WRITE_TIMEOUT_S", 0.01)
    monkeypatch.setattr("tui_gateway.ws._TOKEN_COALESCE_S", 0)
    with ExitStack() as stack:
        healthy, slow = client_type(stack), client_type(stack, reading=False)
        # Fill the actual kernel pipe, not a fake wait in a transport.write().
        fd = slow.writer.fileno()
        os.set_blocking(fd, False)
        try:
            while True:
                os.write(fd, b"x" * 4096)
        except BlockingIOError:
            pass
        finally:
            os.set_blocking(fd, client_type is PipeClient)
        fan = FanoutTransport(*((slow, healthy) if slow_first else (healthy, slow)))
        returned = threading.Event()
        errors = []

        def emit():
            try:
                for kind in ("message.start", "message.delta", "message.complete"):
                    assert fan.write({"params": {"type": kind}})
            except BaseException as exc:
                errors.append(exc)
            finally:
                returned.set()

        async def loop_emit():
            emit()

        worker = threading.Thread(target=(lambda: asyncio.run(loop_emit())) if on_loop else emit, daemon=True)
        worker.start()
        try:
            assert returned.wait(3), "slow subscriber blocked the emitting turn"
            assert not errors
            assert [healthy.receive()["params"]["type"] for _ in range(3)] == [
                "message.start", "message.delta", "message.complete"]
            # The slow peer's writer takes all that is queued as one batch: let it block on that batch
            # first, or a late start takes most of the backlog the loop below is meant to fill.
            wait_until(lambda: slow.writes == 1, what="the slow subscriber's writer to block")
            # Exhaust only the slow peer's bounded backlog; pace the healthy
            # reader by receipts so scheduler latency cannot make it overflow.
            for n in range(FanoutTransport._MAX_PENDING_FRAMES + 64):
                frame = {"params": {"type": "message.delta", "n": n}}
                assert fan.write(frame)
                assert healthy.receive() == frame
                if not fan.contains(slow):
                    break
            assert not fan.contains(slow), "slow backlog grew without bound"
            for _ in range(16):
                assert fan.attach(slow)
                assert fan.write({"reattach": True})
                assert healthy.receive() == {"reattach": True}
                fan.detach(slow)
            assert slow.writes == 1, "reattach spawned more writers behind blocked I/O"
            assert fan.contains(healthy)
            assert fan.write({"params": {"type": "message.complete"}})
            assert healthy.receive()["params"]["type"] == "message.complete"
        finally:
            # Closing the real reader releases any blocked writer even on RED.
            slow.reader.close()
            worker.join(timeout=15)
            fan.close()
        assert not worker.is_alive()
        assert not fan.write({"after": "close"})


def test_overflow_closes_only_the_slow_peer_and_healthy_keeps_streaming():
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    stalled_ws = _SocketWS()  # send_text never completes: the real slow WS peer
    slow = WSTransport(stalled_ws, loop, peer="slow")
    healthy = RecordingTransport()
    fan = FanoutTransport(healthy, slow)
    try:
        last_n = _overflow_slow_peer(fan, healthy, slow)
        deadline = time.monotonic() + 2.0
        while not stalled_ws.close_codes and time.monotonic() < deadline:
            time.sleep(0.001)
        assert stalled_ws.close_codes == [1011]  # the overflow itself aborted the socket
        slow.abort()  # a second overflow signal must not schedule a second socket close
        time.sleep(0.05)
        assert stalled_ws.close_codes == [1011]
        assert slow.closed is True
        assert healthy.closed is False
        assert fan.contains(healthy)
        after = {"params": {"type": "message.complete", "n": last_n + 1}}
        assert fan.write(after)
        _await_frame_count(healthy, last_n + 2)
        assert healthy.frames[-1] == after
    finally:
        fan.close()
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2)
        loop.close()


def test_overflow_and_send_deadline_close_the_socket_once():
    """abort() (fanout overflow) and the send-deadline path both reach for a 1011 close; under load both
    fire. The peer must get exactly one close frame — proven by holding the first close open so the
    second call genuinely overlaps it, which fails if the one-shot latch is set after the close await."""
    loop = asyncio.new_event_loop()
    loop_thread = threading.Thread(target=loop.run_forever, daemon=True)
    loop_thread.start()
    entered = threading.Event()
    release = asyncio.Event()
    state = {"enter_count": 0}

    class _SlowCloseWS:
        def __init__(self):
            self.close_codes = []

        async def send_text(self, payload):
            await asyncio.Event().wait()

        async def close(self, code=1000):
            state["enter_count"] += 1
            self.close_codes.append(code)
            entered.set()
            await release.wait()  # hold the first close open so the second call overlaps it

    ws = _SlowCloseWS()
    t = WSTransport(ws, loop, peer="slow")
    try:
        f1 = asyncio.run_coroutine_threadsafe(t._close_socket(1011, "send deadline"), loop)
        assert entered.wait(2)  # the first close is now inside the fake, holding
        f2 = asyncio.run_coroutine_threadsafe(t._close_socket(1011, "fanout overflow"), loop)
        f2.result(2)  # the second scheduler returns at once — latched out, never entering close
        assert state["enter_count"] == 1
        loop.call_soon_threadsafe(release.set)
        f1.result(2)
        assert ws.close_codes == [1011]
    finally:
        loop.call_soon_threadsafe(loop.stop)
        loop_thread.join(timeout=2)
        loop.close()


def test_fanout_close_and_detach_leave_peer_sockets_open():
    kept, detached = RecordingTransport(), RecordingTransport()
    fan = FanoutTransport(kept, detached)
    assert fan.detach(detached)
    fan.close()
    assert kept.closed is False and detached.closed is False
    assert not fan.contains(kept) and not fan.contains(detached)
