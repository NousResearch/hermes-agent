"""Phase 5 §5.3 — going-idle / buffered-flip primitive (gateway side).

Exercises the WebSocketRelayTransport's going_idle/ack handshake, the
buffered-inbound ack (a bufferId-carrying inbound is acked after the handler
runs), the NET-NEW reconnect loop (re-dial + re-handshake after an unexpected
close), and the RelayAdapter emitting going_idle from its existing drain
(disconnect) transition. All against a real in-process websockets server.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import pytest_asyncio

from gateway.relay import ws_transport
from gateway.relay.ws_transport import WebSocketRelayTransport, WEBSOCKETS_AVAILABLE
from tests.waiting import async_wait_until

pytestmark = pytest.mark.skipif(not WEBSOCKETS_AVAILABLE, reason="websockets not installed")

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


class _IdleAwareServer:
    """Connector stub: descriptor on hello, acks going_idle, records inbound_acks,
    and can push buffered inbound frames (with bufferId) after handshake."""

    def __init__(self):
        self.received: list[dict] = []
        self.inbound_acks: list[str] = []
        self.inbound_ack_received = asyncio.Event()
        self.going_idle_count = 0
        self._server = None
        self.url = ""
        # Frames to push right after each handshake (e.g. buffered backlog replay).
        self._to_push: list[dict] = []
        self.connections = 0

    async def start(self):
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        sock = next(iter(self._server.sockets))
        self.url = f"ws://127.0.0.1:{sock.getsockname()[1]}"

    async def stop(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, ws):
        self.connections += 1
        try:
            async for raw in ws:
                for line in str(raw).split("\n"):
                    if not line.strip():
                        continue
                    frame = json.loads(line)
                    self.received.append(frame)
                    await self._on_frame(ws, frame)
        except Exception:
            pass

    async def _on_frame(self, ws, frame):
        ftype = frame.get("type")
        if ftype == "hello":
            await ws.send(json.dumps({"type": "descriptor", "descriptor": DESCRIPTOR}) + "\n")
            for f in self._to_push:
                await ws.send(json.dumps(f) + "\n")
        elif ftype == "going_idle":
            self.going_idle_count += 1
            await ws.send(json.dumps({"type": "going_idle_ack"}) + "\n")
        elif ftype == "inbound_ack":
            self.inbound_acks.append(frame.get("bufferId"))
            self.inbound_ack_received.set()


@pytest_asyncio.fixture
async def server():
    srv = _IdleAwareServer()
    await srv.start()
    yield srv
    await srv.stop()


@pytest.mark.asyncio
async def test_buffered_inbound_is_acked_after_handler(server):
    # A buffered delivery (bufferId present) is acked AFTER the handler runs; a
    # live delivery (no bufferId) is not acked.
    server._to_push = [
        {
            "type": "inbound",
            "event": {
                "text": "buffered",
                "message_type": "text",
                "source": {"platform": "discord", "chat_id": "c1", "chat_type": "dm"},
            },
            "bufferId": "buf-42",
        },
        {
            "type": "inbound",
            "event": {
                "text": "live",
                "message_type": "text",
                "source": {"platform": "discord", "chat_id": "c1", "chat_type": "dm"},
            },
        },
    ]
    seen = []

    async def handler(ev):
        seen.append(ev.text)

    t = WebSocketRelayTransport(server.url, "discord", "appShared")
    t.set_inbound_handler(handler)
    await t.connect()
    try:
        await t.handshake()
        await async_wait_until(lambda: "live" in seen and server.inbound_acks, what="live delivery and its ack")
        assert "buffered" in seen and "live" in seen
        # Only the buffered (bufferId) delivery was acked.
        assert server.inbound_acks == ["buf-42"]
    finally:
        await t.disconnect()


@pytest.mark.asyncio
async def test_buffered_passthrough_ack_follows_successful_delivery(server):
    frame = {"type": "passthrough_forward", "bufferId": "pbuf-7",
             "forward": {"platform": "discord", "method": "POST",
                         "path": "/interactions", "bodyB64": ""}}
    server._to_push = [frame]
    received, release = asyncio.Event(), asyncio.Event()

    async def handler(forward, buffer_id):
        assert buffer_id == "pbuf-7"
        received.set()
        await release.wait()

    transport = WebSocketRelayTransport(server.url, "discord", "appShared")
    transport.set_passthrough_handler(handler)
    await transport.connect()
    try:
        await transport.handshake()
        await asyncio.wait_for(received.wait(), 5)
        assert server.inbound_acks == []
        release.set()
        await asyncio.wait_for(server.inbound_ack_received.wait(), 5)
        assert server.inbound_acks == ["pbuf-7"]
    finally:
        release.set()
        await transport.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize(("mode", "acked"), [
    ("live", False), ("unhandled", False), ("failed", False), ("malformed", True)])
async def test_passthrough_ack_follows_adapter_outcome(mode, acked):
    # A failed delivery stays unacknowledged (the connector redelivers it) without ending the
    # reader; a malformed forward is acknowledged, since a replay cannot make it parse.
    import base64
    from unittest.mock import AsyncMock
    from gateway.config import Platform, PlatformConfig
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.admitted_authors import note_delivered
    from gateway.relay.descriptor import CapabilityDescriptor
    from gateway.session import SessionSource

    # An interaction reaches the handler only from an author whose messages this gateway received.
    note_delivered(SessionSource(platform=Platform.DISCORD, chat_id="c1", user_id="u1",
                                 delivered_via_upstream_relay=True))
    transport = WebSocketRelayTransport("ws://unused", "discord", "appShared")
    transport._send_inbound_ack = AsyncMock()
    adapter = RelayAdapter(PlatformConfig(enabled=True), CapabilityDescriptor.from_json(json.dumps(DESCRIPTOR)), transport)
    adapter.handle_message = AsyncMock(side_effect=RuntimeError("delivery failed") if mode == "failed" else None)
    if mode != "unhandled":
        transport.set_passthrough_handler(adapter._on_passthrough)
    body = {"type": 2, "data": {"name": "hello"}, "channel_id": "c1", "user": {"id": "u1"}}
    raw = b"not json" if mode == "malformed" else json.dumps(body).encode()
    frame = {"type": "passthrough_forward", "forward": {"platform": "discord",
             "bodyB64": base64.b64encode(raw).decode()}}
    if mode != "live":
        frame["bufferId"] = "pbuf-7"
    await transport._handle_frame(json.dumps(frame))
    if acked:
        transport._send_inbound_ack.assert_awaited_once_with("pbuf-7")
    else:
        transport._send_inbound_ack.assert_not_awaited()
    if mode in ("live", "failed"):
        adapter.handle_message.assert_awaited_once()
    else:
        adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_reconnect_redials_after_unexpected_close():
    # A server that drops the FIRST connection right after handshake; the
    # transport with reconnect=True re-dials and handshakes again.
    drops = {"n": 0}
    srv = _IdleAwareServer()

    async def handle(ws):
        srv.connections += 1
        async for raw in ws:
            for line in str(raw).split("\n"):
                if not line.strip():
                    continue
                frame = json.loads(line)
                if frame.get("type") == "hello":
                    await ws.send(json.dumps({"type": "descriptor", "descriptor": DESCRIPTOR}) + "\n")
                    if drops["n"] == 0:
                        drops["n"] += 1
                        await ws.close()  # force an unexpected close on the first connection
                        return

    srv._server = await websockets.serve(handle, "127.0.0.1", 0)
    sock = next(iter(srv._server.sockets))
    srv.url = f"ws://127.0.0.1:{sock.getsockname()[1]}"
    t = WebSocketRelayTransport(srv.url, "discord", "appShared", reconnect=True, reconnect_backoff_s=0.05)
    try:
        await t.connect()
        await t.handshake()
        # First connection is dropped server-side; the reconnect loop re-dials.
        await async_wait_until(lambda: srv.connections >= 2, what="the reconnect re-dial")
    finally:
        await t.disconnect()
        srv._server.close()
        await srv._server.wait_closed()


# ── scale-to-zero go_dormant() (D12 / F14) ───────────────────────────────────


@pytest.mark.asyncio
@pytest.mark.parametrize("dormant", [True, False])
async def test_reply_waits_for_reconnect_and_target_descriptor(server, monkeypatch, dormant):
    from tests.waiting import async_wait_until

    wake_hello = asyncio.Event()
    allow_descriptor = asyncio.Event()
    sending = asyncio.Event()
    outbound = []
    original_on_frame = server._on_frame

    async def on_frame(ws, frame):
        if frame["type"] == "hello" and frame["platform"] == "slack":
            if server.connections > 1:
                wake_hello.set()
                await allow_descriptor.wait()
            descriptor = {**DESCRIPTOR, "platform": "slack"}
            await ws.send(json.dumps({"type": "descriptor", "descriptor": descriptor}) + "\n")
        elif frame["type"] == "outbound":
            outbound.append(frame)
            await ws.send(json.dumps({
                "type": "outbound_result", "requestId": frame["requestId"],
                "result": {"success": True, "message_id": "reply-id"},
            }) + "\n")
        else:
            await original_on_frame(ws, frame)

    monkeypatch.setattr(server, "_on_frame", on_frame)
    t = WebSocketRelayTransport(
        server.url, "discord", "discord-bot", reconnect=True,
        identities=[("discord", "discord-bot"), ("slack", "slack-bot")],
    )
    t._dormant_redial_s = 0
    t._reconnect_backoff_s = 0

    async def send_reply():
        sending.set()
        return await t.send_outbound({"op": "send", "text": "reply"}, platform="slack")

    await t.connect()
    reply = None
    try:
        await t.handshake()
        t.hold_redial()
        if dormant:
            assert await t.go_dormant()
        else:
            await t._ws.close(code=1012)
        await async_wait_until(lambda: t._ws is None, timeout=5, what="socket close")
        reply = asyncio.create_task(send_reply())
        await asyncio.wait_for(sending.wait(), 5)
        assert not reply.done(), "the reply failed before the re-dial"
        if not dormant:
            typing = await asyncio.wait_for(t.send_outbound({"op": "typing"}), 2)
            assert typing == {"success": False, "error": "relay transport not connected"}

        t.release_redial()
        await asyncio.wait_for(wake_hello.wait(), 5)
        await t.handshake()  # Discord is ready, but Slack's descriptor is still held.
        assert not t._dormant
        assert t._wake_pending is dormant
        await asyncio.sleep(0)
        assert not t._pending, "the reply went out before Slack's hello was acknowledged"
        allow_descriptor.set()
        assert await asyncio.wait_for(reply, 5) == {"success": True, "message_id": "reply-id"}
        assert len(outbound) == 1
        assert outbound[0]["platform"] == "slack"
        assert outbound[0]["botId"] == "slack-bot"
    finally:
        allow_descriptor.set()
        if reply is not None and not reply.done():
            reply.cancel()
            await asyncio.gather(reply, return_exceptions=True)
        await t.disconnect()


@pytest.mark.asyncio
async def test_partial_wake_ends_on_next_unexpected_close(server):
    # This connector answers Discord only. A missing Slack descriptor keeps
    # the wake open on that socket, not across subsequent restart outages.
    t = WebSocketRelayTransport(
        server.url, "discord", "bot", reconnect=True, outbound_timeout_s=0.05,
        identities=[("discord", "bot"), ("slack", "other")],
    )
    t._dormant_redial_s = 0
    await t.connect()
    try:
        await t.handshake()
        assert await t.go_dormant()
        await async_wait_until(lambda: server.connections >= 2 and t.is_platform_ready("discord"), timeout=5)
        t.hold_redial()
        pending = asyncio.create_task(t.send_outbound({"op": "send"}, platform="slack"))
        await asyncio.sleep(0)
        assert not pending.done() and not t._pending
        await t._ws.close(code=1012)
        await async_wait_until(lambda: t._ws is None, timeout=5)
        results = await asyncio.wait_for(asyncio.gather(
            pending, t.send_outbound({"op": "typing"}), t.send_outbound({"op": "send"}),
        ), 2)
        assert results == [{"success": False, "error": "relay transport not connected"}] * 3
        assert not t._pending
    finally:
        await t.disconnect()


@pytest.mark.asyncio
async def test_dormant_reply_timeout_is_a_definite_failure(server, monkeypatch):
    from tests.waiting import async_wait_until

    monkeypatch.setattr(ws_transport, "_WAKE_RECONNECT_WAIT_S", 2, raising=False)
    t = WebSocketRelayTransport(server.url, "discord", "bot", reconnect=True)
    await t.connect()
    try:
        await t.handshake()
        t.hold_redial()
        assert await t.go_dormant()
        await async_wait_until(lambda: t._ws is None, timeout=5, what="dormant socket close")
        started = asyncio.get_running_loop().time()
        result = await asyncio.wait_for(t.send_outbound({"op": "send", "text": "reply"}), 10)
        assert asyncio.get_running_loop().time() - started >= 2
        assert result == {"success": False, "error": "relay transport not connected"}
        assert not t._pending
    finally:
        await t.disconnect()


@pytest.mark.asyncio
async def test_go_dormant_redials_on_wake_and_drains(server):
    """After go_dormant() the reconnect supervisor stays armed, so the gateway
    re-dials (simulating a wake) and the connector replays its buffered backlog
    on the new handshake. This is the wake->reconnect->drain contract (§3.4)."""
    # Queue a buffered inbound to be replayed on the NEXT (wake) handshake.
    server._to_push = [
        {
            "type": "inbound",
            "event": {
                "text": "while-asleep",
                "message_type": "text",
                "source": {"platform": "discord", "chat_id": "c1", "chat_type": "dm"},
            },
            "bufferId": "buf-wake-1",
        }
    ]
    seen: list[str] = []

    async def handler(ev):
        seen.append(ev.text)

    t = WebSocketRelayTransport(
        server.url, "discord", "appShared", reconnect=True, reconnect_backoff_s=5.0
    )
    # Dormant re-dial cadence is short so the test wakes promptly even though the
    # ordinary reconnect backoff is long (proves the dormant path uses its own).
    t._dormant_redial_s = 0.05
    t.set_inbound_handler(handler)
    await t.connect()
    await t.handshake()
    before = server.connections
    try:
        await t.go_dormant(timeout_s=2)
        # The supervisor was armed by the dormant close; it re-dials on the
        # dormant cadence (~0.05s), NOT the 5s reconnect backoff.
        for _ in range(50):
            if server.connections > before and "while-asleep" in seen:
                break
            await asyncio.sleep(0.05)
        assert server.connections > before  # re-dialed (woke)
        assert "while-asleep" in seen  # drained the buffered backlog on reconnect
        # The successful re-dial cleared the dormant flag.
        assert t._dormant is False
        # The buffered entry was acked (this stub re-pushes on every handshake, so
        # a long-lived dormant poll may ack it more than once; the invariant is
        # that it was drained at least once — a real connector stops replaying an
        # acked entry).
        assert "buf-wake-1" in server.inbound_acks
    finally:
        await t.disconnect()

def _relay_descriptor():
    """Placeholder descriptor for the adapter tests below."""
    from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor

    return CapabilityDescriptor(
        contract_version=CONTRACT_VERSION,
        platform="discord",
        label="Relay",
        max_message_length=4096,
        supports_draft_streaming=False,
        supports_edit=True,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit="chars",
    )



def test_adapter_reports_false_when_the_transport_hold_fails():
    """The runner suspends on the strength of this answer, so a transport that is missing the method or throws must read as 'not held' rather than pass for success on the mere absence of an exception."""
    from gateway.config import PlatformConfig
    from gateway.relay.adapter import RelayAdapter

    placeholder = _relay_descriptor()

    class Throwing:
        def hold_redial(self):
            raise RuntimeError("transport refused the hold")

        def release_redial(self):
            raise RuntimeError("transport refused the release")

    class Missing:
        pass

    for transport in (Throwing(), Missing()):
        adapter = RelayAdapter(PlatformConfig(), placeholder, transport=transport)
        assert adapter.hold_redial() is False, type(transport).__name__
        assert adapter.release_redial() is False, type(transport).__name__

    class Working:
        def __init__(self):
            self.calls = []

        def hold_redial(self):
            self.calls.append("hold")

        def release_redial(self):
            self.calls.append("release")

    working = Working()
    adapter = RelayAdapter(PlatformConfig(), placeholder, transport=working)
    assert adapter.hold_redial() is True
    assert working.calls == ["hold"]




@pytest.mark.asyncio
async def test_go_dormant_leaves_the_socket_open_when_the_ack_is_missed(server):
    """No ack means nothing will suspend us, so closing would only cost a needless disconnect/reconnect cycle while the agent keeps serving."""
    t = WebSocketRelayTransport(
        server.url, "discord", "appShared", reconnect=True, reconnect_backoff_s=0.05
    )
    await t.connect()
    try:
        async def no_ack(timeout_s=None):
            return False

        t.go_idle = no_ack
        assert await t.go_dormant() is False
        assert t._dormant is False, "must not enter the dormant cadence"
        assert t._ws is not None, "socket must stay open"
        assert t._closing is False
    finally:
        await t.disconnect()


@pytest.mark.asyncio
async def test_adapter_go_dormant_delegates_to_transport(server):
    """RelayAdapter.go_dormant() drives the transport's go_dormant (going_idle +
    dormant close) without the terminal teardown disconnect() does."""
    from gateway.config import PlatformConfig
    from gateway.relay.adapter import RelayAdapter

    placeholder = _relay_descriptor()
    transport = WebSocketRelayTransport(
        server.url, "discord", "appShared", reconnect=True, reconnect_backoff_s=0.05
    )
    adapter = RelayAdapter(PlatformConfig(), placeholder, transport=transport)
    await adapter.connect()
    try:
        ok = await adapter.go_dormant()
        assert ok is True
        assert server.going_idle_count == 1
        assert transport._closing is False  # NOT the terminal teardown
        assert transport._dormant is True
    finally:
        await adapter.disconnect()
