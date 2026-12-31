"""WebSocketRelayTransport against a real in-process WebSocket server.

Exercises the production transport over an actual ``websockets`` server (no
mock socket): handshake (hello -> descriptor), inbound frame -> handler,
outbound request/response correlation, and follow_up routing. Proves the wire
framing (newline-delimited JSON) and the request/response future plumbing work
end to end on a live socket.

Skipped cleanly if the optional ``websockets`` dependency is absent.
"""

from __future__ import annotations

import asyncio
import json

import pytest
import pytest_asyncio

from gateway.relay.ws_transport import WebSocketRelayTransport, WEBSOCKETS_AVAILABLE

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


class _StubConnectorServer:
    """Minimal connector: answers hello with a descriptor, echoes outbound."""

    def __init__(self):
        self.received: list[dict] = []
        self._server = None
        self.url = ""
        # Push channel: tests set this to a frame dict to deliver inbound.
        self._to_push: list[dict] = []

    async def start(self):
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        sock = next(iter(self._server.sockets))
        port = sock.getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"

    async def stop(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, ws):
        async for raw in ws:
            for line in str(raw).split("\n"):
                if not line.strip():
                    continue
                frame = json.loads(line)
                self.received.append(frame)
                await self._on_frame(ws, frame)

    async def _on_frame(self, ws, frame):
        ftype = frame.get("type")
        if ftype == "hello":
            await ws.send(json.dumps({"type": "descriptor", "descriptor": DESCRIPTOR}) + "\n")
            # Deliver any queued inbound frames right after handshake.
            for f in self._to_push:
                await ws.send(json.dumps(f) + "\n")
        elif ftype == "outbound":
            action = frame.get("action", {})
            # Echo a successful result correlated by requestId.
            result = {"success": True, "message_id": f"srv-{action.get('op')}"}
            await ws.send(
                json.dumps({"type": "outbound_result", "requestId": frame["requestId"], "result": result})
                + "\n"
            )


@pytest_asyncio.fixture
async def server():
    srv = _StubConnectorServer()
    await srv.start()
    yield srv
    await srv.stop()


@pytest.mark.asyncio
async def test_handshake_negotiates_descriptor(server):
    t = WebSocketRelayTransport(server.url, "discord", "appShared")
    await t.connect()
    try:
        desc = await t.handshake()
        assert desc.platform == "discord"
        assert desc.max_message_length == 2000
        # The hello carried the platform + botId.
        hello = next(f for f in server.received if f["type"] == "hello")
        assert hello["platform"] == "discord"
        assert hello["botId"] == "appShared"
    finally:
        await t.disconnect()


class _BadThenGoodDescriptorServer:
    """Connector stub whose first ``bad_dials`` dials answer hello with ``[]``
    (a malformed descriptor) and whose later dials answer with the real
    ``DESCRIPTOR``. Counts dials and records outbound sends, and acks
    going_idle so a wake can be exercised."""

    def __init__(self, bad_dials: set[int]):
        self._server = None
        self.url = ""
        self.dials = 0
        self.bad_dials = bad_dials
        self.outbound: list[dict] = []

    async def start(self):
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        port = next(iter(self._server.sockets)).getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"

    async def stop(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, ws):
        self.dials += 1
        dial = self.dials
        try:
            async for raw in ws:
                for line in str(raw).split("\n"):
                    if not line.strip():
                        continue
                    frame = json.loads(line)
                    kind = frame.get("type")
                    if kind == "hello":
                        payload = [] if dial in self.bad_dials else DESCRIPTOR
                        await ws.send(json.dumps({"type": "descriptor", "descriptor": payload}) + "\n")
                    elif kind == "going_idle":
                        await ws.send(json.dumps({"type": "going_idle_ack"}) + "\n")
                    elif kind == "outbound":
                        self.outbound.append(frame)
                        await ws.send(json.dumps({
                            "type": "outbound_result", "requestId": frame["requestId"],
                            "result": {"success": True, "message_id": "m1"},
                        }) + "\n")
        except Exception:
            pass


@pytest.mark.asyncio
async def test_bad_descriptor_then_good_recovers_by_redial_and_serves_wake():
    """A connector answering hello with ``[]`` on its first dials and the good
    descriptor afterwards must recover the way main does: the malformed frame
    ends the read loop, the reconnect supervisor re-dials, and the good
    descriptor becomes the session default with the platform ready. A malformed
    frame must not count as a finished handshake (that pinned platform="" /
    limit 4096, skipped the re-dial, and failed wake sends). Regression for
    review of #180266.
    """
    srv = _BadThenGoodDescriptorServer(bad_dials={1, 2})
    await srv.start()
    t = WebSocketRelayTransport(
        srv.url, "discord", "appShared", reconnect=True,
        reconnect_backoff_s=0.05, reconnect_max_backoff_s=0.05,
    )
    t._dormant_redial_s = 0.05
    try:
        await t.connect()
        desc = await asyncio.wait_for(t.handshake(), 10)
        assert srv.dials == 3
        assert desc.platform == "discord" and desc.max_message_length == 2000
        assert t.is_platform_ready("discord")
        assert t.descriptor_for_platform("discord") == desc

        # Wake after go_dormant: the next dial answers with a good descriptor
        # and the wake send must go out (platform ready, _wake_pending cleared).
        assert await t.go_dormant()
        result = await asyncio.wait_for(
            t.send_outbound({"op": "send", "chat_id": "c1", "content": "wake"}), 10
        )
        assert result == {"success": True, "message_id": "m1"}
        assert len(srv.outbound) == 1
    finally:
        await t.disconnect()
        await srv.stop()


@pytest.mark.asyncio
async def test_bad_descriptor_on_wake_dial_recovers_to_the_next_good_one():
    """The bad descriptor lands on the wake dial (dial 2): the wake send still
    goes out once the supervisor re-dials and gets dial 3's good descriptor."""
    srv = _BadThenGoodDescriptorServer(bad_dials={2})
    await srv.start()
    t = WebSocketRelayTransport(
        srv.url, "discord", "appShared", reconnect=True,
        reconnect_backoff_s=0.05, reconnect_max_backoff_s=0.05,
    )
    t._dormant_redial_s = 0.05
    try:
        await t.connect()
        desc = await asyncio.wait_for(t.handshake(), 10)
        assert desc.platform == "discord"
        assert await t.go_dormant()
        result = await asyncio.wait_for(
            t.send_outbound({"op": "send", "chat_id": "c1", "content": "wake"}), 10
        )
        assert result == {"success": True, "message_id": "m1"}
        assert t.is_platform_ready("discord")
        assert len(srv.outbound) == 1
    finally:
        await t.disconnect()
        await srv.stop()


@pytest.mark.asyncio
async def test_real_adapter_recovers_descriptor_and_serves_replies_after_bad_handshake():
    """The reviewer's end-to-end probe: a real RelayAdapter + WebSocketRelayTransport
    whose connector sends one malformed descriptor (``[]``) then good ones. The
    adapter must end up on the good descriptor (platform ``discord``, limit 2000,
    platform ready) and both a reply and a post-go_dormant wake reply must be
    delivered, instead of pinning the blank fallback with platform never ready."""
    from gateway.config import PlatformConfig
    from gateway.relay.adapter import RelayAdapter
    from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor

    srv = _BadThenGoodDescriptorServer(bad_dials={1})
    await srv.start()
    transport = WebSocketRelayTransport(
        srv.url, "discord", "appShared", reconnect=True,
        reconnect_backoff_s=0.05, reconnect_max_backoff_s=0.05,
    )
    transport._dormant_redial_s = 0.05
    placeholder = CapabilityDescriptor(
        contract_version=CONTRACT_VERSION, platform="discord", label="Relay",
        max_message_length=4096, supports_draft_streaming=False, supports_edit=True,
        supports_threads=False, markdown_dialect="plain", len_unit="chars",
    )
    adapter = RelayAdapter(PlatformConfig(enabled=True), placeholder, transport=transport)
    try:
        assert await adapter.connect()
        assert srv.dials == 2
        assert adapter.descriptor.platform == "discord"
        assert adapter.MAX_MESSAGE_LENGTH == 2000
        assert transport.is_platform_ready("discord")

        first = await asyncio.wait_for(adapter.send("c1", "reply"), 10)
        assert first.success
        assert await adapter.go_dormant()
        second = await asyncio.wait_for(adapter.send("c1", "wake reply"), 10)
        assert second.success
        assert len(srv.outbound) == 2
        assert transport.is_platform_ready("discord")
    finally:
        await adapter.disconnect()
        await srv.stop()


# ── Phase 7 Unit 7d-B: terminal 4401 (opt-out revocation) ────────────────────


# ── Expired upgrade token vs revoked secret (incident 2026-09-02) ─────────────


class _ExpiredToken4401Server:
    """Connector stub for the expired-vs-revoked ambiguity. Every dial gets a
    descriptor on hello (the upgrade itself is never refused). After the
    descriptor the stub closes 4401 on the dials whose 1-based index is in
    ``close_4401_on`` (``None`` = every dial) with the given reason; other dials
    stay open and serve as a normal connector. ``dials`` counts connections."""

    def __init__(self, *, close_4401_on: set[int] | None, reason: str = "unauthorized"):
        self._server = None
        self.url = ""
        self.dials = 0
        self._close_on = close_4401_on
        self._reason = reason

    async def start(self):
        self._server = await websockets.serve(self._handle, "127.0.0.1", 0)
        port = next(iter(self._server.sockets)).getsockname()[1]
        self.url = f"ws://127.0.0.1:{port}"

    async def stop(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()

    async def _handle(self, ws):
        self.dials += 1
        dial = self.dials
        async for raw in ws:
            for line in str(raw).split("\n"):
                if not line.strip():
                    continue
                frame = json.loads(line)
                if frame.get("type") == "hello":
                    await ws.send(json.dumps({"type": "descriptor", "descriptor": DESCRIPTOR}) + "\n")
                    if self._close_on is None or dial in self._close_on:
                        await asyncio.sleep(0.05)  # let the descriptor land first
                        await ws.close(code=4401, reason=self._reason)
                        return


def _transport(url: str) -> WebSocketRelayTransport:
    return WebSocketRelayTransport(
        url, "discord", "appShared",
        gateway_id="gw-x", upgrade_secret="secret-x",
        reconnect=True, reconnect_backoff_s=5.0,  # slow: proves the retry bypasses backoff
    )


async def _wait_until(pred, *, timeout_s: float = 2.0) -> bool:
    deadline = asyncio.get_running_loop().time() + timeout_s
    while asyncio.get_running_loop().time() < deadline:
        if pred():
            return True
        await asyncio.sleep(0.02)
    return pred()


@pytest.mark.asyncio
async def test_4401_after_handshake_redials_once_with_fresh_token_and_recovers():
    """A single post-handshake 4401 (an expired upgrade token after a scale-to-zero
    suspend) must NOT latch revocation: the transport re-dials immediately with a
    fresh token, the connector accepts it, and the relay stays live."""
    srv = _ExpiredToken4401Server(close_4401_on={1})
    await srv.start()
    t = _transport(srv.url)
    try:
        await t.connect()
        await t.handshake()
        assert srv.dials == 1
        # The 4401 close lands, the fresh-token re-dial connects (well inside the
        # 5s reconnect backoff, so this is the immediate retry, not the supervisor).
        assert await _wait_until(lambda: srv.dials == 2 and t._descriptor is not None)
        assert t.auth_revoked is False
        # The new reader is running against a live socket; no fatal state.
        assert t._reader is not None and not t._reader.done()
        assert t._ws is not None
        assert t._supervisor is None
        await asyncio.sleep(0.2)
        assert srv.dials == 2  # exactly one re-dial, no extra spinning
        assert t.auth_revoked is False
    finally:
        await t.disconnect()
        await srv.stop()


@pytest.mark.asyncio
async def test_4401_on_fresh_token_redial_latches_revocation_after_exactly_one_retry():
    """If the connector 4401s the FRESH token too, the secret really is gone:
    latch auth_revoked after exactly one retry (2 dials total) and stop."""
    srv = _ExpiredToken4401Server(close_4401_on=None)
    await srv.start()
    t = _transport(srv.url)
    try:
        await t.connect()
        await t.handshake()
        assert await _wait_until(lambda: t.auth_revoked)
        assert srv.dials == 2
        assert t._supervisor is None
        await asyncio.sleep(0.2)
        assert srv.dials == 2  # terminal: no further dials
        assert t._supervisor is None
    finally:
        await t.disconnect()
        await srv.stop()


@pytest.mark.asyncio
async def test_4401_with_reason_expired_repeated_still_never_latches():
    """Even a second 'expired' 4401 in a row is not a revocation."""
    srv = _ExpiredToken4401Server(close_4401_on={1, 2}, reason="expired")
    await srv.start()
    t = _transport(srv.url)
    t._reconnect_backoff_s = 0.05
    try:
        await t.connect()
        await t.handshake()
        assert await _wait_until(lambda: srv.dials == 3 and t._descriptor is not None)
        assert t.auth_revoked is False
    finally:
        await t.disconnect()
        await srv.stop()


@pytest.mark.asyncio
async def test_provisional_4401_never_starts_a_second_dialer_while_the_supervisor_is_mid_dial(monkeypatch):
    """Only ONE dialer may be live. A reader that dies with a provisional 4401
    while the backoff supervisor is already mid-dial (socket installed, hello in
    flight) must not start the fresh-token retry as a second concurrent dialer
    — two dialers replace each other's socket/reader and can leave the
    transport attached to the wrong socket. The supervisor's own re-dial carries
    the fresh token instead, so exactly two dials happen in total."""
    import gateway.relay.ws_transport as mod

    class _Close4401(Exception):
        code = 4401
        reason = "unauthorized"

    class _FirstWS:
        """The supervisor's first dial: its reader 4401s while hello is in flight,
        then the hello itself fails (the connector dropped this connection)."""

        def __init__(self, second_dial_done: asyncio.Event):
            self.release_reader = asyncio.Event()
            self.second_dial_done = second_dial_done

        async def send(self, _data):
            self.release_reader.set()
            await asyncio.wait_for(self.second_dial_done.wait(), 1)
            raise RuntimeError("dial lost during hello")

        def __aiter__(self):
            return self

        async def __anext__(self):
            await self.release_reader.wait()
            raise _Close4401()

        async def close(self):
            pass

    class _IdleWS:
        def __init__(self):
            self.stop = asyncio.Event()

        async def send(self, _data):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            await self.stop.wait()
            raise StopAsyncIteration

        async def close(self):
            self.stop.set()

    second_dial_done = asyncio.Event()
    sockets = [_FirstWS(second_dial_done), _IdleWS(), _IdleWS()]
    dials: list = []

    async def fake_connect(*_args, **_kwargs):
        ws = sockets[len(dials)]
        dials.append(ws)
        if len(dials) == 2:
            second_dial_done.set()
        return ws

    monkeypatch.setattr(mod.websockets, "connect", fake_connect)
    t = WebSocketRelayTransport(
        "ws://unused", "discord", "bot", reconnect=True,
        reconnect_backoff_s=0, reconnect_max_backoff_s=0,
    )
    t._handshake_succeeded = True
    t._supervisor = asyncio.create_task(t._reconnect_loop())
    try:
        assert await _wait_until(lambda: len(dials) >= 2)
        await asyncio.sleep(0.1)  # give a racing second dialer time to show itself
        assert len(dials) == 2, "a second dialer ran alongside the supervisor"
        assert t._ws is sockets[1], "the transport must be attached to the live socket"
        assert t._reader is not None and not t._reader.done()
        assert not t.auth_revoked
        # The supervisor's re-dial carried the fresh token: a 4401 on it is terminal.
        assert t._auth_retry_generation == t._dial_generation
    finally:
        await t.disconnect(budget_s=0)


class _FakeCloseError(Exception):
    """Stand-in for websockets' ConnectionClosed: carries a close code + reason."""

    def __init__(self, code: int, reason: str = ""):
        super().__init__(f"closed {code} {reason}")
        self.code = code
        self.reason = reason


class _FakeWS:
    """Scriptable socket for dialer-ownership tests. ``hello`` decides what
    happens when the transport sends its hello: a callable is awaited (and may
    raise); ``reader`` decides what the reader sees: an exception to raise once
    released, or None to idle until close()."""

    def __init__(self, *, reader: Exception | None = None, hello=None):
        self._reader_exc = reader
        self._hello = hello
        self.released = asyncio.Event()
        self.stopped = asyncio.Event()

    async def send(self, _data):
        self.released.set()
        if self._hello is not None:
            await self._hello(self)

    def __aiter__(self):
        return self

    async def __anext__(self):
        await self.released.wait()
        if self._reader_exc is not None:
            raise self._reader_exc
        await self.stopped.wait()
        raise StopAsyncIteration

    async def close(self):
        self.released.set()
        self.stopped.set()


def _scripted_connect(monkeypatch, outcomes: list):
    """Patch websockets.connect to pop ``outcomes`` in order: an Exception is
    raised (connect-time failure), anything else is returned as the socket.
    Returns the dial log."""
    import gateway.relay.ws_transport as mod

    dials: list = []

    async def fake_connect(*_args, **_kwargs):
        item = outcomes[len(dials)]
        dials.append(item)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(mod.websockets, "connect", fake_connect)
    return dials


def _fake_transport() -> WebSocketRelayTransport:
    t = WebSocketRelayTransport(
        "ws://unused", "discord", "bot", reconnect=True,
        reconnect_backoff_s=0, reconnect_max_backoff_s=0,
    )
    t._handshake_succeeded = True
    return t


@pytest.mark.asyncio
async def test_fresh_token_retry_socket_dropping_during_hello_still_reconnects(monkeypatch):
    """Mirror of the supervisor race: the auth-retry is the only live dialer and
    its fresh socket's reader dies (non-4401) after the hello was sent but before
    the dial returns. The reader must not arm a dialer (one is live) — so the
    DIAL itself must notice its reader is gone, report failure, and hand off to
    the supervisor. Otherwise the transport ends with no socket, no reader and
    no dialer: silently dead."""
    first = _FakeWS(reader=_FakeCloseError(1006, "lost"))

    async def hello_then_let_reader_die(ws):
        # hello send succeeds; the reader (released by send) raises and finishes
        # BEFORE _dial_and_start returns, so _ws is already None on return.
        await asyncio.sleep(0.02)

    first._hello = hello_then_let_reader_die
    second = _FakeWS()
    dials = _scripted_connect(monkeypatch, [first, second])
    t = _fake_transport()
    t._auth_retry_pending = True
    t._auth_retry = asyncio.create_task(t._redial_with_fresh_token())
    try:
        assert await _wait_until(lambda: len(dials) == 2 and t._ws is second)
        assert t._reader is not None and not t._reader.done()
        assert not t.auth_revoked
    finally:
        await t.disconnect(budget_s=0)


@pytest.mark.asyncio
async def test_network_failure_on_the_retry_dial_does_not_unmark_it(monkeypatch):
    """The fresh-token marker must survive connect-time failures that never
    reached authentication (network, timeout). If a blip consumed it, the NEXT
    dial — the one whose fresh token actually gets judged — would be unmarked
    and its 4401 read as another first strike, so a real revocation would never
    latch (unbounded provisional retries)."""
    refused = _FakeWS(reader=_FakeCloseError(4401, "unauthorized"))
    dials = _scripted_connect(monkeypatch, [RuntimeError("network blip"), refused, _FakeWS(), _FakeWS()])
    t = _fake_transport()
    t._auth_retry_pending = True
    t._auth_retry = asyncio.create_task(t._redial_with_fresh_token())
    try:
        assert await _wait_until(lambda: t.auth_revoked)
        assert len(dials) == 2, "the 4401 on the first judged fresh token must be terminal"
        assert not t._dialer_running()
    finally:
        await t.disconnect(budget_s=0)
