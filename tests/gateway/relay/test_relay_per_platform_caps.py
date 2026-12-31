"""Per-platform capability descriptors on the relay (multi-platform Phase 1.5).

The bug class: one relay adapter fronts N platforms on one WS, but the
capability surface (``MAX_MESSAGE_LENGTH`` / ``message_len_fn``) was a SCALAR
from whichever descriptor resolved the handshake — so a Discord chat on a
gateway whose primary identity was Telegram inherited Telegram's 4,096-char
cap and over-sent into Discord's 2,000-char API 400 (observed live: 2,543 and
2,641-char sends rejected).

Covers:
  - the transport accumulating one descriptor per platform (first = session
    default, later frames must NOT overwrite it),
  - the map resetting on a re-dial,
  - RelayAdapter.max_message_length_for_chat / message_len_fn_for_chat
    resolving from the chat's inbound platform,
  - fallback to the scalar descriptor for unknown chats / transports without
    the map,
  - the stream consumer's _raw_message_limit honoring the per-chat cap.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, List, Optional

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.relay.adapter import RelayAdapter
from gateway.relay.descriptor import CONTRACT_VERSION, CapabilityDescriptor
from gateway.session import SessionSource

from tests.gateway.relay.stub_connector import StubConnector


def _descriptor(platform: str, max_len: int, len_unit: str = "chars") -> CapabilityDescriptor:
    return CapabilityDescriptor(
        contract_version=CONTRACT_VERSION,
        platform=platform,
        label=platform.title(),
        max_message_length=max_len,
        supports_draft_streaming=False,
        supports_edit=True,
        supports_threads=False,
        markdown_dialect="plain",
        len_unit=len_unit,
    )


DISCORD = _descriptor("discord", 2000)
TELEGRAM = _descriptor("telegram", 4096, len_unit="utf16")


class MultiDescriptorStub(StubConnector):
    """StubConnector extended with the per-platform descriptor map."""

    def __init__(self, primary: CapabilityDescriptor, *others: CapabilityDescriptor) -> None:
        super().__init__(primary)
        self._by_platform = {d.platform: d for d in (primary, *others)}

    def descriptor_for_platform(self, platform: str) -> Optional[CapabilityDescriptor]:
        return self._by_platform.get(platform)


async def _push(stub: StubConnector, platform: Platform, chat_id: str) -> None:
    await stub.push_inbound(
        MessageEvent(
            text="hi",
            message_type=MessageType.TEXT,
            source=SessionSource(
                platform=platform, chat_id=chat_id, chat_type="dm", user_id="u-1"
            ),
        )
    )


# ───────────────────── transport descriptor accumulation ─────────────────────


def _make_transport():
    from gateway.relay.ws_transport import WebSocketRelayTransport

    return WebSocketRelayTransport(
        "wss://connector.example/relay",
        "telegram",
        "bot-9",
        identities=[("telegram", "bot-9"), ("discord", "app-1")],
    )


class _SpySocket:
    """Records whether the transport closed the socket."""

    closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_transport_descriptor_map_resets_on_redial(monkeypatch):
    """A re-dial starts a fresh handshake generation: stale per-platform
    descriptors must not survive into the new connection."""
    t = _make_transport()
    loop = asyncio.get_running_loop()
    t._descriptor_ready = loop.create_future()
    await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": DISCORD.__dict__}))
    assert t.descriptor_for_platform("discord") is not None

    # Simulate _dial_and_start's reset preamble without a real socket.
    class _FakeWs:
        async def close(self):  # pragma: no cover - not called
            pass

    sent: list[str] = []

    async def _fake_connect(url, **kwargs):
        return _FakeWs()

    async def _fake_send(payload):
        sent.append(payload)

    import gateway.relay.ws_transport as wst

    monkeypatch.setattr(wst, "websockets", type("M", (), {"connect": staticmethod(_fake_connect)}))
    monkeypatch.setattr(t, "_send", _fake_send)
    monkeypatch.setattr(
        t, "_read_loop", lambda: asyncio.sleep(0)
    )  # substitute a no-op coroutine factory
    await t._dial_and_start()

    assert t.descriptor_for_platform("discord") is None
    assert t._descriptor is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "frame",
    [
        {"type": "descriptor", "descriptor": []},
        {"type": "descriptor"},
        {"type": "descriptor", "descriptor": {}},
        {"type": "descriptor", "descriptor": {"platform": ""}},
    ],
)
async def test_malformed_descriptor_frame_is_rejected_not_a_finished_handshake(frame):
    """A descriptor frame whose payload is not an object, or names no platform,
    is not a usable handshake: it must not resolve handshake() with the blank
    fallback (which pinned platform="" and skipped the re-dial that recovers a
    transiently broken connector). The frame handler aborts the dial, ending
    this connection's read loop so the reconnect supervisor re-dials and the
    next descriptor wins (the merged upstream #180964 recovery path)."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    with pytest.raises(ConnectionError, match="names no platform"):
        await t._handle_frame(json.dumps(frame))
    assert not t._descriptor_ready.done()
    assert t._descriptor is None
    assert t._descriptors_by_platform == {}


# ───────────────────── adapter per-chat capability surface ─────────────────────


@pytest.mark.asyncio
async def test_adapter_resolves_per_chat_limits_from_inbound_platform():
    """The live bug shape: primary identity Telegram (4096), a Discord chat on
    the same adapter must get Discord's 2000 — not Telegram's scalar."""
    stub = MultiDescriptorStub(TELEGRAM, DISCORD)
    stub._identities = [("telegram", "bot-9"), ("discord", "app-1")]
    adapter = RelayAdapter(PlatformConfig(), TELEGRAM, transport=stub)
    await adapter.connect()

    await _push(stub, Platform.DISCORD, "dc-1")
    await _push(stub, Platform.TELEGRAM, "tg-1")

    # Scalar surface still the primary's (back-compat).
    assert adapter.MAX_MESSAGE_LENGTH == 4096
    # Per-chat: each chat resolves its own platform's cap.
    assert adapter.max_message_length_for_chat("dc-1") == 2000
    assert adapter.max_message_length_for_chat("tg-1") == 4096
    # Length unit follows the chat too: Telegram utf16, Discord codepoints.
    surrogate = "\U0001f600"  # 2 UTF-16 units, 1 codepoint
    assert adapter.message_len_fn_for_chat("tg-1")(surrogate) == 2
    assert adapter.message_len_fn_for_chat("dc-1")(surrogate) == 1


# ─────────────────── transport trust boundary: bad descriptor frames ───────────────────


_OMITTED = object()


def _unnamed_frame(descriptor: Any) -> str:
    frame: dict[str, Any] = {"type": "descriptor"}
    if descriptor is not _OMITTED:
        frame["descriptor"] = descriptor
    return json.dumps(frame)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param(_OMITTED, id="omitted"),
        pytest.param(None, id="null"),
        pytest.param(1e309, id="infinity"),
        pytest.param([], id="list"),
        pytest.param("x", id="string"),
        pytest.param({}, id="empty-object"),
        pytest.param({"platform": ""}, id="empty-platform"),
        pytest.param({"contract_version": "bad", "supports_edit": "yes"}, id="no-platform"),
        pytest.param({"platform": 123, "contract_version": "bad"}, id="wrong-typed-platform"),
        pytest.param({"platform": None, "max_message_length": 2000}, id="null-platform"),
    ],
)
@pytest.mark.asyncio
async def test_an_unnamed_descriptor_is_not_a_handshake(payload):
    """A descriptor naming no platform registers nothing, so the connector's next
    (buffered) inbound would be refused AND acked away. It must instead end this
    dial — leaving the buffer unacked for the next, named handshake to replay."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    with pytest.raises(ConnectionError, match="relay descriptor names no platform"):
        await t._handle_frame(_unnamed_frame(payload))

    assert not t._descriptor_ready.done()
    assert t._handshake_succeeded is False
    assert t._descriptors_by_platform == {}
    assert t._descriptor is None


@pytest.mark.parametrize("length", [1e309, float("inf"), float("nan")])
@pytest.mark.asyncio
async def test_a_named_descriptor_with_a_non_finite_length_still_degrades(length):
    """``1e309``/``Infinity`` parse as an unbounded float; ``int()`` on it raises
    OverflowError, which must degrade to 4096 instead of escaping the reader."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    await t._handle_frame(
        json.dumps({"type": "descriptor", "descriptor": {"platform": "discord", "max_message_length": length}})
    )
    assert t._descriptor_ready.result().max_message_length == 4096
    assert t._descriptors_by_platform["discord"].max_message_length == 4096


@pytest.mark.parametrize(
    "line",
    [
        "[]",
        "3",
        '"x"',
        "not json",
        '{"type": []}',
        # A 5000-digit integer trips int(str)'s digit limit (ValueError).
        pytest.param('{"type": "descriptor", "descriptor": ' + "9" * 5000 + "}", id="digit-bomb"),
        # A deeply nested array trips the JSON parser's stack (RecursionError).
        pytest.param("[" * 100_000 + "]" * 100_000, id="nested-bomb"),
    ],
)
@pytest.mark.asyncio
async def test_an_unreadable_frame_before_the_handshake_ends_the_dial(line):
    """With no negotiated platform, dropping the frame and reading on would let the
    connector's next buffered frame be refused and ACKed away. End the dial."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    spy = _SpySocket()
    t._ws = spy
    with pytest.raises(ConnectionError, match="relay frame unreadable before handshake"):
        await t._handle_frame(line)
    assert spy.closed, "the dial must be ended before the connector drains its buffer"
    assert not t._descriptor_ready.done()
    assert t._descriptor is None


@pytest.mark.parametrize(
    "line",
    [
        "[]",
        "not json",
        '{"type": "descriptor", "descriptor": ' + "9" * 5000 + "}",
        "[" * 100_000 + "]" * 100_000,
    ],
)
@pytest.mark.asyncio
async def test_an_unreadable_frame_after_the_handshake_is_dropped_not_fatal(line):
    """Once a descriptor has negotiated the connection, a malformed frame is only
    skipped: the socket stays up (post-handshake closes are a revocation signal)."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": DISCORD.__dict__}))
    await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": TELEGRAM.__dict__}))
    spy = _SpySocket()
    t._ws = spy

    await t._handle_frame(line)

    assert spy.closed is False
    assert t._descriptor_ready.result() == DISCORD
    assert t.descriptor_for_platform("discord") == DISCORD


class _HangingSocket:
    """A close() that blocks until the test's timeout cancels it."""

    def __init__(self) -> None:
        self.close_started = asyncio.Event()

    async def close(self) -> None:
        self.close_started.set()
        await asyncio.Event().wait()  # never set: the abort's timeout must end it


class _CancellingSocket:
    """A close() interrupted by task cancellation."""

    async def close(self) -> None:
        raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_abort_pre_handshake_bounds_a_hung_close(monkeypatch):
    """Teardown must not stall the re-dial: the close is cut off at the timeout."""
    import gateway.relay.ws_transport as wst

    monkeypatch.setattr(wst, "_TEARDOWN_AWAIT_TIMEOUT_S", 0.05)
    t = _make_transport()
    t._ws = _HangingSocket()

    started = asyncio.get_running_loop().time()
    with pytest.raises(ConnectionError, match="relay descriptor names no platform"):
        await t._abort_pre_handshake("relay descriptor names no platform")
    assert asyncio.get_running_loop().time() - started < 2


@pytest.mark.asyncio
async def test_abort_pre_handshake_propagates_cancellation():
    """CancelledError is BaseException: a cancelled reader must stay cancelled
    instead of being converted into a 'connection is broken' signal."""
    t = _make_transport()
    t._ws = _CancellingSocket()

    with pytest.raises(asyncio.CancelledError):
        await t._abort_pre_handshake("relay descriptor names no platform")


@pytest.mark.asyncio
async def test_an_unreadable_frame_still_aborts_a_redial():
    """_handshake_succeeded is sticky across dials; only the reset _descriptor says
    whether THIS dial has negotiated. A redial's first unreadable frame must abort."""
    t = _make_transport()
    t._handshake_succeeded = True  # a previous dial handshook
    t._descriptor = None  # what _dial_and_start resets on the redial
    spy = _SpySocket()
    t._ws = spy

    with pytest.raises(ConnectionError, match="relay frame unreadable before handshake"):
        await t._handle_frame("not json")
    assert spy.closed


@pytest.mark.asyncio
async def test_a_nameless_descriptor_after_the_handshake_is_ignored(caplog):
    """A later malformed descriptor frame is not a revocation: warn and keep the
    negotiated per-platform surface (never close a serving connection)."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    for described in (DISCORD, TELEGRAM):
        await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": described.__dict__}))
    spy = _SpySocket()
    t._ws = spy

    await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": None}))

    assert spy.closed is False
    assert t._descriptor == DISCORD
    assert t._descriptor_ready.result() == DISCORD
    assert t.descriptor_for_platform("discord") == DISCORD
    assert "descriptor names no platform" in caplog.text


@pytest.mark.asyncio
async def test_a_nameless_second_descriptor_aborts_while_a_platform_is_undescribed():
    """Telegram negotiated, Discord has not: ignoring Discord's corrupt descriptor
    would leave its chats on a connection that refuses and acks their inbound."""
    t = _make_transport()
    t._descriptor_ready = asyncio.get_running_loop().create_future()
    await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": TELEGRAM.__dict__}))
    spy = _SpySocket()
    t._ws = spy

    with pytest.raises(ConnectionError, match="relay descriptor names no platform"):
        await t._handle_frame(json.dumps({"type": "descriptor", "descriptor": None}))
    assert spy.closed
    assert t.descriptor_for_platform("telegram") == TELEGRAM
    assert t.descriptor_for_platform("discord") is None


# ───────────────────── stream consumer integration ─────────────────────


