"""Tests for the Buzz WebSocket transport (NIP-42) and Nostr signing module.

The signing module and WS transport were contributed in PR #73636 by
@ScaleLeanChris and consolidated onto the merged poll-based adapter; these
tests cover the crypto (against the official BIP-340 vector) and the WS
lifecycle as wired into BuzzAdapter.
"""

import asyncio
import json
import logging
import time
from types import SimpleNamespace

import pytest

from tests.gateway._plugin_adapter_loader import load_plugin_adapter
from tests.waiting import async_wait_until

_buzz_mod = load_plugin_adapter("buzz")
BuzzAdapter = _buzz_mod.BuzzAdapter
_relay_quota = _buzz_mod._relay_quota

import importlib.util as _ilu
from pathlib import Path as _Path

_auth_path = _Path(_buzz_mod.__file__).with_name("nostr_auth.py")
_spec = _ilu.spec_from_file_location("plugin_adapter_buzz_nostr_auth", _auth_path)
nostr_auth = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(nostr_auth)

SELF_PUBKEY = "9fd5c7ba6d3ef224da78f541e0fcb9c50f72cc63edb19aae76ac6a0474dfa860"
# BIP-340 test vector 0 private key
TEST_PRIVATE_KEY = "00" * 31 + "03"
CHANNEL = "ccc2bc1a-7a82-5a8f-8c4e-57a070cbe7cd"


def _make_adapter(extra=None):
    from gateway.config import PlatformConfig

    cfg = PlatformConfig(enabled=True, extra={"relay_url": "https://test.relay", **(extra or {})})
    adapter = BuzzAdapter(cfg)
    adapter._self_pubkey = SELF_PUBKEY
    adapter._private_key = TEST_PRIVATE_KEY
    adapter._display_name = "Chip"
    return adapter


# ── nostr_auth: BIP-340 / NIP-42 ──────────────────────────────────────────


def test_schnorr_sign_matches_official_bip340_vector_zero():
    signature = nostr_auth.schnorr_sign(
        bytes(32), TEST_PRIVATE_KEY, auxiliary_randomness=bytes(32)
    )
    assert nostr_auth.public_key_hex(TEST_PRIVATE_KEY).upper() == (
        "F9308A019258C31049344F85F89D5229B531C845836F99B08601F113BCE036F9"
    )
    assert signature.hex().upper() == (
        "E907831F80848D1069A5371B402410364BDF1C5F8307B0084C55F1CE2DCA8215"
        "25F66A4A85EA8B71E482A74F382D2CE5EBEEE8FDB2172F477DF4900D310536C0"
    )


def test_decode_private_key_rejects_bad_input():
    with pytest.raises(ValueError):
        nostr_auth.decode_private_key("not-a-key")
    with pytest.raises(ValueError):
        nostr_auth.decode_private_key("00" * 32)  # zero — outside range
    with pytest.raises(ValueError):
        nostr_auth.decode_private_key("nsec1qqqqqqqq")  # bad checksum/length


def test_build_auth_event_shape_and_owner_tag():
    tag = json.dumps(["auth", "b" * 64, "", "c" * 128])
    event = nostr_auth.build_auth_event(
        private_key=TEST_PRIVATE_KEY,
        challenge="challenge-1",
        relay_url="wss://relay.example",
        auth_tag_json=tag,
        created_at=1_700_000_000,
        auxiliary_randomness=bytes(32),
    )
    assert event["kind"] == 22242
    assert ["relay", "wss://relay.example"] in event["tags"]
    assert ["challenge", "challenge-1"] in event["tags"]
    assert ["auth", "b" * 64, "", "c" * 128] in event["tags"]
    assert len(bytes.fromhex(event["sig"])) == 64
    assert event["pubkey"] == nostr_auth.public_key_hex(TEST_PRIVATE_KEY)


# ── Adapter WS wiring ─────────────────────────────────────────────────────


class _FakeWebSocket:
    """Replays a NIP-42 handshake: AUTH challenge, then OK for the reply."""

    def __init__(self):
        self.sent = []

    async def recv(self):
        if self.sent:
            auth_event = self.sent[0][1]
            return json.dumps(["OK", auth_event["id"], True, "authenticated"])
        return json.dumps(["AUTH", "relay-challenge"])

    async def send(self, raw):
        self.sent.append(json.loads(raw))


# ── _websocket_loop: read-idle watchdog (#98097) ──────────────────────────


class _ScriptedWebSocket(_FakeWebSocket):
    """A connect() target whose event frames come from a scripted behavior.

    The auth handshake is the relay's (inherited from _FakeWebSocket); after
    it, each ``__anext__`` delegates to ``anext_behavior`` — a coroutine
    function returning the next raw frame or raising StopAsyncIteration for
    a clean close.
    """

    def __init__(self, anext_behavior):
        super().__init__()
        self._anext_behavior = anext_behavior
        self.exited = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc_info):
        self.exited = True

    def __aiter__(self):
        return self

    async def __anext__(self):
        return await self._anext_behavior()


@pytest.mark.asyncio
async def test_websocket_loop_reconnects_when_read_goes_silent(monkeypatch, caplog):
    """A relay close the transport never surfaces must not park the loop.

    Reproduces the #98097 shape: a socket stuck in CLOSE_WAIT yields no
    frame and no error, so without a read-side bound the loop would wait
    forever while the gateway keeps reporting "connected". The receive here
    also ignores cancellation (#112049), which held the bound hostage as long
    as it was an ``asyncio.wait_for``.
    """
    import logging

    adapter = _make_adapter()
    monkeypatch.setattr(_buzz_mod, "_WS_READ_IDLE_TIMEOUT", 0.05)
    caplog.set_level(logging.WARNING)
    states = []
    monkeypatch.setattr(adapter, "_write_runtime_status_safe", lambda status, **kw: states.append(kw["platform_state"]))

    sockets = []
    release_parked_receive = asyncio.Event()

    async def dead_anext():
        # Some transports do not acknowledge cancellation while their receive
        # call is parked.  ``asyncio.wait_for`` then waits for this coroutine
        # to finish, so its own timeout cannot return.
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release_parked_receive.wait()
            raise

    def fake_connect(*args, **kwargs):
        ws = _ScriptedWebSocket(dead_anext)
        sockets.append(ws)
        return ws

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)

    task = asyncio.create_task(adapter._websocket_loop())
    try:
        deadline = time.monotonic() + 5.0
        while len(sockets) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
    finally:
        release_parked_receive.set()
        task.cancel()
        try:
            await asyncio.wait_for(task, 5.0)
        except (TimeoutError, asyncio.CancelledError):
            pass

    assert len(sockets) >= 2, "idle read watchdog did not force a reconnect"
    assert sockets[0].exited, "the silent connection was not closed before reconnecting"
    assert any("went silent" in record.message for record in caplog.records)
    assert states[:2] == ["retrying", "connected"], f"health must flip to retrying and back, got {states}"


@pytest.mark.asyncio
async def test_websocket_loop_reconnects_when_discovery_send_sees_closed_socket(monkeypatch):
    """A send-side ConnectionClosed proves the socket is dead even while the read is parked.

    #112049: the discovery sweep logged ``ConnectionClosedError`` for hours while
    ``_ws_read_loop`` sat on a receive that never returned; the sweep must end the
    connection so the reconnect path runs instead of retrying next tick forever.
    """
    from websockets.exceptions import ConnectionClosedError

    adapter = _make_adapter()
    adapter.poll_interval = 0.02
    monkeypatch.setattr(_buzz_mod, "_MIN_POLL_INTERVAL", 0.02)
    monkeypatch.setattr(_buzz_mod, "_DM_DISCOVERY_EVERY", 1)
    monkeypatch.setattr(_buzz_mod, "_WS_READ_IDLE_TIMEOUT", 30.0)  # far away: only the send side can end this

    sockets = []

    async def silent_anext():
        sockets[-1].dead = True  # the read loop is now parked; the relay side is gone
        await asyncio.Event().wait()

    async def rediscover(websocket, subscriptions):
        await websocket.send(json.dumps(["REQ", "hermes-buzz-dm-1", {}]))

    monkeypatch.setattr(adapter, "_rediscover_and_subscribe", rediscover)

    def fake_connect(*args, **kwargs):
        ws = _ScriptedWebSocket(silent_anext)
        ws.dead = False
        real_send = ws.send

        async def send(raw):
            if ws.dead:
                raise ConnectionClosedError(None, None)
            await real_send(raw)

        ws.send = send
        sockets.append(ws)
        return ws

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)

    task = asyncio.create_task(adapter._websocket_loop())
    try:
        deadline = time.monotonic() + 5.0
        while len(sockets) < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
    finally:
        task.cancel()
        try:
            await asyncio.wait_for(task, 5.0)
        except (TimeoutError, asyncio.CancelledError):
            pass

    assert len(sockets) >= 2, "a closed socket seen by the discovery sweep did not force a reconnect"
    assert sockets[0].exited, "the dead connection was not closed before reconnecting"


@pytest.mark.asyncio
async def test_websocket_loop_backs_off_and_publishes_retrying_on_clean_relay_close(monkeypatch):
    """A relay that accepts, then cleanly closes after subscribe, is a disconnect like any other.

    StopAsyncIteration used to return from the read loop without raising, so the
    loop reconnected in a hot loop with no backoff and health stayed "connected".
    """
    adapter = _make_adapter()
    states = []
    monkeypatch.setattr(adapter, "_write_runtime_status_safe", lambda status, **kw: states.append(kw["platform_state"]))

    async def clean_close():
        raise StopAsyncIteration

    sockets = []

    def fake_connect(*args, **kwargs):
        ws = _ScriptedWebSocket(clean_close)
        sockets.append(ws)
        return ws

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)

    task = asyncio.create_task(adapter._websocket_loop())
    try:
        await asyncio.sleep(0.3)
    finally:
        task.cancel()
        try:
            await asyncio.wait_for(task, 5.0)
        except (TimeoutError, asyncio.CancelledError):
            pass

    assert len(sockets) == 1, f"clean close must back off before reconnecting, got {len(sockets)} connects in 0.3s"
    assert sockets[0].exited, "the closed connection was not exited before backing off"
    assert states == ["retrying"], f"a clean relay close must publish retrying, got {states}"


@pytest.mark.asyncio
async def test_websocket_loop_dispatches_frames_and_closes_cleanly(monkeypatch):
    """The watchdog refactor preserves the healthy path: frames dispatch to
    _handle_event and a server-side close (StopAsyncIteration) exits the
    connection cleanly before the loop reconnects."""
    adapter = _make_adapter()
    adapter._channel_state = {CHANNEL: {"last_ts": 1, "seen": {}}}

    handled = []

    async def record_handle_event(channel_id, state, event):
        handled.append((channel_id, event))

    monkeypatch.setattr(adapter, "_handle_event", record_handle_event)

    frames = iter(
        [
            json.dumps(
                ["EVENT", "hermes-buzz-0", {"id": "e1", "kind": 9, "created_at": 2, "content": "hi"}]
            ),
        ]
    )

    async def scripted_anext():
        try:
            return next(frames)
        except StopIteration:
            raise StopAsyncIteration from None

    sockets = []

    def fake_connect(*args, **kwargs):
        # Second connect ends the loop: CancelledError re-raises out of the
        # loop's except-order, unlike a regular Exception which would retry.
        if len(sockets) == 1:
            raise asyncio.CancelledError()
        ws = _ScriptedWebSocket(scripted_anext)
        sockets.append(ws)
        return ws

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)

    task = asyncio.create_task(adapter._websocket_loop())
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10.0)

    assert sockets[0].exited, "clean close did not exit the async-with block"
    assert handled and handled[0][0] == CHANNEL
    assert handled[0][1]["id"] == "e1"


@pytest.mark.asyncio
async def test_websocket_auth_raises_on_rejection():
    adapter = _make_adapter()

    class RejectingWs(_FakeWebSocket):
        async def recv(self):
            if self.sent:
                auth_event = self.sent[0][1]
                return json.dumps(["OK", auth_event["id"], False, "denied"])
            return json.dumps(["AUTH", "relay-challenge"])

    with pytest.raises(ConnectionError):
        await adapter._authenticate_websocket(RejectingWs())


@pytest.mark.asyncio
async def test_websocket_auth_uses_credentials_owner_tag():
    adapter = _make_adapter()
    adapter._auth_tag = json.dumps(["auth", "b" * 64, "", "c" * 128])
    websocket = _FakeWebSocket()
    await adapter._authenticate_websocket(websocket)
    assert ["auth", "b" * 64, "", "c" * 128] in websocket.sent[0][1]["tags"]

# ── CLOSED frame handling ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_websocket_loop_drops_restricted_channel_without_reconnect():
    """A CLOSED frame with 'restricted: not a channel member' must silently
    drop the offending subscription and continue — not raise ConnectionError
    and trigger a reconnect loop.

    Regression test for the 1.6 s flood caused by the relay immediately
    rejecting a private-channel subscription.
    """
    import sys
    from unittest.mock import patch, MagicMock
    from contextlib import asynccontextmanager

    adapter = _make_adapter(extra={"channels": [CHANNEL]})
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    adapter._ws_ready = asyncio.Event()

    sub_id = "hermes-buzz-0"
    messages = [json.dumps(["CLOSED", sub_id, "restricted: not a channel member"])]
    idx = 0

    class _FakeWs:
        sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        def __aiter__(self):
            return self

        async def __anext__(self):
            nonlocal idx
            if idx < len(messages):
                val = messages[idx]
                idx += 1
                return val
            # Stall so the task stays alive for our assertions.
            await asyncio.sleep(10)
            raise StopAsyncIteration

    @asynccontextmanager
    async def _fake_connect(*_a, **_kw):
        yield _FakeWs()

    async def _noop_auth(self_inner, ws):
        pass

    async def _noop_subscribe(self_inner, ws):
        return {sub_id: CHANNEL}

    fake_ws_mod = MagicMock()
    fake_ws_mod.connect = _fake_connect

    with (
        patch.dict(sys.modules, {"websockets": fake_ws_mod}),
        patch.object(type(adapter), "_authenticate_websocket", _noop_auth),
        patch.object(type(adapter), "_subscribe_websocket", _noop_subscribe),
    ):
        adapter._ws_ready = asyncio.Event()
        adapter._ws_ready.set()
        adapter._ws_active = True
        task = asyncio.create_task(adapter._websocket_loop())
        await asyncio.sleep(0.1)

    assert CHANNEL in adapter._restricted_channels, (
        "restricted channel should be recorded in _restricted_channels"
    )
    assert CHANNEL not in adapter._channel_state, (
        "channel_state entry should be removed for a restricted channel"
    )
    assert not task.done(), "websocket_loop must not exit/reconnect on a restricted CLOSED"

    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


@pytest.mark.asyncio
async def test_websocket_loop_reconnects_on_non_restricted_closed():
    """A CLOSED frame that is NOT 'restricted' must NOT add the channel to
    _restricted_channels — it is a transient error and the loop should reconnect.
    """
    import sys
    from unittest.mock import patch, MagicMock
    from contextlib import asynccontextmanager

    adapter = _make_adapter(extra={"channels": [CHANNEL]})
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}

    sub_id = "hermes-buzz-0"
    messages = [json.dumps(["CLOSED", sub_id, "error: server shutting down"])]
    idx = 0

    class _FakeWs:
        sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

        def __aiter__(self):
            return self

        async def __anext__(self):
            nonlocal idx
            if idx < len(messages):
                val = messages[idx]
                idx += 1
                return val
            await asyncio.sleep(10)
            return json.dumps(["NOTICE", "stall"])

    @asynccontextmanager
    async def _fake_connect(*_a, **_kw):
        yield _FakeWs()

    async def _noop_auth(self_inner, ws):
        pass

    async def _noop_subscribe(self_inner, ws):
        return {sub_id: CHANNEL}

    fake_ws_mod = MagicMock()
    fake_ws_mod.connect = _fake_connect

    with (
        patch.dict(sys.modules, {"websockets": fake_ws_mod}),
        patch.object(type(adapter), "_authenticate_websocket", _noop_auth),
        patch.object(type(adapter), "_subscribe_websocket", _noop_subscribe),
    ):
        adapter._ws_ready = asyncio.Event()
        adapter._ws_ready.set()
        adapter._ws_active = True
        task = asyncio.create_task(adapter._websocket_loop())
        await asyncio.sleep(0.1)

    assert CHANNEL not in adapter._restricted_channels, (
        "non-restricted CLOSED must not add channel to _restricted_channels"
    )

    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


def test_restricted_channels_skipped_during_subscribe():
    """Channels in _restricted_channels are not re-subscribed on reconnect."""
    adapter = _make_adapter()
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}
    adapter._restricted_channels.add(CHANNEL)

    class _CountingWs:
        sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

    async def _run():
        ws = _CountingWs()
        result = await adapter._subscribe_websocket(ws)
        return ws.sent, result

    sent, subs = asyncio.get_event_loop().run_until_complete(_run())

    assert CHANNEL not in subs.values(), (
        "restricted channel must not appear in subscriptions dict"
    )
    req_channels = [
        frame[2].get("#h", [])
        for frame in sent
        if isinstance(frame, list) and frame[0] == "REQ"
    ]
    assert all(CHANNEL not in ch_list for ch_list in req_channels), (
        "restricted channel must not be sent in any REQ frame"
    )


# ── Fresh-conversation subscription window (#78429) ────────────────────────


@pytest.mark.asyncio
async def test_new_subscription_without_high_water_mark_has_no_since_floor():
    """A conversation adopted mid-run (last_ts == 0) must NOT subscribe with
    `since ≈ now` — that drops the message that created the conversation
    (#78429). It must request from the beginning with a bounded limit."""
    adapter = _make_adapter()
    adapter._channel_state[CHANNEL] = {"chat_type": "dm", "last_ts": 0, "seen": {}}

    class _Ws:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

    ws = _Ws()
    await adapter._send_channel_subscription(ws, "hermes-buzz-dm-1", CHANNEL)
    assert len(ws.sent) == 1
    req_filter = ws.sent[0][2]
    assert "since" not in req_filter, (
        "fresh conversation must not have a since floor (drops the opening message)"
    )
    assert req_filter.get("limit") == _buzz_mod._FETCH_LIMIT
    assert req_filter["#h"] == [CHANNEL]


@pytest.mark.asyncio
async def test_seeded_subscription_resumes_from_high_water_mark():
    """A channel with a real high-water mark keeps the since-resume contract
    (last_ts - 1, same-second overlap de-duped by id)."""
    adapter = _make_adapter()
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 1_700_000_000, "seen": {}}

    class _Ws:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

    ws = _Ws()
    await adapter._send_channel_subscription(ws, "hermes-buzz-0", CHANNEL)
    req_filter = ws.sent[0][2]
    assert req_filter["since"] == 1_699_999_999
    assert "limit" not in req_filter


# ── Membership-rejection phrasing (#97502 composed into #76850) ────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "detail",
    [
        "restricted: not a channel member",
        "not a channel member",
        "auth-required: subscription needs auth",
    ],
)
async def test_closed_membership_phrases_prune_without_reconnect(detail):
    """Every production-observed membership-rejection phrasing (#76850,
    #97502) prunes the subscription instead of tearing down the socket."""
    import sys
    from unittest.mock import patch, MagicMock
    from contextlib import asynccontextmanager

    adapter = _make_adapter(extra={"channels": [CHANNEL]})
    adapter._channel_state[CHANNEL] = {"chat_type": "group", "last_ts": 0, "seen": {}}

    sub_id = "hermes-buzz-0"
    messages = [json.dumps(["CLOSED", sub_id, detail])]
    idx = 0

    class _FakeWs:
        async def send(self, raw):
            pass

        def __aiter__(self):
            return self

        async def __anext__(self):
            nonlocal idx
            if idx < len(messages):
                val = messages[idx]
                idx += 1
                return val
            await asyncio.sleep(10)
            raise StopAsyncIteration

    @asynccontextmanager
    async def _fake_connect(*_a, **_kw):
        yield _FakeWs()

    async def _noop_auth(self_inner, ws):
        pass

    async def _noop_subscribe(self_inner, ws):
        return {sub_id: CHANNEL}

    fake_ws_mod = MagicMock()
    fake_ws_mod.connect = _fake_connect

    with (
        patch.dict(sys.modules, {"websockets": fake_ws_mod}),
        patch.object(type(adapter), "_authenticate_websocket", _noop_auth),
        patch.object(type(adapter), "_subscribe_websocket", _noop_subscribe),
    ):
        adapter._ws_ready = asyncio.Event()
        adapter._ws_ready.set()
        task = asyncio.create_task(adapter._websocket_loop())
        await asyncio.sleep(0.1)

    assert CHANNEL in adapter._restricted_channels
    assert CHANNEL not in adapter._channel_state
    assert not task.done(), "membership rejection must not reconnect the socket"

    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, Exception):
        pass


@pytest.mark.asyncio
async def test_restricted_channel_not_readopted_by_discovery():
    """The live-discovery paths must skip _restricted_channels; otherwise the
    next sweep silently re-adds the channel and re-triggers the rejection
    (the re-adoption hole flagged in the #76850 review)."""
    adapter = _make_adapter()
    adapter._restricted_channels.add(CHANNEL)

    calls = []

    async def scripted_cli(args, *, input_text=None):
        calls.append(list(args))
        if args[:2] == ["dms", "list"]:
            return 0, json.dumps([{"dm_id": CHANNEL}]), ""
        if args[:2] == ["channels", "list"]:
            return 0, json.dumps([{"channel_id": CHANNEL, "name": "DM", "description": ""}]), ""
        return 0, "[]", ""

    adapter._run_cli = scripted_cli
    await adapter._discover_dms(seed=False)
    assert CHANNEL not in adapter._channel_state, (
        "restricted channel must not be re-adopted by discovery"
    )


# ── Rate-limited CLOSED: re-send that one REQ, keep the socket ────────────


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("sub_id", "tag", "value"),
    [("hermes-buzz-1", "#h", "0f0e0d0c-0b0a-4123-8123-cafecafecafe"), (_buzz_mod._WS_MEMBERSHIP_SUB_ID, "#p", SELF_PUBKEY)],
)
async def test_rate_limited_closed_resends_only_that_subscription(sub_id, tag, value):
    """A relay that throttles the subscribe burst answers each suppressed REQ with a
    rate-limited CLOSED. Reconnecting re-sends every REQ into the same quota, so an agent
    in enough conversations reconnect-looped forever: the socket must stay up and only
    the throttled REQ (channel or membership) go out again."""
    other = "0f0e0d0c-0b0a-4123-8123-cafecafecafe"
    adapter = _make_adapter()
    adapter._channel_state = {
        CHANNEL: {"chat_type": "group", "last_ts": 1_700_000_000, "seen": {}},
        other: {"chat_type": "group", "last_ts": 1_700_000_000, "seen": {}},
    }
    subscriptions = {"hermes-buzz-0": CHANNEL, "hermes-buzz-1": other, _buzz_mod._WS_MEMBERSHIP_SUB_ID: None}

    class _Ws:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

    ws = _Ws()
    closed = ["CLOSED", sub_id, "rate-limited: quota exceeded; retry in 1s"]  # the shortest Buzz hint the adapter keeps
    await adapter._handle_ws_message(ws, subscriptions, closed)
    await async_wait_until(lambda: ws.sent, what="the rate-limited REQ to be re-sent")

    assert [frame[:2] for frame in ws.sent] == [["REQ", sub_id]]
    assert ws.sent[0][2][tag] == [value]
    assert set(subscriptions) == {"hermes-buzz-0", "hermes-buzz-1", _buzz_mod._WS_MEMBERSHIP_SUB_ID}
    assert not adapter._restricted_channels
    # Any other non-membership CLOSED still tears the socket down to reconnect.
    with pytest.raises(ConnectionError):
        await adapter._handle_ws_message(ws, subscriptions, ["CLOSED", sub_id, "error: shutting down"])


class _SendRecorder:
    def __init__(self):
        self.sent = []

    async def send(self, raw):
        self.sent.append(json.loads(raw))


def _one_channel_adapter():
    adapter = _make_adapter()
    adapter._channel_state = {CHANNEL: {"chat_type": "group", "last_ts": 1_700_000_000, "seen": {}}}
    return adapter, {"hermes-buzz-0": CHANNEL}


def test_rate_limited_backoff_reads_the_nip01_ms_param_then_the_buzz_hint():
    """NIP-01's four-element CLOSED carries the back-off in milliseconds; Buzz puts
    "retry in <N>s" in the reason. A missing or malformed hint is never "retry now"."""
    backoff = _relay_quota.backoff_seconds
    assert backoff(["CLOSED", "sub-1", "rate-limited: slow down there chief", "2500"]) == 2.5
    assert backoff(["CLOSED", "sub-1", "rate-limited: quota exceeded; retry in 7s"]) == 7
    assert backoff(["CLOSED", "sub-1", "rate-limited: quota exceeded; retry in 0s"]) == 1
    assert backoff(["CLOSED", "sub-1", "rate-limited: slow down"]) == 5
    for malformed in ("0", "-5", "0250", "soon", "", None):
        assert backoff(["CLOSED", "sub-1", "rate-limited: slow down", malformed]) == 5


def test_rate_limited_cooldown_is_shared_and_spreads_the_burst(monkeypatch):
    """Every pending re-send waits out one shared cooldown, which a later, longer denial
    extends (the Buzz client's shared admission pause), and one burst's re-sends do not
    come back as one burst."""
    clock = [100.0]

    async def fake_sleep(seconds):
        clock[0] += seconds

    monkeypatch.setattr(_relay_quota, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(_relay_quota, "asyncio", SimpleNamespace(sleep=fake_sleep))
    quota = _relay_quota.RelayQuota()
    assert quota.deny("sub-1", ["CLOSED", "sub-1", "rate-limited: slow down", "1000"])
    assert quota.deny("sub-2", ["CLOSED", "sub-2", "rate-limited: slow down", "4000"])
    assert quota.until == 104.0, "sub-1's re-send must also wait for sub-2's longer cooldown"
    waited = []
    for _ in range(20):
        clock[0] = 100.0
        asyncio.run(quota.wait())
        waited.append(clock[0] - 100.0)
    assert all(4 <= wait <= 8 for wait in waited)
    assert len(set(waited)) > 1


@pytest.mark.asyncio
async def test_nip01_closed_with_millisecond_param_is_resent_after_it():
    """["CLOSED", sub, "rate-limited: ...", "<ms>"] is NIP-01's standard form. Reading the
    last element as the reason raised ConnectionError("<ms>") and reconnected."""
    adapter, subscriptions = _one_channel_adapter()
    ws = _SendRecorder()
    started = time.monotonic()
    await adapter._handle_ws_message(ws, subscriptions, ["CLOSED", "hermes-buzz-0", "rate-limited: slow down there chief", "250"])
    assert ws.sent == []
    await async_wait_until(lambda: ws.sent, what="the rate-limited REQ to be re-sent")
    assert time.monotonic() - started >= 0.25
    assert [frame[:2] for frame in ws.sent] == [["REQ", "hermes-buzz-0"]]


@pytest.mark.asyncio
async def test_closed_reason_is_matched_by_its_nip01_prefix_not_its_words():
    """A terminal rejection whose human text mentions "rate-limited" is not a rate limit:
    it reconnects like any other CLOSED instead of being re-sent forever."""
    adapter, subscriptions = _one_channel_adapter()
    frame = ["CLOSED", "hermes-buzz-0", "invalid: malformed filter; the words rate-limited appear only in this explanation"]
    with pytest.raises(ConnectionError, match="^invalid:"):
        await adapter._handle_ws_message(_SendRecorder(), subscriptions, frame)
    assert not adapter._ws_resend_tasks
    assert not adapter._ws_quota.retries


@pytest.mark.asyncio
async def test_persistent_quota_denial_stops_after_max_retries_and_reports_degraded(monkeypatch, caplog):
    """A relay with zero capacity refuses every re-send. The adapter re-sends at most
    MAX_RETRIES times, then leaves that subscription closed, warns, and reports Buzz
    degraded: no endless loop inside a healthy-looking socket, and no reconnect."""
    adapter, subscriptions = _one_channel_adapter()
    states = []
    monkeypatch.setattr(adapter, "_write_runtime_status_safe", lambda context, **kw: states.append((kw["platform_state"], kw["error_code"])))
    ws = _SendRecorder()
    denied = ["CLOSED", "hermes-buzz-0", "rate-limited: quota exceeded", "1"]

    with caplog.at_level(logging.WARNING):
        await adapter._handle_ws_message(ws, subscriptions, denied)
        for attempt in range(1, 10):
            await async_wait_until(lambda: not adapter._ws_resend_tasks, what="the pending re-send to finish")
            if len(ws.sent) < attempt:
                break
            await adapter._handle_ws_message(ws, subscriptions, denied)  # zero capacity: refused again

    assert len(ws.sent) == _relay_quota.MAX_RETRIES == 3
    assert states == [("retrying", "buzz_rate_limited")]
    assert "stays closed until the next reconnect" in caplog.text
    assert subscriptions == {"hermes-buzz-0": CHANNEL}
    # A new connection gets a fresh budget.
    await adapter._subscribe_websocket(_SendRecorder())
    assert adapter._ws_quota.retries == {}


@pytest.mark.asyncio
async def test_pending_resend_is_cancelled_when_its_socket_closes(monkeypatch):
    """A re-send scheduled on a socket must not outlive it: the reconnect re-sends every
    subscription anyway, and a stale task would write to a dead socket."""
    adapter, _ = _one_channel_adapter()
    monkeypatch.setattr(adapter, "_write_runtime_status_safe", lambda context, **kw: None)
    frames = [json.dumps(["CLOSED", "hermes-buzz-0", "rate-limited: quota exceeded; retry in 1s"])]  # the reconnect waits this out too
    pending = set()

    async def throttle_then_close():
        if frames:
            return frames.pop()
        pending.update(adapter._ws_resend_tasks)
        raise StopAsyncIteration

    sockets = []

    def fake_connect(*args, **kwargs):
        if sockets:
            raise asyncio.CancelledError()
        sockets.append(_ScriptedWebSocket(throttle_then_close))
        return sockets[0]

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(asyncio.create_task(adapter._websocket_loop()), 10.0)

    assert pending, "the rate-limited CLOSED never scheduled a re-send"
    assert all(task.cancelled() for task in pending)
    assert not adapter._ws_resend_tasks
    assert [frame[1] for frame in sockets[0].sent if frame[0] == "REQ"] == ["hermes-buzz-0", _buzz_mod._WS_MEMBERSHIP_SUB_ID]


@pytest.mark.asyncio
async def test_replacement_connection_waits_out_the_cooldown_before_its_burst(monkeypatch):
    """A socket that closes during a relay cooldown must not reconnect straight into the
    quota: the replacement connection's subscription burst waits for the cooldown too, or
    repeated closes rebuild the reconnect storm in miniature. The first connect stays eager."""
    adapter, _ = _one_channel_adapter()
    monkeypatch.setattr(adapter, "_write_runtime_status_safe", lambda context, **kw: None)
    monkeypatch.setattr(_relay_quota.random, "uniform", lambda a, b: 0.0)
    frames = [json.dumps(["CLOSED", "hermes-buzz-0", "rate-limited: slow down", "1500"])]  # longer than the 1 s backoff
    hang = asyncio.Event()
    req_times = []  # (connection index, time.monotonic()) per REQ sent

    async def throttle_then_close():
        if frames:
            return frames.pop()
        raise StopAsyncIteration

    async def stay_open():
        await hang.wait()
        raise StopAsyncIteration

    sockets = []

    class _TimedSocket(_ScriptedWebSocket):
        async def send(self, raw):
            await super().send(raw)
            if self.sent[-1][0] == "REQ":
                req_times.append((sockets.index(self), time.monotonic()))

    def fake_connect(*args, **kwargs):
        sockets.append(_TimedSocket(stay_open if sockets else throttle_then_close))
        return sockets[-1]

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)
    task = asyncio.create_task(adapter._websocket_loop())
    try:
        await async_wait_until(lambda: sum(index == 1 for index, _ in req_times) == 2, what="the replacement burst")
    finally:
        hang.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert sum(index == 0 for index, _ in req_times) == 2, "the first connect's burst is eager and its re-send died with it"
    replacement_burst = [sent_at for index, sent_at in req_times if index == 1]
    assert min(replacement_burst) >= adapter._ws_quota.until, "the replacement burst went out before the cooldown expired"
    assert [frame[1] for frame in sockets[1].sent if frame[0] == "REQ"] == ["hermes-buzz-0", _buzz_mod._WS_MEMBERSHIP_SUB_ID]


# ── WS periodic discovery (#93557 / #75107) ────────────────────────────────


@pytest.mark.asyncio
async def test_ws_discovery_loop_subscribes_newly_discovered_conversation(monkeypatch):
    """Without a kind-44100 membership event, the WS transport's periodic
    sweep must still find and subscribe a conversation opened mid-session
    (#93557)."""
    adapter = _make_adapter()
    adapter.poll_interval = 0.01

    new_dm = "0f0e0d0c-0b0a-4123-8123-cafecafecafe"

    async def fake_discover(*, seed):
        adapter._channel_state.setdefault(
            new_dm, {"chat_type": "dm", "last_ts": 0, "seen": {}}
        )

    monkeypatch.setattr(adapter, "_discover_dms", fake_discover)
    monkeypatch.setattr(_buzz_mod, "_MIN_POLL_INTERVAL", 0.01)

    class _Ws:
        def __init__(self):
            self.sent = []

        async def send(self, raw):
            self.sent.append(json.loads(raw))

    ws = _Ws()
    subscriptions = {"hermes-buzz-0": CHANNEL}
    task = asyncio.create_task(adapter._ws_discovery_loop(ws, subscriptions))
    try:
        deadline = time.monotonic() + 5.0
        while not ws.sent and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    assert new_dm in subscriptions.values(), "sweep did not subscribe the new conversation"
    req = ws.sent[0]
    assert req[0] == "REQ" and req[2]["#h"] == [new_dm]
    # Fresh conversation: no since floor (#78429 applies here too).
    assert "since" not in req[2]


@pytest.mark.asyncio
async def test_ws_discovery_task_cancelled_when_connection_exits(monkeypatch):
    """The companion discovery task must not outlive its connection."""
    adapter = _make_adapter()
    adapter.poll_interval = 10.0  # sweep never fires; we only test lifecycle
    adapter._channel_state = {CHANNEL: {"chat_type": "group", "last_ts": 1, "seen": {}}}

    started = []
    real_create_task = asyncio.create_task

    def tracking_create_task(coro, **kw):
        t = real_create_task(coro, **kw)
        if "_ws_discovery_loop" in repr(coro):
            started.append(t)
        return t

    monkeypatch.setattr(asyncio, "create_task", tracking_create_task)

    async def closed_anext():
        raise StopAsyncIteration

    sockets = []

    def fake_connect(*args, **kwargs):
        if sockets:
            raise asyncio.CancelledError()
        ws = _ScriptedWebSocket(closed_anext)
        sockets.append(ws)
        return ws

    import websockets as _ws_mod

    monkeypatch.setattr(_ws_mod, "connect", fake_connect)

    task = real_create_task(adapter._websocket_loop())
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 10.0)

    assert started, "discovery task was never started with the connection"
    assert all(t.done() for t in started), "discovery task outlived its connection"
