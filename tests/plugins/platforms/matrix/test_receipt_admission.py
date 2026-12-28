"""The adapter builds an event before the gateway authorizes its sender, so a read receipt sent from
there told strangers that the bot is running and reads the room (#159149)."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway import run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig

ROOM = "!room:example.org"
BOT = "@bot:example.org"
FRIEND, STRANGER = "@friend:example.org", "@stranger:example.org"
VOICE = {"msgtype": "m.audio", "body": "voice message", "url": "mxc://example.org/v",
         "info": {"mimetype": "audio/ogg"}, "org.matrix.msc3245.voice": {}, "m.mentions": {}}
MENTION = {"msgtype": "m.text", "body": BOT, "m.mentions": {"user_ids": [BOT]}}


@pytest.fixture
def adapter(monkeypatch):
    """A Matrix adapter with the runner's real authorization check, admitting FRIEND only."""
    from plugins.platforms.matrix.adapter import MatrixAdapter

    for name in ("MATRIX_ALLOW_ALL_USERS", "GATEWAY_ALLOW_ALL_USERS", "GATEWAY_ALLOWED_USERS",
                 "MATRIX_REQUIRE_MENTION", "MATRIX_FREE_RESPONSE_ROOMS"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MATRIX_ALLOWED_USERS", FRIEND)
    adapter = MatrixAdapter(PlatformConfig(enabled=True, token="syt_test_token", extra={
        "homeserver": "https://matrix.example.org", "user_id": BOT, "auto_thread": "false"}))
    runner = object.__new__(gateway_run.GatewayRunner)
    runner.config, runner.pairing_stores = GatewayConfig(), {}
    runner.pairing_store = SimpleNamespace(is_approved=lambda platform, user_id: False)
    runner.adapters = {Platform.MATRIX: adapter}
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.MATRIX))
    adapter._text_batch_delay_seconds = 0
    adapter._startup_ts = time.time() - 10
    adapter._get_display_name = AsyncMock(return_value="Someone")
    adapter._download_and_cache_media = AsyncMock(return_value="/tmp/voice.ogg")
    adapter.handle_message = AsyncMock()
    adapter._client = SimpleNamespace(set_fully_read_marker=AsyncMock())
    return adapter


async def _receipts(adapter, sender, *contents):
    """Deliver ``contents`` as $e0, $e1, ... and return the event ids marked read."""
    for number, content in enumerate(contents):
        await adapter._on_room_message(SimpleNamespace(
            sender=sender, event_id=f"$e{number}", room_id=ROOM, timestamp=int(time.time() * 1000),
            content=dict(content)))
    for _ in range(5):
        await asyncio.sleep(0)
    return [str(call.args[1]) for call in adapter._client.set_fully_read_marker.await_args_list]


@pytest.mark.parametrize(("sender", "admitted"), [(FRIEND, True), (STRANGER, False)])
@pytest.mark.parametrize(("is_dm", "contents", "read"), [
    pytest.param(True, [{"msgtype": "m.text", "body": "hello"}], ["$e0"], id="dm-text"),
    pytest.param(True, [VOICE], ["$e0"], id="dm-voice"),
    pytest.param(False, [MENTION], ["$e0"], id="room-mention"),
    # The newest event last: the fully-read marker must end on the mention.
    pytest.param(False, [VOICE, MENTION], ["$e0", "$e1"], id="parked-voice-claim"),
])
@pytest.mark.asyncio
async def test_only_an_admitted_sender_gets_a_read_receipt(adapter, sender, admitted, is_dm, contents, read):
    adapter._dm_rooms[ROOM] = is_dm
    assert await _receipts(adapter, sender, *contents) == (read if admitted else [])
    adapter.handle_message.assert_awaited_once()  # the gateway still gets the event and decides


@pytest.mark.asyncio
async def test_receipts_keep_arrival_order_while_the_policy_loads(adapter):
    """The first check waits for a cold profile policy, the next finds it loaded. The fully-read marker
    must still end on the newest event."""
    loaded = asyncio.Event()
    waits = [loaded.wait]

    async def prepare():
        if waits:
            await waits.pop()()
    adapter._authorization_check.prepare = prepare
    adapter._dm_rooms[ROOM] = True
    hello = {"msgtype": "m.text", "body": "hello"}
    assert await _receipts(adapter, FRIEND, hello, hello) == []
    loaded.set()
    assert await _receipts(adapter, FRIEND) == ["$e0", "$e1"]
