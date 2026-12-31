"""The adapter builds an event before the gateway authorizes its sender, so a read receipt sent from
there told strangers that the bot is running and reads the room (#159149)."""

import asyncio
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from gateway import run as gateway_run
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.pairing import PairingStore
from gateway.profile_routing import parse_profile_routes
from plugins.platforms.matrix.rooms import receipts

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
    adapter.gateway_runner = runner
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

    authorize = adapter.gateway_runner._authorize_source_prepared

    async def authorize_when_loaded(source):
        if waits:
            await waits.pop()()
        return await authorize(source)
    adapter.gateway_runner._authorize_source_prepared = authorize_when_loaded
    adapter._dm_rooms[ROOM] = True
    hello = {"msgtype": "m.text", "body": "hello"}
    assert await _receipts(adapter, FRIEND, hello, hello) == []
    loaded.set()
    assert await _receipts(adapter, FRIEND) == ["$e0", "$e1"]


IN_THREAD = {"m.relates_to": {"rel_type": "m.thread", "event_id": "$root"}}


@pytest.fixture
def multiplexed(adapter, tmp_path, monkeypatch):
    """The same bot on a gateway that also serves ``ops`` and ``team_b``; nobody is on an allowlist."""
    from agent import secret_scope

    home = tmp_path / "hh"
    served = [("default", home), *((name, home / "profiles" / name) for name in ("ops", "team_b"))]
    for _name, path in served:
        path.mkdir(parents=True)
        (path / ".env").write_text("")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.delenv("MATRIX_ALLOWED_USERS")
    runner = adapter.gateway_runner
    runner.config = GatewayConfig(multiplex_profiles=True)
    runner._primary_profile_name, runner._profile_adapters = "default", {}
    runner.pairing_stores = {name: PairingStore(profile=name) for name in ("default", "ops", "team_b")}
    runner.pairing_store = runner.pairing_stores["default"]
    before = secret_scope.is_multiplex_active()
    secret_scope.set_multiplex_active(True)
    with patch("hermes_cli.profiles.profiles_to_serve", return_value=served), \
            patch("hermes_cli.profiles.get_profile_dir", side_effect=lambda name: home / "profiles" / name), \
            patch("hermes_cli.profiles.profile_exists", return_value=True):
        yield adapter
    secret_scope.set_multiplex_active(before)


async def _settled():
    """Wait for the pending receipts: a multiplexed gateway reads the policy off the loop."""
    while pending := [task for task in receipts._pending if not task.done()]:
        await asyncio.gather(*pending)


@pytest.mark.parametrize(("contents", "read"), [
    pytest.param([{**MENTION, **IN_THREAD}], ["$e0"], id="mention"),
    pytest.param([{**VOICE, **IN_THREAD}, MENTION], ["$e0", "$e1"], id="parked-voice-claim"),
])
@pytest.mark.parametrize("paired_in_routed", [True, False])
@pytest.mark.parametrize(("owner", "route"), [
    pytest.param("default", {"guild_id": "example.org"}, id="server-route"),
    pytest.param("default", {"thread_id": "$root"}, id="thread-route"),
    pytest.param("team_b", {"chat_id": ROOM}, id="secondary-bot-room-route"),
])
@pytest.mark.asyncio
async def test_a_routed_room_asks_the_profile_that_answers_it(
        multiplexed, owner, route, paired_in_routed, contents, read):
    """The gateway looks a routed sender up in the target profile's pairings, not in the bot's own."""
    adapter, runner = multiplexed, multiplexed.gateway_runner
    if owner != "default":
        adapter.set_owner_profile(owner)
        runner.adapters, runner._profile_adapters = {}, {owner: {Platform.MATRIX: adapter}}
    runner.config.profile_routes = parse_profile_routes(
        [{"name": "r", "platform": "matrix", "profile": "ops", "bot_profile": owner, **route}])
    store = runner.pairing_stores["ops" if paired_in_routed else owner]
    assert store.approve_code("matrix", store.generate_code("matrix", FRIEND))
    adapter._dm_rooms[ROOM] = False
    await _receipts(adapter, FRIEND, *contents)
    await _settled()
    assert await _receipts(adapter, FRIEND) == (read if paired_in_routed else [])
    message = adapter.handle_message.await_args.args[0]
    assert runner._is_user_authorized_for_source(message.source) is paired_in_routed


@pytest.mark.asyncio
async def test_a_route_to_an_unserved_profile_gets_no_receipt(multiplexed):
    """The gateway drops these messages, so the sender's pairing with the bot's own profile does not count."""
    runner = multiplexed.gateway_runner
    runner.config.profile_routes = parse_profile_routes(
        [{"name": "r", "platform": "matrix", "profile": "gone", "chat_id": ROOM}])
    store = runner.pairing_store
    assert store.approve_code("matrix", store.generate_code("matrix", FRIEND))
    await _receipts(multiplexed, FRIEND, MENTION)
    await _settled()
    assert await _receipts(multiplexed, FRIEND) == []


@pytest.mark.parametrize("error", [RuntimeError, SystemExit])
@pytest.mark.asyncio
async def test_a_failed_access_check_costs_only_its_own_receipt(adapter, error):
    """An unreachable config backend raises a SystemExit; from a background task that would end the gateway."""
    runner = adapter.gateway_runner
    runner._authorize_source_prepared = AsyncMock(side_effect=[error("config unavailable"), True])
    adapter._dm_rooms[ROOM] = True
    hello = {"msgtype": "m.text", "body": "hello"}
    assert await _receipts(adapter, FRIEND, hello, hello) == ["$e1"]


@pytest.mark.asyncio
async def test_a_slow_receipt_is_finished_before_the_next_is_sent(adapter):
    """Two requests in flight may reach the homeserver in either order, and the marker keeps the last one."""
    finished, first_may_finish = [], asyncio.Event()

    async def mark_read(_room, event_id, *_args, **_kwargs):
        if event_id == "$e0":
            await first_may_finish.wait()
        finished.append(str(event_id))
    adapter._client.set_fully_read_marker.side_effect = mark_read
    adapter._dm_rooms[ROOM] = False
    assert await _receipts(adapter, FRIEND, VOICE, MENTION) == ["$e0"]
    other = adapter.build_source(chat_id="!other:example.org", chat_type="dm", user_id=FRIEND)
    adapter._background_read_receipt(other, "$other")
    assert await _receipts(adapter, FRIEND) == ["$e0", "$other"]  # another room does not wait
    first_may_finish.set()
    assert await _receipts(adapter, FRIEND) == ["$e0", "$other", "$e1"]
    assert finished == ["$other", "$e0", "$e1"]
    assert not adapter._receipt_order  # nothing is kept per room


@pytest.mark.asyncio
async def test_a_stalled_receipt_is_given_up_and_the_next_ones_are_sent(adapter, monkeypatch):
    """A homeserver that accepts a read-marker request and never answers must not hold the room's later ones."""
    finished = []

    async def mark_read(_room, event_id, *_args, **_kwargs):
        if event_id == "$e0":
            await asyncio.Event().wait()
        finished.append(str(event_id))
    adapter._client.set_fully_read_marker.side_effect = mark_read
    adapter._dm_rooms[ROOM] = True
    hello = {"msgtype": "m.text", "body": "hello"}
    assert await _receipts(adapter, FRIEND, hello, hello, hello) == ["$e0"]
    loop = asyncio.get_running_loop()
    clock = loop.time
    monkeypatch.setattr(loop, "time", lambda: clock() + 60)
    for _ in range(3):
        await _receipts(adapter, FRIEND)
    assert finished == ["$e1", "$e2"]
    assert not adapter._receipt_order
