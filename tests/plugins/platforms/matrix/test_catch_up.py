"""Offline catch-up contracts for #133265, using the existing fake mautrix."""
import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import PlatformConfig
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.platforms.matrix import adapter as matrix
from plugins.platforms.matrix import adapter_catch_up
from tests.gateway.test_matrix import _make_fake_mautrix

NOW = 1_800_000_000
USER = "@bot:example.org"
ROOM = "!active:example.org"
QUIET = "!quiet:example.org"


def event(index, age=60, kind="m.room.message"):
    return {"event_id": f"$event{index}", "type": kind,
            "origin_server_ts": (NOW - age) * 1000, "sender": "@alice:example.org",
            "content": {"msgtype": "m.text", "body": f"hello {index}"}}


def batch(events, token="s1"):
    return {"next_batch": token, "rooms": {"join": {
        ROOM: {"timeline": {"events": events[::2]}},
        "!other:example.org": {"timeline": {"events": events[1::2]}},
    }}}


@pytest.fixture
def harness(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix.time, "time", lambda: NOW)
    monkeypatch.setattr(matrix, "_create_matrix_session", lambda proxy: MagicMock(close=AsyncMock()))
    for name, module in _make_fake_mautrix().items():
        monkeypatch.setitem(__import__("sys").modules, name, module)
    from mautrix.client import Client
    clients = []

    def make(window=0, responses=None, home=None, check_checkpoint=True, joined_rooms_error=None, inbound=True):
        adapter = matrix.MatrixAdapter(PlatformConfig(enabled=True, token="fixture",
            extra={"homeserver": "https://matrix.example.org", "user_id": USER,
                   "e2ee_mode": "off", "catch_up_window_seconds": window}))
        adapter._encryption = False
        adapter._connect_authenticate = AsyncMock(return_value=True)
        adapter._refresh_dm_cache = AsyncMock()
        adapter._sync_loop = AsyncMock()
        adapter._handle_text_message = AsyncMock()
        if inbound:  # the gateway wires its handler before connect(); cron/`hermes send` adapters have none
            adapter.set_message_handler(AsyncMock())
        original_init = Client.__init__

        class TestClient(Client):
            def __init__(self, **kwargs):
                original_init(self, **kwargs)
                self._catch_errors = AsyncMock()
                self.sync = AsyncMock(side_effect=list(responses or [batch([])]))
                self.get_joined_rooms = AsyncMock(return_value=[ROOM, QUIET], side_effect=joined_rooms_error)
                clients.append(self)

            def handle_sync(self, data):
                # Production _absorb_sync must advance durable state BEFORE any handler runs.
                path = adapter._store_dir / "sync_token.json"
                if window:
                    assert self.sync_store.next_batch == data["next_batch"]
                if window and check_checkpoint and path.exists():
                    assert json.loads(path.read_text(encoding="utf-8-sig"))["next_batch"] == data["next_batch"]
                return [asyncio.create_task(adapter._on_room_message(SimpleNamespace(
                    **raw, room_id=room, timestamp=raw["origin_server_ts"])))
                    for room, info in data.get("rooms", {}).get("join", {}).items()
                    for raw in info.get("timeline", {}).get("events", [])]

        monkeypatch.setattr(__import__("mautrix.client", fromlist=["Client"]), "Client", TestClient)
        scope = set_hermes_home_override(str(home or tmp_path))
        try:
            store = adapter._resolve_store_dir()
        finally:
            reset_hermes_home_override(scope)
        # connect resolves in this same profile scope; do not replace the path resolver.
        return adapter, store, home or tmp_path

    return make, clients


async def connect(adapter, home):
    scope = set_hermes_home_override(str(home))
    try:
        assert await adapter.connect()
    finally:
        reset_hermes_home_override(scope)
    await adapter.disconnect()


def seed(store, user=USER, token="s0", saved_at=NOW - 120):
    store.mkdir(parents=True, exist_ok=True)
    (store / "sync_token.json").write_text(json.dumps({
        "user_id": user, "next_batch": token, "saved_at": saved_at}), encoding="utf-8")


def delivered(adapter):
    return sorted(call.args[2] for call in adapter._handle_text_message.await_args_list)


@pytest.mark.asyncio
async def test_catch_up_window_answers_offline_messages_once(harness):
    """With catch_up_window_seconds set, messages sent while the gateway was down are answered once after
    the restart (older than the window stay dropped), and the next restart re-answers none of them."""
    make, clients = harness
    first, store, home = make(3600, [batch([event(0), event(1, 3601), event(2)])])
    seed(store)
    await connect(first, home)
    assert delivered(first) == ["$event0", "$event2"]
    clients[-1].sync.assert_awaited_once_with(since="s0", timeout=10000, full_state=True)
    assert json.loads((store / "sync_token.json").read_text(encoding="utf-8-sig"))["next_batch"] == "s1"

    second, _, home = make(3600, [batch([event(0), event(2)], token="s2")])
    await connect(second, home)
    clients[-1].sync.assert_awaited_once_with(since="s1", timeout=10000, full_state=True)
    assert delivered(second) == []


@pytest.mark.asyncio
async def test_send_only_connect_leaves_the_offline_backlog_to_the_gateway(harness):
    """A send-only adapter (cron delivery or `hermes send` while the gateway is stopped) neither syncs from nor
    advances the gateway's saved cursor, so the gateway's next start still answers the offline message."""
    make, clients = harness
    sender, store, home = make(3600, [batch([event(0)])], check_checkpoint=False, inbound=False)
    seed(store)
    checkpoint = (store / "sync_token.json").read_text(encoding="utf-8-sig")
    await connect(sender, home)
    clients[-1].sync.assert_awaited_once_with(timeout=10000, full_state=True)
    assert (store / "sync_token.json").read_text(encoding="utf-8-sig") == checkpoint

    gateway, _, home = make(3600, [batch([event(0)], token="s2")])
    await connect(gateway, home)
    clients[-1].sync.assert_awaited_once_with(since="s0", timeout=10000, full_state=True)
    assert delivered(gateway) == ["$event0"]


class RateLimited(Exception):
    """mautrix's MLimitExceeded shape: a 429 with errcode M_LIMIT_EXCEEDED."""
    http_status = 429
    errcode = "M_LIMIT_EXCEEDED"


class BadGateway(Exception):
    """mautrix's shape for a proxy 502 during a homeserver blip."""
    http_status = 502


@pytest.mark.asyncio
async def test_rate_limited_catch_up_keeps_the_cursor(harness, monkeypatch):
    """429s on the catch-up sync back off and retry the same cursor; a throttle outlasting the backoff fails the
    connect with the checkpoint untouched, and the reconnect rides out mixed 429/502s to answer the offline message."""
    waits = []

    async def record_sleep(delay):
        waits.append(delay)

    monkeypatch.setattr(adapter_catch_up, "sleep", record_sleep)
    make, clients = harness
    throttled, store, home = make(3600, [RateLimited() for _ in range(4)])
    seed(store)
    checkpoint = (store / "sync_token.json").read_text(encoding="utf-8-sig")
    scope = set_hermes_home_override(str(home))
    try:
        with pytest.raises(Exception, match="rate-limited"):
            await throttled.connect()
    finally:
        reset_hermes_home_override(scope)
    await throttled.disconnect()
    assert waits == [2, 4, 8]
    assert [call.kwargs.get("since") for call in clients[-1].sync.await_args_list] == ["s0"] * 4
    assert (store / "sync_token.json").read_text(encoding="utf-8-sig") == checkpoint

    retried, _, home = make(3600, [RateLimited(), BadGateway(), BadGateway(), batch([event(0)])])
    await connect(retried, home)
    assert waits == [2, 4, 8, 2, 4, 8]
    assert [call.kwargs.get("since") for call in clients[-1].sync.await_args_list] == ["s0"] * 4
    assert delivered(retried) == ["$event0"]
