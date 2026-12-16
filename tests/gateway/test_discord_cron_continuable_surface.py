"""Discord honours ``cron_continuable_surface: in_channel`` for continuable cron jobs.

Regression for #143580: the scheduler's D6 gate (``_inchannel_surface_supported``) reads the
adapter's ``supports_inchannel_continuable``, and ``DiscordAdapter`` inherited the base ``False``,
so an ``attach_to_session`` job opened a fresh handoff thread even with ``in_channel`` configured.

Contract under test, driven through ``_deliver_result`` with a real ``DiscordAdapter`` (Discord
I/O stubbed) and keyed with ``build_session_key`` against the source the adapter's own inbound
handler builds for the user's reply:

- ``in_channel`` posts flat to the channel, opens no handoff thread, and auto-opens a reply
  thread anchored on the delivered brief (``create_message_thread``) for continuation;
- the flat seed is the session a native Discord reply from the scheduling user resolves to, and a
  different member's reply does not land in it;
- the companion seed is the session of a thread opened on the brief (chat_id == thread_id);
- the newly seeded flat + companion sessions start hidden until a human reply un-hides them
  (``SessionStore.unhide_session_for_reply``); a pre-existing session is never re-hidden;
- the default ``thread`` surface and a non-capable adapter still open a handoff thread, and the
  default surface without ``attach_to_session`` still delivers direct with no seed.
"""

import asyncio
from concurrent.futures import Future
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from cron.scheduler_delivery import _deliver_result
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.session import SessionStore, build_session_key
from hermes_constants import get_hermes_home

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter

CHANNEL_ID = 123
ORIGIN_USER = 42
BRIEF_MESSAGE_ID = "1500"
HANDOFF_THREAD_ID = "7777"
BOT_USER = SimpleNamespace(id=999)


class FakeTextChannel:
    def __init__(self, channel_id: int = CHANNEL_ID):
        self.id = channel_id
        self.name = "general"
        self.guild = SimpleNamespace(name="Hermes Server")
        self.topic = None

    def history(self, **_kwargs):
        async def _iter():
            return
            yield
        return _iter()


class FakeThread(FakeTextChannel):
    def __init__(self, channel_id: int, parent: FakeTextChannel):
        super().__init__(channel_id)
        self.name = "brief thread"
        self.parent = parent
        self.parent_id = parent.id


class FakeDMChannel:
    pass


@pytest.fixture(autouse=True)
def _discord_env(monkeypatch):
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)
    for var in (
        "DISCORD_REQUIRE_MENTION", "DISCORD_THREAD_REQUIRE_MENTION", "DISCORD_FREE_RESPONSE_CHANNELS",
        "DISCORD_FREE_RESPONSE_AUTO_THREAD", "DISCORD_AUTO_THREAD", "DISCORD_NO_THREAD_CHANNELS",
        "DISCORD_ALLOWED_CHANNELS", "DISCORD_IGNORED_CHANNELS", "DISCORD_HISTORY_BACKFILL",
        "DISCORD_ALLOW_BOTS",
    ):
        monkeypatch.delenv(var, raising=False)


def _adapter(extra: dict) -> DiscordAdapter:
    """A real DiscordAdapter whose Discord I/O is stubbed: the D6 gate reads the real class."""
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake-token", extra=dict(extra)))
    adapter._client = SimpleNamespace(user=BOT_USER)
    adapter._text_batch_delay_seconds = 0
    adapter.send = AsyncMock(return_value=SendResult(success=True, message_id=BRIEF_MESSAGE_ID))
    adapter.create_handoff_thread = AsyncMock(return_value=HANDOFF_THREAD_ID)
    # Discord gives a thread anchored on a message that message's id.
    adapter.create_message_thread = AsyncMock(return_value=BRIEF_MESSAGE_ID)
    adapter._session_store = MagicMock()
    return adapter


def _run_coro(coro, _loop):
    future = Future()
    try:
        future.set_result(asyncio.run(coro))
    except BaseException as exc:  # surface the coroutine's own failure to the caller
        future.set_exception(exc)
    return future


def _deliver(
    adapter: DiscordAdapter, extra: dict, *, attach_to_session: bool = True, stub_mirror: bool = True,
    **job_overrides,
) -> None:
    gateway_config = MagicMock()
    gateway_config.platforms = {
        Platform.DISCORD: PlatformConfig(enabled=True, token="fake-token", extra=dict(extra)),
    }
    loop = MagicMock()
    loop.is_running.return_value = True
    job = {
        "id": "brief-job",
        "name": "Daily Brief",
        "deliver": f"discord:{CHANNEL_ID}",
        "origin": {
            "platform": "discord", "chat_id": str(CHANNEL_ID), "chat_type": "group",
            "user_id": str(ORIGIN_USER), "chat_name": "Hermes Server / #general",
        },
        "attach_to_session": attach_to_session,
        **job_overrides,
    }
    with patch("gateway.config.load_gateway_config", return_value=gateway_config), \
         patch("cron.scheduler.load_config", return_value={"cron": {"wrap_response": False}}), \
         patch("asyncio.run_coroutine_threadsafe", side_effect=_run_coro), \
         (patch("gateway.mirror.mirror_to_session", return_value=True) if stub_mirror else nullcontext()):
        assert _deliver_result(
            job, "Here is today's brief.", adapters={Platform.DISCORD: adapter}, loop=loop) is None


def _seeded_sources(adapter: DiscordAdapter) -> list:
    return [c.args[0] for c in adapter._session_store.get_or_create_session.call_args_list]


def _sent_thread_ids(adapter: DiscordAdapter) -> list:
    adapter.send.assert_awaited()
    return [(c.kwargs.get("metadata") or {}).get("thread_id") for c in adapter.send.await_args_list]


def _inbound_source(adapter: DiscordAdapter, message) -> object:
    """The SessionSource the adapter's own inbound handler builds for ``message``."""
    adapter.handle_message = AsyncMock()
    adapter._auto_create_thread = AsyncMock()
    adapter._fetch_channel_context = AsyncMock(return_value=None)
    asyncio.run(adapter._handle_message(message))
    adapter._auto_create_thread.assert_not_awaited()
    adapter.handle_message.assert_awaited_once()
    return adapter.handle_message.await_args.args[0].source


def _message(*, channel, author_id: int, msg_type, reference=None):
    author = SimpleNamespace(id=author_id, display_name=f"user{author_id}", name=f"user{author_id}", bot=False)
    return SimpleNamespace(
        id=4242, content="what about item 2?", mentions=[BOT_USER], role_mentions=[], attachments=[],
        reference=reference, channel=channel, author=author, type=msg_type, guild=None,
        created_at=None, message_snapshots=[],
    )


IN_CHANNEL = {"cron_continuable_surface": "in_channel"}


def test_in_channel_posts_flat_and_opens_a_reply_thread_on_the_brief():
    adapter = _adapter(IN_CHANNEL)
    _deliver(adapter, IN_CHANNEL)

    adapter.create_handoff_thread.assert_not_awaited()
    adapter.create_message_thread.assert_awaited_once_with(
        str(CHANNEL_ID), BRIEF_MESSAGE_ID, "Hermes — Daily Brief")
    assert adapter.send.await_args.args[0] == str(CHANNEL_ID)
    assert _sent_thread_ids(adapter) == [None]


def test_native_reply_resolves_to_the_flat_seed_and_isolates_other_members():
    adapter = _adapter(IN_CHANNEL)
    _deliver(adapter, IN_CHANNEL)
    flat = [s for s in _seeded_sources(adapter) if s.thread_id is None]
    assert len(flat) == 1
    assert (flat[0].chat_type, flat[0].chat_id, flat[0].user_id) == ("group", str(CHANNEL_ID), str(ORIGIN_USER))

    # Default require_mention + auto_thread: a native reply (reply-ping mentions the bot) stays flat.
    reference = SimpleNamespace(message_id=int(BRIEF_MESSAGE_ID), resolved=None)
    channel = FakeTextChannel()
    reply = _message(channel=channel, author_id=ORIGIN_USER,
                     msg_type=discord_platform.discord.MessageType.reply, reference=reference)
    assert build_session_key(_inbound_source(adapter, reply)) == build_session_key(flat[0])

    other = _message(channel=channel, author_id=ORIGIN_USER + 1,
                     msg_type=discord_platform.discord.MessageType.reply, reference=reference)
    assert build_session_key(_inbound_source(adapter, other)) != build_session_key(flat[0])


def test_thread_opened_on_the_brief_resolves_to_the_companion_seed():
    adapter = _adapter(IN_CHANNEL)
    _deliver(adapter, IN_CHANNEL)
    companion = [s for s in _seeded_sources(adapter) if s.thread_id is not None]
    assert len(companion) == 1
    assert companion[0].chat_id == companion[0].thread_id == BRIEF_MESSAGE_ID

    # Discord gives a thread started from a message that message's id.
    thread = FakeThread(int(BRIEF_MESSAGE_ID), parent=FakeTextChannel())
    in_thread = _message(channel=thread, author_id=ORIGIN_USER,
                         msg_type=discord_platform.discord.MessageType.default)
    assert build_session_key(_inbound_source(adapter, in_thread)) == build_session_key(companion[0])


def test_default_surface_still_opens_a_handoff_thread():
    adapter = _adapter({})
    _deliver(adapter, {})

    adapter.create_handoff_thread.assert_awaited_once()
    assert _sent_thread_ids(adapter) == [HANDOFF_THREAD_ID]
    assert [(s.chat_id, s.thread_id) for s in _seeded_sources(adapter)] == [(HANDOFF_THREAD_ID, HANDOFF_THREAD_ID)]


def test_default_surface_without_attach_to_session_stays_direct():
    adapter = _adapter({})
    _deliver(adapter, {}, attach_to_session=False)

    adapter.create_handoff_thread.assert_not_awaited()
    assert _sent_thread_ids(adapter) == [None]
    assert _seeded_sources(adapter) == []


def test_adapter_without_the_capability_falls_back_to_thread():
    adapter = _adapter(IN_CHANNEL)
    adapter.supports_inchannel_continuable = False
    _deliver(adapter, IN_CHANNEL)

    adapter.create_handoff_thread.assert_awaited_once()
    assert _sent_thread_ids(adapter) == [HANDOFF_THREAD_ID]
    assert all(s.thread_id == HANDOFF_THREAD_ID for s in _seeded_sources(adapter))


def test_in_channel_job_created_in_a_thread_keeps_the_brief_in_that_thread():
    adapter = _adapter(IN_CHANNEL)
    store = adapter._session_store = SessionStore(get_hermes_home() / "sessions", GatewayConfig())
    thread = FakeThread(555, parent=FakeTextChannel())
    message = _message(channel=thread, author_id=ORIGIN_USER,
                       msg_type=discord_platform.discord.MessageType.default)
    session_id = store.get_or_create_session(_inbound_source(adapter, message)).session_id

    origin = {"platform": "discord", "chat_id": "555", "thread_id": "555",
              "chat_type": "thread", "user_id": str(ORIGIN_USER)}
    _deliver(adapter, IN_CHANNEL, stub_mirror=False, deliver="origin", origin=origin)

    assert any("Here is today's brief." in m["content"] for m in store.load_transcript(session_id))
    # The thread's conversation already existed: seeding must never hide it.
    key = build_session_key(_inbound_source(adapter, message))
    assert not store._persistence_for_key(key).sessions.get(session_id).hidden



def _real_store_delivery():
    """An in_channel delivery into a real SessionStore; returns (adapter, store, {surface: (key, id)})."""
    adapter = _adapter(IN_CHANNEL)
    store = adapter._session_store = SessionStore(get_hermes_home() / "sessions", GatewayConfig())
    _deliver(adapter, IN_CHANNEL, stub_mirror=False)

    reference = SimpleNamespace(message_id=int(BRIEF_MESSAGE_ID), resolved=None)
    flat_reply = _message(channel=FakeTextChannel(), author_id=ORIGIN_USER,
                          msg_type=discord_platform.discord.MessageType.reply, reference=reference)
    thread_reply = _message(channel=FakeThread(int(BRIEF_MESSAGE_ID), parent=FakeTextChannel()),
                            author_id=ORIGIN_USER, msg_type=discord_platform.discord.MessageType.default)
    seeded = {}
    for surface, msg in (("flat", flat_reply), ("thread", thread_reply)):
        key = build_session_key(_inbound_source(adapter, msg))
        entry = store.lookup_by_session_key(key)
        assert entry is not None, f"{surface} seed missing for {key}"
        seeded[surface] = (key, entry.session_id)
    return adapter, store, seeded


def _hidden(store, key, session_id) -> bool:
    return bool(store._persistence_for_key(key).sessions.get(session_id).hidden)


def test_in_channel_seeds_flat_and_thread_sessions_hidden_until_reply():
    _adapter_, store, seeded = _real_store_delivery()

    for surface, (key, session_id) in seeded.items():
        assert _hidden(store, key, session_id), f"{surface} seed should start hidden"
        assert any("Here is today's brief." in m["content"] for m in store.load_transcript(session_id))


def test_human_reply_unhides_the_seeded_session():
    _adapter_, store, seeded = _real_store_delivery()
    key, session_id = seeded["thread"]

    assert store.unhide_session_for_reply(key, session_id) is True
    assert not _hidden(store, key, session_id)
    # Idempotent: a second reply finds nothing to unhide.
    assert store.unhide_session_for_reply(key, session_id) is False
    # The other surface stays hidden until its own reply.
    assert _hidden(store, *seeded["flat"])


def test_unhide_for_reply_leaves_the_canonical_bot_chat_hidden():
    from persistence.conversation.sessions import CANONICAL_BOT_CHAT_TITLE

    _adapter_, store, seeded = _real_store_delivery()
    key, session_id = seeded["flat"]
    persistence = store._persistence_for_key(key)
    row = persistence.sessions.get(session_id)
    canonical = SimpleNamespace(**{**{f: getattr(row, f, None) for f in ("session_id", "hidden")},
                                   "title": CANONICAL_BOT_CHAT_TITLE})
    with patch.object(type(persistence.sessions), "get", lambda _self, _sid: canonical):
        assert store.unhide_session_for_reply(key, session_id) is False
    assert _hidden(store, key, session_id)
