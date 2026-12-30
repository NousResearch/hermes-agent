"""An edit that mentions the bot starts a turn, once, on a message that has not started one.

Every test drives the ``on_message`` / ``on_message_edit`` callbacks that ``connect()`` registers,
through the real ingress path down to the text batcher. ``_Discord`` copies what discord.py does
with an edit: ``before`` is a shallow copy of the cached message, from which ``_handle_message`` has
stripped the mention, the cached message is then updated in place, and ``after`` is a new object.
"""

import asyncio
import copy
from datetime import datetime, timedelta, UTC
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio

import gateway.platforms.helpers as platform_helpers
import plugins.platforms.discord.adapter as discord_platform
from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter

BOT_ID, OTHER_BOT_ID, USER_ID, CHANNEL_ID = 999, 555, 7, 100
MENTION = f"<@{BOT_ID}>"
SENT_AT = datetime(2026, 5, 8, 12, 0, tzinfo=UTC)


class _DMChannel:
    id, name = CHANNEL_ID, "dm"


class _TextChannel:
    def __init__(self):
        self.id, self.name, self.topic = CHANNEL_ID, "general", None
        self.guild = SimpleNamespace(id=1, name="Server")


class _Thread(_TextChannel):
    parent = parent_id = None


class _FakeBot:
    def __init__(self, **_):
        self.user = SimpleNamespace(id=BOT_ID, name="Hermes", bot=True)
        self.application_id = BOT_ID
        self.events = {}
        self.tree = SimpleNamespace(
            command=lambda *a, **k: lambda fn: fn, get_commands=lambda *a, **k: [], sync=AsyncMock(return_value=[]))

    def event(self, fn):
        self.events[fn.__name__] = fn
        return fn

    async def start(self, token):
        await self.events["on_ready"]()

    async def close(self):
        return None


class _Discord:
    """One channel, its message cache, and the callbacks the adapter registered."""

    def __init__(self, adapter, channel):
        self.adapter, self.channel, self.cache = adapter, channel, {}
        self.bot = adapter._client
        self.events = []
        adapter._enqueue_text_event = self.events.append

    def _message(self, message_id, text, *, author, resolve_mentions, edited_at=None):
        known = (self.bot.user, SimpleNamespace(id=OTHER_BOT_ID, bot=True))
        return SimpleNamespace(
            id=message_id, content=text, author=author, channel=self.channel, attachments=[], reference=None,
            mentions=[user for user in known if resolve_mentions and f"<@{user.id}>" in text],
            guild=getattr(self.channel, "guild", None), created_at=SENT_AT, edited_at=edited_at,
            type=discord_platform.discord.MessageType.default)

    async def send(self, text, *, message_id=42, author=None, resolve_mentions=True):
        author = author or SimpleNamespace(id=USER_ID, name="alice", display_name="Alice", bot=False)
        self.cache[message_id] = self._message(message_id, text, author=author, resolve_mentions=resolve_mentions)
        await self.bot.events["on_message"](self.cache[message_id])

    async def edit(self, text, *, message_id=42, minutes=1, resolve_mentions=True):
        """``minutes=None``: Discord's own update (link preview, new thread), which moves no timestamp."""
        before = copy.copy(self.cache[message_id])
        edited_at = before.edited_at if minutes is None else SENT_AT + timedelta(minutes=minutes)
        after = self._message(
            message_id, text, author=before.author, resolve_mentions=resolve_mentions, edited_at=edited_at)
        vars(self.cache[message_id]).update(vars(after))
        await self.bot.events["on_message_edit"](before, after)

    @property
    def turns(self):
        return [event.text for event in self.events]


@pytest_asyncio.fixture
async def make_discord(monkeypatch):
    for name in ("DMChannel", "Thread"):
        monkeypatch.setattr(discord_platform.discord, name, globals()[f"_{name}"], raising=False)
    monkeypatch.setattr(discord_platform.commands, "Bot", _FakeBot)
    monkeypatch.setattr("gateway.status.acquire_scoped_lock", lambda scope, identity, metadata=None: (True, None))
    monkeypatch.setattr("gateway.status_scoped_locks.release_scoped_lock", lambda scope, identity: None)
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", str(USER_ID))
    adapters = []

    async def make(channel=None, **extra):
        adapter = DiscordAdapter(PlatformConfig(
            enabled=True, token="test-token", extra={"auto_thread": False, "history_backfill": False, **extra}))
        adapters.append(adapter)
        assert await adapter.connect() is True
        return _Discord(adapter, channel or _TextChannel())

    yield make
    for adapter in adapters:
        await adapter.disconnect()


@pytest.mark.asyncio
@pytest.mark.parametrize("resolve_mentions", [True, False], ids=["resolved", "raw-token-only"])
async def test_mention_added_by_edit_starts_one_turn(make_discord, resolve_mentions):
    discord = await make_discord()
    await discord.send("some question")
    assert discord.turns == []

    await discord.edit(f"{MENTION} some question", resolve_mentions=resolve_mentions)
    assert discord.turns == ["some question"]

    await discord.edit(f"{MENTION} some question", resolve_mentions=resolve_mentions)  # RESUME replay
    await discord.edit("some question", minutes=2)
    await discord.edit(f"{MENTION} some better question", minutes=3, resolve_mentions=resolve_mentions)
    assert discord.turns == ["some question"]


@pytest.mark.asyncio
@pytest.mark.parametrize("context", ["free-response", "voice-linked", "bot-thread", "mention-not-required", "dm"])
async def test_mention_added_to_an_answered_message_starts_no_second_turn(make_discord, context):
    channel = {"bot-thread": _Thread, "dm": _DMChannel}.get(context, _TextChannel)()
    extra = {"free-response": {"free_response_channels": [str(CHANNEL_ID)]},
             "mention-not-required": {"require_mention": False}}.get(context, {})
    discord = await make_discord(channel, **extra)
    if context == "voice-linked":
        discord.adapter._voice_text_channels[1] = CHANNEL_ID
    if context == "bot-thread":
        await discord.adapter._threads.mark_async(str(CHANNEL_ID))
    await discord.send("some question")
    assert discord.turns == ["some question"]

    await discord.edit(f"{MENTION} some question")

    assert discord.turns == ["some question"]


@pytest.mark.asyncio
@pytest.mark.parametrize("resolve_mentions", [True, False], ids=["resolved", "raw-token-only"])
async def test_correcting_an_answered_mention_starts_no_second_turn(make_discord, monkeypatch, resolve_mentions):
    discord = await make_discord()
    await discord.send(f"{MENTION} origenal", resolve_mentions=resolve_mentions)
    later = platform_helpers.time.time() + 3600  # well past the inbound id cache's lifetime
    monkeypatch.setattr(platform_helpers, "time", SimpleNamespace(time=lambda: later))

    await discord.edit(f"{MENTION} original", minutes=60, resolve_mentions=resolve_mentions)

    assert discord.turns == ["origenal"]


@pytest.mark.asyncio
async def test_what_counts_is_whether_the_original_was_answered_not_the_channel_now(make_discord):
    """The voice link comes and goes between the message and its edit."""
    discord = await make_discord()
    await discord.send("refused before the link", message_id=1)
    discord.adapter._voice_text_channels[1] = CHANNEL_ID
    await discord.send("answered during the link", message_id=2)

    await discord.edit(f"{MENTION} refused before the link", message_id=1)
    del discord.adapter._voice_text_channels[1]
    await discord.edit(f"{MENTION} answered during the link", message_id=2)

    assert discord.turns == ["answered during the link", "refused before the link"]


@pytest.mark.asyncio
async def test_message_readdressed_from_another_bot_starts_a_turn(make_discord):
    """A free-response channel leaves a message for another bot alone. Only a mention in the edit changes that."""
    discord = await make_discord(free_response_channels=[str(CHANNEL_ID)])
    await discord.send(f"<@{OTHER_BOT_ID}> some question")
    await discord.edit("some question")
    assert discord.turns == []

    await discord.edit(f"{MENTION} some question", minutes=2)

    assert discord.turns == ["some question"]


@pytest.mark.asyncio
async def test_discords_own_update_starts_no_turn(make_discord, monkeypatch):
    """A refused mention stays refused when a link preview lands, also after its author was allowed."""
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", "1")
    discord = await make_discord()
    await discord.send(f"{MENTION} see https://example.com")
    discord.adapter._allowed_user_ids = {str(USER_ID)}

    await discord.edit(f"{MENTION} see https://example.com", minutes=None)
    assert discord.turns == []

    await discord.edit(f"{MENTION} read https://example.com")
    assert discord.turns == ["read https://example.com"]


@pytest.mark.asyncio
async def test_edit_passes_the_live_authorization(make_discord):
    discord = await make_discord()
    stranger = SimpleNamespace(id=8, name="mallory", display_name="Mallory", bot=False, roles=[])
    await discord.send("some question", author=stranger)
    await discord.edit(f"{MENTION} some question")
    assert discord.turns == []

    discord.adapter._allowed_role_ids = {5}
    stranger.roles, stranger.guild = [SimpleNamespace(id=5)], discord.channel.guild
    await discord.edit(f"{MENTION} some question", minutes=2)

    assert discord.turns == ["some question"]
    assert discord.events[0].source.role_authorized is True


@pytest.mark.asyncio
async def test_edited_bot_tag_opens_the_continuation_window_and_a_correction_does_not_extend_it(
        make_discord, monkeypatch):
    discord = await make_discord(allow_bots="mentions")
    assert discord.adapter._bot_tag_window_seconds() == 2.0
    clock = [1000.0]
    monkeypatch.setattr(discord_platform, "time", SimpleNamespace(
        monotonic=lambda: clock[0], time=platform_helpers.time.time, perf_counter=lambda: clock[0]))
    peer = SimpleNamespace(id=OTHER_BOT_ID, name="peer", display_name="Peer", bot=True)
    await discord.send("handoff", message_id=1, author=peer)
    await discord.send("too early", message_id=2, author=peer)
    assert discord.turns == []

    await discord.edit(f"{MENTION} handoff", message_id=1)
    clock[0] += 1.5
    await discord.edit(f"{MENTION} handoff, corrected", message_id=1, minutes=2)
    clock[0] += 0.4
    await discord.send("second chunk", message_id=3, author=peer)
    assert discord.turns == ["handoff", "second chunk"]

    clock[0] += 1.5
    await discord.edit(f"{MENTION} handoff, corrected again", message_id=1, minutes=3)
    clock[0] += 0.6
    await discord.send("too late", message_id=4, author=peer)
    assert discord.turns == ["handoff", "second chunk"]


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["thread", "no-thread", "error"])
async def test_edit_while_the_original_opens_its_thread(make_discord, outcome):
    """An edit meanwhile is a correction. A later one starts the turn when the original came to nothing."""
    discord = await make_discord(auto_thread=True)
    opening, release = asyncio.Event(), asyncio.Event()
    thread = _Thread()
    thread.id = 42
    discord.channel.send = AsyncMock()

    async def create_thread(_message):
        opening.set()
        await release.wait()
        if outcome == "error":
            raise OSError("disk full")
        return thread if outcome == "thread" else None

    discord.adapter._auto_create_thread = create_thread
    original = asyncio.create_task(discord.send(f"{MENTION} origenal"))
    await asyncio.wait_for(opening.wait(), timeout=5)
    await asyncio.wait_for(discord.edit(f"{MENTION} original"), timeout=5)
    assert discord.turns == []
    release.set()
    await asyncio.wait_for(asyncio.gather(original, return_exceptions=True), timeout=5)
    assert discord.turns == (["origenal"] if outcome == "thread" else [])

    discord.adapter._auto_create_thread = AsyncMock(return_value=thread)
    await discord.edit(f"{MENTION} original, again", minutes=2)

    assert discord.turns == (["origenal"] if outcome == "thread" else ["original, again"])


@pytest.mark.asyncio
async def test_edit_renews_the_inbound_claim_that_the_recovery_scan_checks(make_discord, monkeypatch):
    """The original's claim has expired by now, and the recovery ledger has not seen the new turn yet."""
    discord = await make_discord()
    await discord.send("some question")
    later = platform_helpers.time.time() + 3600
    monkeypatch.setattr(platform_helpers, "time", SimpleNamespace(time=lambda: later))
    await discord.edit(f"{MENTION} some question", minutes=60)

    recovered = copy.copy(discord.cache[42])
    assert await discord.adapter._dispatch_recovered_message(recovered) is False
    assert discord.turns == ["some question"]


@pytest.mark.asyncio
@pytest.mark.parametrize("observer_fails", [False, True])
async def test_plugins_see_the_edit_as_written_whether_or_not_it_starts_a_turn(
        make_discord, monkeypatch, observer_fails):
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _name: True)
    discord = await make_discord()
    seen = []

    async def observe(event, source):
        seen.append((event["event_type"], event["payload"]["text"]))
        if observer_fails:
            raise RuntimeError("plugin failure")

    discord.adapter.set_platform_event_handler(observe)
    await discord.send("some question")

    await discord.edit("some other question")
    assert discord.turns == []
    await discord.edit(f"{MENTION} some question", minutes=2)

    assert discord.turns == ["some question"]
    assert seen == [("message_edited", "some other question"), ("message_edited", f"{MENTION} some question")]
