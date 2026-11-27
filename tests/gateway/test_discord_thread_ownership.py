"""Discord thread ownership and role mentions.

Invariants:
- every thread the bot creates (``/thread``, session handoff and ``/branch``, forum posts) is recorded
  as owned, so ``thread_owner_routing`` keeps those threads mention-free;
- with ``thread_owner_routing`` on, a thread the bot only replied in (a human's or another bot's)
  still needs an @mention, while the default participation mode is unchanged;
- pinging one of the bot's own roles counts as mentioning the bot.
"""

from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import ANY, AsyncMock, Mock

import pytest

import discord  # tests/gateway/conftest.py installs a mock when discord.py is absent

from agent.i18n import t
from gateway.config import Platform, PlatformConfig, load_gateway_config
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.routing.ownership import empty_turn_text, strip_self_mentions

BOT_ID = 99
BOT_ROLE_ID = 4242
OTHER_ROLE_ID = 5151


def _adapter(monkeypatch, tmp_path, **extra) -> DiscordAdapter:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("DISCORD_THREAD_OWNER_ROUTING", raising=False)
    monkeypatch.delenv("DISCORD_THREAD_REQUIRE_MENTION", raising=False)
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="***", extra=extra))
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=BOT_ID, bot=True))
    return adapter


def _thread_message(thread_id, content="hello", guild=None):
    channel = Mock(spec=discord.Thread)
    channel.id = thread_id
    channel.guild = guild
    return SimpleNamespace(channel=channel, content=content, mentions=[], guild=guild)


def _guild_with_bot_roles(*role_ids):
    member = SimpleNamespace(roles=[SimpleNamespace(id=role_id) for role_id in role_ids])
    return SimpleNamespace(get_member=lambda user_id: member if user_id == BOT_ID else None, me=member)


# ── every creation path records ownership ───────────────────────────────────


def _sdk_thread(thread_id):
    thread = Mock(spec=discord.Thread)
    thread.id = thread_id
    return thread


def _thread_with_message(thread_id, message_id, *, attachments=()):
    """What ``ForumChannel.create_thread`` returns: discord.py's own wrapper when installed."""
    if hasattr(discord, "__file__"):
        from discord.channel import ThreadWithMessage
    else:
        ThreadWithMessage = namedtuple("ThreadWithMessage", ["thread", "message"])
    message = Mock(spec=discord.Message)
    message.id = message_id
    message.attachments = attachments
    return ThreadWithMessage(thread=_sdk_thread(thread_id), message=message)


@pytest.mark.asyncio
async def test_text_handoff_thread_is_public_and_owned(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    parent = SimpleNamespace(create_thread=AsyncMock(return_value=_sdk_thread(86001)), send=AsyncMock())
    adapter._client.get_channel = lambda _id: parent

    thread_id = await adapter.create_handoff_thread("123", "handoff")

    assert thread_id == "86001"
    parent.create_thread.assert_awaited_once_with(
        name="handoff", auto_archive_duration=1440, reason="Hermes session handoff",
        type=discord.ChannelType.public_thread,
    )
    parent.send.assert_not_awaited()
    assert "86001" in adapter._owned_threads and "86001" not in adapter._threads
    assert adapter._in_bot_thread(_thread_message(86001))
    adapter.config.extra["thread_owner_routing"] = False
    assert not adapter._in_bot_thread(_thread_message(86001))


@pytest.mark.asyncio
async def test_forum_handoff_posts_a_starter_and_owns_the_nested_thread(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    parent = Mock(spec=discord.ForumChannel)
    parent.create_thread = AsyncMock(return_value=_thread_with_message(86002, 86004))
    adapter._client.get_channel = lambda _id: parent

    thread_id = await adapter.create_handoff_thread("123", "handoff")

    assert thread_id == "86002"
    seed = t("platform.discord.thread.handoff_seed", name="handoff")
    assert seed.strip()
    parent.create_thread.assert_awaited_once_with(
        name="handoff", auto_archive_duration=1440, reason="Hermes session handoff",
        content=seed, allowed_mentions=ANY,
    )
    if hasattr(discord, "__file__"):
        assert parent.create_thread.await_args.kwargs["allowed_mentions"].to_dict()["parse"] == []
    assert "86002" in adapter._owned_threads and "86002" not in adapter._threads
    assert "86004" not in adapter._owned_threads
    assert adapter._in_bot_thread(_thread_message(86002))
    adapter.config.extra["thread_require_mention"] = True
    assert not adapter._in_bot_thread(_thread_message(86002))
    adapter.config.extra["thread_require_mention"] = False
    adapter.config.extra["thread_owner_routing"] = False
    assert not adapter._in_bot_thread(_thread_message(86002))


@pytest.mark.asyncio
async def test_handoff_never_retries_after_discord_created_the_thread(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    # The request succeeded, but the local result cannot be used. Do not create a second thread.
    parent = SimpleNamespace(create_thread=AsyncMock(return_value=SimpleNamespace()), send=AsyncMock())
    adapter._client.get_channel = lambda _id: parent

    thread_id = await adapter.create_handoff_thread("123", "handoff")

    assert thread_id is None
    parent.create_thread.assert_awaited_once()
    parent.send.assert_not_awaited()


@pytest.mark.asyncio
async def test_handoff_seed_message_fallback_thread_is_owned(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    seed = SimpleNamespace(create_thread=AsyncMock(return_value=SimpleNamespace(id=556)))
    parent = SimpleNamespace(
        create_thread=AsyncMock(side_effect=RuntimeError("missing permission")),
        send=AsyncMock(return_value=seed),
    )
    adapter._client.get_channel = lambda _id: parent

    thread_id = await adapter.create_handoff_thread("123", "handoff")

    assert thread_id == "556"
    assert adapter._in_bot_thread(_thread_message(556))


@pytest.mark.asyncio
async def test_slash_thread_is_owned(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    adapter._check_slash_authorization = AsyncMock(return_value=True)
    adapter._defer_unless_expired = AsyncMock(return_value=False)
    adapter._create_thread = AsyncMock(return_value={
        "success": True, "thread_id": "557", "thread_name": "plan", "thread": SimpleNamespace(id=557),
    })

    await adapter._handle_thread_create_slash(SimpleNamespace(), name="plan")

    assert adapter._in_bot_thread(_thread_message(557))


def _forum(thread_id):
    result = _thread_with_message(thread_id, thread_id + 1, attachments=(SimpleNamespace(filename="a.png"),))
    return SimpleNamespace(id=900, create_thread=AsyncMock(return_value=result))


@pytest.mark.asyncio
@pytest.mark.parametrize("post", ["text", "file"])
async def test_forum_post_is_owned_but_not_participated(monkeypatch, tmp_path, post):
    owner_mode = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    if post == "text":
        result = await owner_mode._send_to_forum(_forum(600), "status update")
    else:
        result = await owner_mode._forum_post_file(
            _forum(600), content="report", file=SimpleNamespace(filename="a.png"))
    assert result.success
    assert result.message_id == "601"
    assert result.raw_response["thread_id"] == "600"
    assert owner_mode._in_bot_thread(_thread_message(600))
    assert "601" not in owner_mode._owned_threads

    # Default participation mode keeps its behaviour: a forum post alone is not a joined thread.
    owner_mode.config.extra["thread_owner_routing"] = False
    assert not owner_mode._in_bot_thread(_thread_message(600))


# ── the mention gate ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_owner_routing_needs_a_mention_in_threads_the_bot_only_joined(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    await adapter._threads.mark_async("700")  # the bot answered one @mention in a human's thread

    assert not adapter._in_bot_thread(_thread_message(700))


@pytest.mark.asyncio
async def test_default_mode_still_answers_in_threads_the_bot_joined(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path)
    await adapter._threads.mark_async("701")

    assert adapter._in_bot_thread(_thread_message(701))


@pytest.mark.asyncio
async def test_thread_require_mention_wins_over_ownership(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True, thread_require_mention=True)
    await adapter._register_created_thread("702")

    assert not adapter._in_bot_thread(_thread_message(702))


def test_yaml_thread_owner_routing_reaches_the_adapter(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("DISCORD_THREAD_OWNER_ROUTING", raising=False)
    (tmp_path / "config.yaml").write_text(
        "discord:\n  thread_owner_routing: true\nplatforms:\n  discord:\n    enabled: true\n",
        encoding="utf-8",
    )
    config = load_gateway_config().platforms[Platform.DISCORD]
    assert config.extra.get("thread_owner_routing") is True
    adapter = DiscordAdapter(config)
    assert adapter._discord_thread_owner_routing() is True


# ── a bare mention in someone else's thread is a "join" ─────────────────────


@pytest.mark.asyncio
async def test_bare_mention_joins_a_thread_the_bot_does_not_own(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path, thread_owner_routing=True)
    await adapter._register_created_thread("801")

    def resolve(message):
        return empty_turn_text(message, bare_mention=True, owner_routing=True,
                               owned_threads=adapter._owned_threads, client=adapter._client)

    assert resolve(_thread_message(800)) is not None
    assert resolve(_thread_message(801)) is None
    channel_message = SimpleNamespace(channel=SimpleNamespace(id=802), content="", mentions=[])
    assert resolve(channel_message) is None


# ── role mentions ───────────────────────────────────────────────────────────


def test_pinging_the_bots_own_role_mentions_the_bot(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path)
    guild = _guild_with_bot_roles(BOT_ROLE_ID)
    own_role = _thread_message(900, content=f"<@&{BOT_ROLE_ID}> summarize this", guild=guild)
    other_role = _thread_message(900, content=f"<@&{OTHER_ROLE_ID}> summarize this", guild=guild)

    assert adapter._self_is_explicitly_mentioned(own_role)
    assert adapter._self_is_raw_mentioned(own_role)
    assert not adapter._self_is_explicitly_mentioned(other_role)
    assert strip_self_mentions(adapter._client, own_role, own_role.content) == "summarize this"


def test_role_ping_outside_a_guild_is_not_a_mention(monkeypatch, tmp_path):
    adapter = _adapter(monkeypatch, tmp_path)
    message = SimpleNamespace(channel=SimpleNamespace(id=1), content=f"<@&{BOT_ROLE_ID}> hi", mentions=[])

    assert not adapter._self_is_explicitly_mentioned(message)
