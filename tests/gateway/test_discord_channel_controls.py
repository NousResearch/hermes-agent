"""Tests for Discord ignored_channels, require_mention_channels and no_thread_channels config."""

from types import SimpleNamespace
from datetime import datetime, timezone, UTC
from unittest.mock import AsyncMock, MagicMock
import sys

import pytest

from gateway.config import PlatformConfig


def _ensure_discord_mock():
    """Install a mock discord module when discord.py isn't available."""
    if "discord" in sys.modules and hasattr(sys.modules["discord"], "__file__"):
        return

    discord_mod = MagicMock()
    discord_mod.Intents.default.return_value = MagicMock()
    discord_mod.Client = MagicMock
    discord_mod.File = MagicMock
    discord_mod.DMChannel = type("DMChannel", (), {})
    discord_mod.Thread = type("Thread", (), {})
    discord_mod.ForumChannel = type("ForumChannel", (), {})
    discord_mod.ui = SimpleNamespace(View=object, button=lambda *a, **k: (lambda fn: fn), Button=object)
    discord_mod.ButtonStyle = SimpleNamespace(success=1, primary=2, secondary=2, danger=3, green=1, grey=2, blurple=2, red=3)
    discord_mod.Color = SimpleNamespace(orange=lambda: 1, green=lambda: 2, blue=lambda: 3, red=lambda: 4, purple=lambda: 5)
    discord_mod.Interaction = object
    discord_mod.Embed = MagicMock
    discord_mod.app_commands = SimpleNamespace(
        describe=lambda **kwargs: (lambda fn: fn),
        choices=lambda **kwargs: (lambda fn: fn),
        Choice=lambda **kwargs: SimpleNamespace(**kwargs),
    )

    ext_mod = MagicMock()
    commands_mod = MagicMock()
    commands_mod.Bot = MagicMock
    ext_mod.commands = commands_mod

    sys.modules.setdefault("discord", discord_mod)
    sys.modules.setdefault("discord.ext", ext_mod)
    sys.modules.setdefault("discord.ext.commands", commands_mod)


_ensure_discord_mock()

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter


class FakeDMChannel:
    def __init__(self, channel_id: int = 1, name: str = "dm"):
        self.id = channel_id
        self.name = name


class FakeTextChannel:
    def __init__(self, channel_id: int = 1, name: str = "general", guild_name: str = "Hermes Server"):
        self.id = channel_id
        self.name = name
        self.guild = SimpleNamespace(name=guild_name)
        self.topic = None


class FakeThread:
    def __init__(self, channel_id: int = 1, name: str = "thread", parent=None, guild_name: str = "Hermes Server"):
        self.id = channel_id
        self.name = name
        self.parent = parent
        self.parent_id = getattr(parent, "id", None)
        self.guild = getattr(parent, "guild", None) or SimpleNamespace(name=guild_name)
        self.topic = None


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr(discord_platform.discord, "DMChannel", FakeDMChannel, raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", FakeThread, raising=False)

    config = PlatformConfig(enabled=True, token="fake-token")
    adapter = DiscordAdapter(config)
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=999))
    adapter._text_batch_delay_seconds = 0  # disable batching for tests
    adapter.handle_message = AsyncMock()
    return adapter


def make_message(*, channel, content: str, mentions=None):
    author = SimpleNamespace(id=42, display_name="TestUser", name="TestUser")
    return SimpleNamespace(
        id=123,
        content=content,
        mentions=list(mentions or []),
        attachments=[],
        reference=None,
        created_at=datetime.now(UTC),
        channel=channel,
        author=author,
    )


# ── ignored_channels ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_ignored_channel_blocks_even_with_mention(adapter, monkeypatch):
    """Ignored channels take priority — even @mentions are dropped."""
    monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "true")
    monkeypatch.setenv("DISCORD_IGNORED_CHANNELS", "500")

    bot_user = adapter._client.user
    message = make_message(
        channel=FakeTextChannel(channel_id=500),
        content=f"<@{bot_user.id}> hello",
        mentions=[bot_user],
    )
    await adapter._handle_message(message)

    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_non_ignored_channel_processes_normally(adapter, monkeypatch):
    """Channels not in the ignored list process normally."""
    monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "false")
    monkeypatch.setenv("DISCORD_IGNORED_CHANNELS", "500,600")
    monkeypatch.delenv("DISCORD_FREE_RESPONSE_CHANNELS", raising=False)

    # Stub auto-thread creation so this test focuses on ignored-channel
    # routing only — auto-thread failures now correctly skip agent invocation
    # (#20243), which would otherwise mask the assertion below.
    adapter._auto_create_thread = AsyncMock(return_value=FakeThread(channel_id=999))

    message = make_message(channel=FakeTextChannel(channel_id=700), content="hello")
    await adapter._handle_message(message)

    adapter.handle_message.assert_awaited_once()


# ── require_mention_channels ─────────────────────────────────────────


@pytest.fixture
def gated_adapter(adapter, monkeypatch):
    """Mention-free everywhere except channel 500, which is also listed as free-response."""
    for var in ("DISCORD_REQUIRE_MENTION", "DISCORD_THREAD_REQUIRE_MENTION", "DISCORD_FREE_RESPONSE_CHANNELS",
                "DISCORD_IGNORED_CHANNELS", "DISCORD_ALLOWED_CHANNELS", "DISCORD_IGNORE_NO_MENTION",
                "DISCORD_HISTORY_BACKFILL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("DISCORD_AUTO_THREAD", "false")
    adapter.config.extra.update(
        require_mention=False, free_response_channels="500", require_mention_channels=["500"])
    adapter._fetch_channel_context = AsyncMock(return_value="[Recent channel messages]\n[Alice] earlier note")
    return adapter


@pytest.mark.asyncio
@pytest.mark.parametrize("required, channel_id, admitted", [
    (["500"], 500, False),
    ("500, 600", 600, False),
    (["#general"], 500, False),
    ("*", 700, False),
    (["500"], 700, True),
])
async def test_require_mention_channels_gates_only_listed_channels(gated_adapter, required, channel_id, admitted):
    gated_adapter.config.extra["require_mention_channels"] = required
    message = make_message(channel=FakeTextChannel(channel_id=channel_id), content="hello")

    assert await gated_adapter._handle_message(message) is admitted


@pytest.mark.asyncio
async def test_require_mention_channels_wins_over_voice_linked_channel(gated_adapter):
    gated_adapter._voice_text_channels[111] = 500
    message = make_message(channel=FakeTextChannel(channel_id=500), content="hello")

    assert await gated_adapter._handle_message(message) is False


@pytest.mark.asyncio
async def test_mention_in_required_channel_backfills_the_filtered_messages(gated_adapter):
    """The gate drops the messages between mentions, so an inline mention must fetch them (global gating off)."""
    bot_user = gated_adapter._client.user
    message = make_message(
        channel=FakeTextChannel(channel_id=500), content=f"<@{bot_user.id}> catch up", mentions=[bot_user])

    assert await gated_adapter._handle_message(message) is True
    gated_adapter._fetch_channel_context.assert_awaited_once()
    assert "earlier note" in gated_adapter.handle_message.await_args.args[0].channel_context


@pytest.mark.asyncio
@pytest.mark.parametrize("joined, thread_require_mention, admitted", [
    (True, False, True),
    (True, True, False),
    (False, False, False),
])
async def test_joined_threads_in_required_channel_follow_thread_require_mention(
    gated_adapter, joined, thread_require_mention, admitted,
):
    gated_adapter.config.extra["thread_require_mention"] = thread_require_mention
    if joined:
        gated_adapter._threads.mark("501")
    thread = FakeThread(channel_id=501, parent=FakeTextChannel(channel_id=500))

    assert await gated_adapter._handle_message(make_message(channel=thread, content="now do Y")) is admitted


@pytest.mark.parametrize("required, admitted", [("", True), (["500"], False)])
def test_message_to_someone_else_is_dropped_in_required_free_channel(gated_adapter, required, admitted):
    """``free_response_channels`` exempts a third-party mention; ``require_mention_channels`` takes that back."""
    gated_adapter.config.extra["require_mention_channels"] = required
    gated_adapter._is_allowed_user = lambda *_a, **_kw: True
    message = make_message(
        channel=FakeTextChannel(channel_id=500), content="<@820> can you look?",
        mentions=[SimpleNamespace(id=820, bot=False)])
    message.author.bot = False
    message.type = discord_platform.discord.MessageType.default

    assert gated_adapter._discord_message_admission(message, claim=False)[0] is admitted


def test_require_mention_channels_yaml_keeps_auth_extras_and_stays_per_profile(monkeypatch, tmp_path):
    import hermes_yaml as yaml
    from gateway.config import Platform, load_gateway_config

    for var in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_ALL_USERS"):
        monkeypatch.setenv(var, "")  # registers cleanup for what the bridge writes
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    auth = {"allow_from": ["42"], "allowed_roles": ["7"], "allow_all_users": False}

    def load(discord_cfg):
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"platforms": {"discord": {"enabled": True}}, "discord": discord_cfg}), encoding="utf-8")
        return load_gateway_config().platforms[Platform.DISCORD].extra

    listed = load({**auth, "require_mention_channels": ["500"]})
    unlisted = load(auth)  # another profile, loaded after the first in the same process

    assert listed["require_mention_channels"] == ["500"]
    assert not unlisted.get("require_mention_channels")
    for extra in (listed, unlisted):
        assert (extra["allow_from"], extra["allowed_roles"], extra["allow_all_users"]) == ("42", "7", "false")


# ── no_thread_channels ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_no_thread_channel_skips_auto_thread(adapter, monkeypatch):
    """Channels in no_thread_channels should not auto-create threads."""
    monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "false")
    monkeypatch.setenv("DISCORD_NO_THREAD_CHANNELS", "800")
    monkeypatch.delenv("DISCORD_AUTO_THREAD", raising=False)
    monkeypatch.delenv("DISCORD_IGNORED_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_FREE_RESPONSE_CHANNELS", raising=False)

    adapter._auto_create_thread = AsyncMock(return_value=FakeThread(channel_id=999))

    message = make_message(channel=FakeTextChannel(channel_id=800), content="hello")
    await adapter._handle_message(message)

    adapter._auto_create_thread.assert_not_awaited()
    adapter.handle_message.assert_awaited_once()
    event = adapter.handle_message.await_args.args[0]
    assert event.source.chat_type == "group"


# ── auto-thread failure must not silently fall back to inline (#20243) ──


@pytest.mark.asyncio
async def test_auto_thread_failure_skips_agent_and_notifies_user(adapter, monkeypatch):
    """Auto-thread creation failure must not trigger an inline parent-channel reply.

    Before #20243, ``effective_channel = auto_threaded_channel or message.channel``
    silently routed the response back to the parent channel when thread creation
    failed, breaking thread-first Discord workflows. The fix surfaces a short
    visible error to the parent channel and skips agent invocation entirely so
    the user can retry.
    """
    monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "false")
    monkeypatch.setenv("DISCORD_AUTO_THREAD", "true")
    monkeypatch.delenv("DISCORD_NO_THREAD_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_IGNORED_CHANNELS", raising=False)
    monkeypatch.delenv("DISCORD_FREE_RESPONSE_CHANNELS", raising=False)

    adapter._auto_create_thread = AsyncMock(return_value=None)

    channel = FakeTextChannel(channel_id=800)
    channel.send = AsyncMock()
    message = make_message(channel=channel, content="hello")
    await adapter._handle_message(message)

    adapter._auto_create_thread.assert_awaited_once()
    # Agent must NOT be invoked when the routing target failed.
    adapter.handle_message.assert_not_awaited()
    # User gets a visible explanation in the parent channel instead of a silent
    # inline reply.
    channel.send.assert_awaited_once()


# ── config.py bridging ───────────────────────────────────────────────


def test_config_bridges_ignored_channels(monkeypatch, tmp_path):
    """gateway/config.py bridges discord.ignored_channels to env var."""
    import hermes_yaml as yaml
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump({
        "discord": {
            "ignored_channels": ["111", "222"],
        },
    }))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    # Use setenv (not delenv) so monkeypatch registers cleanup even when
    # the var doesn't exist yet — load_gateway_config will overwrite it.
    monkeypatch.setenv("DISCORD_IGNORED_CHANNELS", "")

    from gateway.config import load_gateway_config
    load_gateway_config()

    import os
    assert os.getenv("DISCORD_IGNORED_CHANNELS") == "111,222"
