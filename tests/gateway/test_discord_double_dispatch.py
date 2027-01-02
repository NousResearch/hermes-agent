"""Tests for Discord double-dispatch prevention (#51057).

When _auto_create_thread() creates a thread from a user message via
message.create_thread(), Discord fires a second MESSAGE_CREATE event for
the "thread starter message".  That starter message carries
``message.id == thread.id`` and may arrive with ``type=default``
(instead of ``type=21 / thread_starter_message``), so the type filter
does NOT catch it — resulting in two agent runs and two responses.

Fix: after _auto_create_thread succeeds, pre-seed the dedup cache with
``str(thread.id)`` so the duplicate starter-message event is dropped.
"""

from datetime import datetime, timezone, UTC
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import PlatformConfig


# ---------------------------------------------------------------------------
# Discord mock setup
# The tests/gateway/conftest.py already installs a comprehensive discord
# mock at collection time.  We import the adapter AFTER that is done.
# ---------------------------------------------------------------------------

import plugins.platforms.discord.adapter as discord_platform
from plugins.platforms.discord.adapter import DiscordAdapter


# ---------------------------------------------------------------------------
# Fake channel/thread helpers
#
# IMPORTANT: FakeTextChannel must NOT be the same class as discord.DMChannel
# or discord.Thread (those are set up by conftest). We give it a neutral name
# and do NOT monkeypatch discord.DMChannel to it.
# ---------------------------------------------------------------------------

class _TextChannel:
    """Fake Discord text channel (not a DM, not a Thread)."""

    def __init__(self, channel_id: int = 100, name: str = "general",
                 guild_name: str = "Test Server"):
        self.id = channel_id
        self.name = name
        self.guild = SimpleNamespace(name=guild_name, id=1)
        self.topic = None

    def history(self, *, limit, before, after=None, oldest_first=None):
        async def _empty():
            return
            yield
        return _empty()


class _Thread:
    """Fake Discord thread (not a DM, not a top-level channel)."""

    def __init__(self, thread_id: int, name: str = "thread",
                 parent=None, guild_name: str = "Test Server"):
        self.id = thread_id
        self.name = name
        self.parent = parent
        self.parent_id = getattr(parent, "id", None)
        self.guild = getattr(parent, "guild", None) or SimpleNamespace(
            name=guild_name, id=1
        )
        self.topic = None

    def history(self, *, limit, before, after=None, oldest_first=None):
        async def _empty():
            return
            yield
        return _empty()


def _make_message(
    *,
    msg_id: int = 42,
    channel,
    content: str = "hello",
    mentions=None,
    author=None,
    msg_type=None,
    attachments=None,
    reference=None,
    message_snapshots=None,
):
    if author is None:
        author = SimpleNamespace(id=7, display_name="Alice", name="Alice", bot=False)
    return SimpleNamespace(
        id=msg_id,
        content=content,
        mentions=list(mentions or []),
        attachments=list(attachments or []),
        reference=reference,
        message_snapshots=message_snapshots,
        created_at=datetime.now(UTC),
        channel=channel,
        author=author,
        type=(
            msg_type
            if msg_type is not None
            else discord_platform.discord.MessageType.default
        ),
    )


# ---------------------------------------------------------------------------
# Adapter fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def adapter(monkeypatch):
    # Clear relevant env vars so tests are hermetic
    for var in (
        "DISCORD_REQUIRE_MENTION",
        "DISCORD_AUTO_THREAD",
        "DISCORD_NO_THREAD_CHANNELS",
        "DISCORD_FREE_RESPONSE_CHANNELS",
        "DISCORD_ALLOWED_CHANNELS",
        "DISCORD_IGNORED_CHANNELS",
        "DISCORD_HISTORY_BACKFILL",
        "DISCORD_ALLOW_BOTS",
        "DISCORD_IGNORE_NO_MENTION",
    ):
        monkeypatch.delenv(var, raising=False)

    config = PlatformConfig(enabled=True, token="***")
    a = DiscordAdapter(config)
    a._client = SimpleNamespace(user=SimpleNamespace(id=999, bot=True))
    a._text_batch_delay_seconds = 0  # disable batching so dispatch is synchronous
    a.handle_message = AsyncMock()
    return a


# ---------------------------------------------------------------------------
# Thread-starter message duplicate via on_message
# ---------------------------------------------------------------------------

class TestThreadStarterDedup:
    """Pre-seeding dedup with thread.id prevents a second dispatch when the
    thread-starter message arrives as a duplicate MESSAGE_CREATE event."""

    @pytest.mark.asyncio
    async def test_thread_starter_duplicate_dropped(self, adapter, monkeypatch):
        """After _auto_create_thread the thread.id is pre-seeded in dedup.

        Simulates the exact Discord bug: after thread creation, Discord
        fires MESSAGE_CREATE again with message.id == thread.id.  The
        adapter's on_message guard calls _dedup.is_duplicate(str(message.id))
        before dispatching.  With the fix the duplicate is dropped; without
        it there would be two agent runs.
        """
        monkeypatch.setenv("DISCORD_REQUIRE_MENTION", "false")
        monkeypatch.setenv("DISCORD_AUTO_THREAD", "true")

        channel = _TextChannel(channel_id=100)
        thread_id = 55555  # thread.id == starter-message.id on Discord
        fake_thread = _Thread(thread_id=thread_id, parent=channel)

        async def fake_auto_create_thread(message):
            return fake_thread

        monkeypatch.setattr(adapter, "_auto_create_thread", fake_auto_create_thread)

        async def fake_mark_async(tid):  # first yield point after thread creation
            assert str(tid) in adapter._dedup._seen, "dedup pre-seed must precede await mark_async"
        monkeypatch.setattr(adapter._threads, "mark_async", fake_mark_async)

        # 1) Original user message arrives → triggers thread creation + dispatch
        user_msg = _make_message(msg_id=42, channel=channel, content="hello bot")
        await adapter._handle_message(user_msg)

        # One dispatch for the user message
        assert adapter.handle_message.call_count == 1, (
            "Expected handle_message to be called exactly once for the user message"
        )

        # 2) Discord fires a second MESSAGE_CREATE for the thread starter.
        #    Its message.id == thread.id (this is the Discord quirk).
        #    Simulate what on_message does: check _dedup.is_duplicate first.
        #
        #    The fix pre-seeded thread.id via _dedup.is_duplicate(str(thread.id))
        #    inside _handle_message.  That call already marked thread.id as seen.
        #    So this second call with the same id returns True → drop the duplicate.
        starter_msg_id = str(thread_id)
        is_dup = adapter._dedup.is_duplicate(starter_msg_id)
        assert is_dup is True, (
            "Thread starter message (id == thread.id) should be in dedup cache "
            "after _auto_create_thread returns, so the duplicate event is dropped"
        )

        # Confirm: handle_message was only called once total
        assert adapter.handle_message.call_count == 1, (
            "handle_message should only be called once — duplicate starter dropped"
        )
