"""Discord attachments are fetched only for senders the gateway authorizes.

``DISCORD_ALLOWED_CHANNELS`` alone lets the adapter take in anyone's message in that channel, while the
gateway still refuses the sender. Drives the adapter's live message entry with the real GatewayRunner
authorization; the CDN read and the hand-over to the gateway are stubbed.
"""

from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

import plugins.platforms.discord.adapter as discord_platform
from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.pairing import PairingStore
from gateway.run import GatewayRunner

OWNER, STRANGER, MODERATOR = 1001, 1002, 1003
CHANNEL, MOD_ROLE = 555, 77


@pytest.fixture
def discord_bot(monkeypatch, tmp_path):
    for key in ("DISCORD_ALLOWED_USERS", "DISCORD_ALLOWED_ROLES", "DISCORD_ALLOW_ALL_USERS", "DISCORD_ALLOW_BOTS",
                "GATEWAY_ALLOW_ALL_USERS", "DISCORD_IGNORED_CHANNELS"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("DISCORD_ALLOWED_CHANNELS", str(CHANNEL))
    monkeypatch.setenv("GATEWAY_ALLOWED_USERS", str(OWNER))
    monkeypatch.setenv("DISCORD_AUTO_THREAD", "false")
    monkeypatch.setenv("DISCORD_HISTORY_BACKFILL", "false")
    monkeypatch.setattr("gateway.pairing.PAIRING_DIR", tmp_path / "pairing")
    monkeypatch.setattr(discord_platform.discord, "DMChannel", type("DMChannel", (), {}), raising=False)
    monkeypatch.setattr(discord_platform.discord, "Thread", type("Thread", (), {}), raising=False)

    adapter = discord_platform.DiscordAdapter(PlatformConfig(enabled=True, token="tok-TEST"))
    adapter._client = SimpleNamespace(user=SimpleNamespace(id=999))
    adapter._ready_event.set()
    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.DISCORD: adapter.config})
    runner.adapters = {Platform.DISCORD: adapter}
    runner.pairing_store = PairingStore()
    adapter.gateway_runner = runner
    adapter.set_authorization_check(runner._make_adapter_auth_check(Platform.DISCORD))
    adapter.handle_message = AsyncMock()

    async def post(sender, *, roles=()):
        """One message with an image and a document; returns ``(dispatched event, files read)``."""
        guild = SimpleNamespace(id=1, name="guild", get_member=lambda _uid: None)
        files = [SimpleNamespace(filename=name, content_type=mime, size=4, url=f"https://cdn.invalid/{name}",
                                 read=AsyncMock(return_value=data))
                 for name, mime, data in (("a.png", "image/png", b"\x89PNG\r\n\x1a\n" + bytes(16)),
                                          ("b.txt", "text/plain", b"text"))]
        await adapter._dispatch_discord_message(SimpleNamespace(
            id=sender * 10, content="<@999> see attached", attachments=files, mentions=[], reference=None,
            type=discord_platform.discord.MessageType.default, guild=guild, created_at=datetime.now(UTC),
            channel=SimpleNamespace(id=CHANNEL, name="general", guild=guild, topic=None),
            author=SimpleNamespace(id=sender, name="u", display_name="U", bot=False, guild=guild,
                                   roles=[SimpleNamespace(id=role) for role in roles])))
        return adapter.handle_message.await_args.args[0], sum(f.read.await_count for f in files)

    return post


@pytest.mark.asyncio
async def test_no_file_is_read_for_a_sender_the_gateway_refuses(discord_bot):
    event, files_read = await discord_bot(STRANGER)
    assert files_read == 0
    assert event.media_urls == []
    assert event.source.user_id == str(STRANGER)  # still dispatched: the runner denies or pairs


@pytest.mark.asyncio
async def test_files_of_an_authorized_sender_are_read(discord_bot):
    event, files_read = await discord_bot(OWNER)
    assert files_read == 2
    assert len(event.media_urls) == 2


@pytest.mark.asyncio
async def test_files_of_a_member_with_an_allowed_role_are_read(discord_bot, monkeypatch):
    """The role is checked by the adapter; the gateway takes it from the message's source."""
    monkeypatch.setattr(discord_platform.DiscordAdapter, "_refresh_live_gates", lambda self: setattr(
        self, "_allowed_role_ids", {MOD_ROLE}))
    event, files_read = await discord_bot(MODERATOR, roles=(MOD_ROLE,))
    assert files_read == 2
    assert len(event.media_urls) == 2
