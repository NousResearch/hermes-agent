"""Message-less Discord handoff threads must be public on the wire.

Regression for #95670: discord.py turns an omitted ``type`` on a message-less
``TextChannel.create_thread`` into ``private_thread``, so continuable-cron and
handoff threads were bot-only. The messaging E2E lane owns this
SDK contract; ``tests/gateway`` checks the same calls without the Discord extra.
"""

from __future__ import annotations

import importlib
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import plugins.platforms.discord.adapter as discord_platform
from gateway.config import PlatformConfig


class _RecordingHttp:
    """Stands in for discord.py's HTTP client: records the REST payload, never calls Discord."""

    def __init__(self) -> None:
        self.thread_types: list[Any] = []

    async def start_thread_without_message(self, channel_id: int, **kwargs: Any) -> dict[str, Any]:
        self.thread_types.append(kwargs["type"])
        return {
            "id": "9001", "parent_id": str(channel_id), "owner_id": "1", "name": kwargs["name"],
            "type": kwargs["type"], "last_message_id": None, "rate_limit_per_user": 0,
            "message_count": 0, "member_count": 1,
            "thread_metadata": {"archived": False, "auto_archive_duration": 1440,
                                "archive_timestamp": "2026-01-01T00:00:00+00:00", "locked": False},
        }

    async def start_thread_in_forum(self, channel_id: int, **kwargs: Any) -> dict[str, Any]:
        self.thread_types.append(kwargs.get("type", "forum"))
        raise RuntimeError("recorded; forum post payloads are out of scope here")


@pytest.mark.asyncio
@pytest.mark.parametrize(("channel_type", "wire_types", "thread_id"), [
    (0, [11], "9001"), (15, ["forum"], None),
], ids=["text", "forum"])
async def test_handoff_thread_is_created_public(
    monkeypatch: pytest.MonkeyPatch, channel_type: int, wire_types: list[Any], thread_id: str | None,
) -> None:
    # The parent E2E conftest installs SDK mocks. Require the real messaging
    # extra here: an absent dependency must fail the owning CI lane, never skip.
    with patch.dict(sys.modules):
        for name in tuple(sys.modules):
            if name == "discord" or name.startswith("discord."):
                del sys.modules[name]
        discord = importlib.import_module("discord")
        monkeypatch.setattr(discord_platform, "discord", discord)
        monkeypatch.setattr(discord_platform, "DISCORD_AVAILABLE", True)
        http = _RecordingHttp()
        state = MagicMock(http=http)
        channel_cls = discord.ForumChannel if channel_type == 15 else discord.TextChannel
        channel = channel_cls(state=state, guild=MagicMock(id=1), data={
            "id": "555", "name": "home", "type": channel_type, "position": 0, "guild_id": "1",
            "permission_overwrites": [], "nsfw": False, "parent_id": None,
        })
        adapter = discord_platform.DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
        adapter._client = SimpleNamespace(get_channel=lambda _id: channel, fetch_channel=AsyncMock())

        assert await adapter.create_handoff_thread("555", "Hermes — nightly brief") == thread_id
        # A forum parent takes no ``type`` (its create_thread has none): reaching the
        # forum endpoint proves the call did not die on a TypeError first.
        assert http.thread_types == wire_types
