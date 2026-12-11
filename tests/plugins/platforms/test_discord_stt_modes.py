"""Discord mode selection at the real join boundary; external I/O is stubbed."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from plugins.platforms.discord import adapter as discord_adapter
from plugins.platforms.discord.voice_receiver import VoiceReceiver


@pytest.fixture
def joining_adapter(monkeypatch):
    adapter = object.__new__(discord_adapter.DiscordAdapter)
    adapter._client = MagicMock()
    adapter._voice_locks = {}
    adapter._voice_clients = {}
    adapter._voice_receivers = {}
    adapter._voice_listen_tasks = {}
    adapter._voice_text_channels = {}
    adapter._voice_sources = {}
    adapter._voice_timeout_tasks = {}
    adapter._voice_fx_cfg = {}
    adapter._allowed_user_ids = {"42"}
    adapter._reset_voice_timeout = MagicMock()
    adapter._voice_listen_loop = AsyncMock()
    channel = SimpleNamespace(id=70, guild=SimpleNamespace(id=7), connect=AsyncMock())
    channel.connect.return_value = SimpleNamespace(channel=channel, is_connected=lambda: True)
    monkeypatch.setattr(discord_adapter, "DISCORD_AVAILABLE", True)
    monkeypatch.setattr(discord_adapter, "VoiceReceiver", MagicMock())
    return adapter, channel


@pytest.mark.asyncio
async def test_fresh_join_latches_mode_and_repeated_join_keeps_it(joining_adapter, monkeypatch):
    adapter, channel = joining_adapter
    config = {"discord": {"voice_stt": {"mode": "openai_contextual"}}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: config)
    try:
        assert await adapter.join_voice_channel(channel)
        assert getattr(adapter, "_voice_stt_modes", {}).get(7) == "openai_contextual"
        receiver = adapter._voice_receivers[7]
        assert receiver.require_explicit_mapping is True
        config["discord"]["voice_stt"]["mode"] = "configured"
        assert await adapter.join_voice_channel(channel)
        assert adapter._voice_stt_modes[7] == "openai_contextual"
        assert adapter._voice_receivers[7] is receiver
        channel.connect.assert_awaited_once()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
@pytest.mark.parametrize("mode,explicit_mapping", [
    ("configured", False),
    ("openai_contextual", True),
    ("openai_live_high", True),
])
async def test_connected_channel_move_restores_latched_mapping_policy(
    joining_adapter, monkeypatch, mode, explicit_mapping,
):
    adapter, channel = joining_adapter
    existing = channel.connect.return_value
    existing.user = SimpleNamespace(id=999)
    existing.move_to = AsyncMock(side_effect=lambda target: setattr(existing, "channel", target))
    adapter._voice_clients[7] = existing
    adapter._voice_stt_modes = {7: mode}
    receiver = VoiceReceiver(existing, allowed_user_ids={"42"})
    receiver._running = True
    receiver.require_explicit_mapping = explicit_mapping
    receiver.MIN_SPEECH_DURATION = 0
    adapter._voice_receivers[7] = receiver
    receiver.map_ssrc(100, 42)
    receiver._decoders[100] = object()
    receiver._buffer_decoded_pcm(100, b"old channel audio")
    settings = MagicMock(return_value=(
        "openai_contextual" if mode == "configured" else "configured", {},
    ))
    monkeypatch.setattr(discord_adapter, "_read_discord_stt_settings", settings)
    target = SimpleNamespace(id=71, guild=channel.guild, members=[SimpleNamespace(id=42)])

    assert await adapter.join_voice_channel(target)

    existing.move_to.assert_awaited_once_with(target)
    settings.assert_not_called()
    assert adapter._voice_stt_modes[7] == mode
    assert receiver._ssrc_to_user == {}
    assert receiver._ssrc_generation == {}
    assert receiver._decoders == {}
    assert receiver._buffers == {}
    assert receiver._last_packet_time == {}
    assert receiver.drain_stream_chunks() == []
    assert receiver._channel_move_pending is False
    assert receiver.require_explicit_mapping is explicit_mapping

    # Without a new SPEAKING event, only configured mode may infer the sole member.
    receiver._buffer_decoded_pcm(101, b"new channel audio")
    assert receiver.flush_pending() == ([] if explicit_mapping else [(42, b"new channel audio")])
    assert receiver._ssrc_to_user == ({} if explicit_mapping else {101: 42})


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["openai_contextual", "openai_live_high"])
async def test_explicit_mode_refuses_disabled_stt_before_join(joining_adapter, monkeypatch, mode):
    adapter, channel = joining_adapter
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "stt": {"enabled": False}, "discord": {"voice_stt": {"mode": mode}},
    })
    try:
        with pytest.raises(ValueError, match="stt.enabled"):
            await adapter.join_voice_channel(channel)
        channel.connect.assert_not_awaited()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
async def test_foreign_live_base_url_refused_before_any_key_read(joining_adapter, monkeypatch):
    adapter, channel = joining_adapter
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {
        "stt": {"openai": {"base_url": "https://foreign.invalid/v1", "api_key": "synthetic"}},
        "discord": {"voice_stt": {"mode": "openai_live_high"}},
    })
    keys = MagicMock(side_effect=AssertionError("credential read before endpoint validation"))
    monkeypatch.setattr("hermes_cli.config.get_env_value", keys)
    try:
        with pytest.raises(ValueError, match="endpoint"):
            await adapter.join_voice_channel(channel)
        keys.assert_not_called()
        channel.connect.assert_not_awaited()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())
