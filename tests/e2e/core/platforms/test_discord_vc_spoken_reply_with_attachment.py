"""A reply to a spoken Discord voice-channel turn is heard in the call once, attachment or not (#101185).

The runner leaves a non-streamed voice turn's speech to the adapter's auto-TTS (``play_tts`` plays it
in the call). That auto-TTS skipped every reply carrying a ``MEDIA:`` attachment, a proxy for "the
agent already sent its own audio", so a reply with an image or a file was never spoken anywhere.
Real discord.py ``VoiceClient`` (connected), real ``DiscordAdapter`` message pipeline and the real
runner delivery step; only TTS synthesis and the final voice egress are captured. ``tests/gateway``
cannot run this (the Discord extra is outside the unit lane).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytest.importorskip("discord.voice_state")  # the e2e conftest's MagicMock stand-in has no submodules

import discord
from discord.voice_state import ConnectionFlowState

import plugins.platforms.discord.adapter as discord_platform
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from tools import tts_tool

GUILD, TEXT_CHANNEL = 900000000000000001, 900000000000000002


async def _spoken_turn(monkeypatch, tmp_path, reply: str) -> tuple[list[int], int]:
    """Run one spoken turn in a connected call; return (guilds the reply played in, TTS syntheses)."""
    monkeypatch.setattr(discord_platform, "discord", discord)
    monkeypatch.setattr(discord_platform, "DISCORD_AVAILABLE", True)
    adapter = discord_platform.DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._client = MagicMock()
    channel = MagicMock(id=7)
    channel.guild.id = GUILD
    channel._get_voice_client_key.return_value = (GUILD, "guild_id")
    voice_client = discord.VoiceClient(discord.Client(intents=discord.Intents.none()), channel)
    voice_client._connection.state = ConnectionFlowState.connected
    adapter._voice_clients[GUILD] = voice_client
    adapter._voice_text_channels[GUILD] = TEXT_CHANNEL

    played: list[int] = []
    syntheses: list[str] = []

    async def play_in_voice_channel(guild_id, audio_path):
        played.append(guild_id)
        return True

    async def delivered(*_args, **_kw):  # text-channel egress: the text, the image, the voice file
        return SendResult(success=True, message_id="1")

    monkeypatch.setattr(adapter, "play_in_voice_channel", play_in_voice_channel)
    for egress in ("send", "send_image_file", "send_multiple_images", "send_voice"):
        monkeypatch.setattr(adapter, egress, delivered)

    def text_to_speech_tool(text, output_path, **_kw):
        syntheses.append(text)
        Path(output_path).write_bytes(b"\x00" * 64)
        return json.dumps({"success": True, "file_path": output_path})

    monkeypatch.setattr(tts_tool, "text_to_speech_tool", text_to_speech_tool)
    monkeypatch.setattr(tts_tool, "check_tts_requirements", lambda: True)

    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._voice_mode, runner._voice_realtime_controllers = {}, {}
    runner._VOICE_MODE_PATH = tmp_path / "gateway_voice_mode.json"
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _source: adapter, raising=False)
    # What /voice join leaves behind for the bound text channel.
    runner._apply_voice_mode(adapter, f"discord:{TEXT_CHANNEL}", str(TEXT_CHANNEL), "all")

    async def handler(event):  # the agent's turn produced `reply`, not streamed
        return await runner._hmwa_deliver_turn_response(
            event, event.source, SimpleNamespace(session_id="s"), "sk", None,
            {"final_response": reply}, [{"role": "user", "content": event.text}], reply, "", False)

    adapter._message_handler = handler
    # The event _handle_voice_channel_input builds for transcribed speech.
    event = MessageEvent(
        source=SessionSource(platform=Platform.DISCORD, chat_id=str(TEXT_CHANNEL), user_id="42",
                             user_name="alice", chat_type="group"),
        text="show me the chart", message_type=MessageType.VOICE,
        raw_message=SimpleNamespace(guild_id=GUILD, guild=None))
    await adapter._process_message_background(event, "sk")
    return played, len(syntheses)


@pytest.mark.asyncio
async def test_reply_with_an_attachment_is_spoken_in_the_call(monkeypatch, tmp_path):
    chart = tmp_path / "chart.png"
    chart.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    played, syntheses = await _spoken_turn(monkeypatch, tmp_path, f"Here is the chart.\nMEDIA:{chart}")

    assert (played, syntheses) == ([GUILD], 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(("attachment", "expected"), [(None, ([GUILD], 1)), ("reply.ogg", ([], 0))])
async def test_reply_is_never_spoken_twice(monkeypatch, tmp_path, attachment, expected):
    """A plain reply plays once (the adapter's auto-TTS, not also the runner); a reply carrying the
    agent's own audio is not synthesized again."""
    reply = "Here is the answer."
    if attachment:
        (tmp_path / attachment).write_bytes(b"OggS" + b"\x00" * 32)
        reply += f"\nMEDIA:{tmp_path / attachment}"

    assert await _spoken_turn(monkeypatch, tmp_path, reply) == expected
