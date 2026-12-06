"""A restored voice event has no raw_message; the reply must still play in the voice channel."""

import json
import os
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

GUILD = 1539781321914581154


def _restored_voice_event(platform=Platform.DISCORD):
    # restore_native rebuilds the event from source + event fields, never raw_message.
    source = SessionSource(platform=platform, chat_id="42", user_id="u1", chat_type="group",
                           guild_id=str(GUILD))
    return MessageEvent(text="hi", message_type=MessageType.VOICE, source=source)


def test_guild_resolves_from_source_when_raw_message_missing():
    event = _restored_voice_event()
    assert event.raw_message is None
    assert GatewayRunner._get_guild_id(event) == GUILD


def test_non_discord_scope_is_not_a_guild():
    assert GatewayRunner._get_guild_id(_restored_voice_event(Platform.SLACK)) is None


@pytest.mark.asyncio
async def test_restored_voice_reply_plays_in_voice_channel(monkeypatch):
    def fake_tts(*, text, output_path, **_kwargs):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "wb") as fh:
            fh.write(b"\x00" * 32)
        return json.dumps({"success": True, "file_path": output_path})

    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)
    monkeypatch.setattr("speech.synthesis.text_normalize._strip_markdown_for_tts", lambda t: t)

    adapter = SimpleNamespace(
        send_voice=AsyncMock(),
        play_in_voice_channel=AsyncMock(return_value=True),
        is_in_voice_channel=lambda gid: gid == GUILD,
    )
    runner = object.__new__(GatewayRunner)
    runner.adapters = {Platform.DISCORD: adapter}
    runner._delivery_adapter_for = lambda _source: adapter

    await runner._send_voice_reply(_restored_voice_event(), "hello")

    adapter.play_in_voice_channel.assert_awaited_once()
    assert adapter.play_in_voice_channel.await_args.args[0] == GUILD
    adapter.send_voice.assert_not_awaited()
