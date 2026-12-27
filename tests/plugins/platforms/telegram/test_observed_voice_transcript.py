"""A voice message the bot only observed reaches the next addressed turn as words: no agent tool can
hear the cached file its observed line points at."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.session import SessionSource
from plugins.platforms.telegram.adapter import TelegramAdapter

_SOURCE = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="7", user_name="Ana")


async def _observed_row(tmp_path, monkeypatch, name: str, *, voice: bool = True) -> dict:
    """The transcript row the adapter writes for an unaddressed audio attachment."""
    path = tmp_path / name
    path.write_bytes(b"OggS" + name.encode())
    adapter, store = object.__new__(TelegramAdapter), MagicMock()
    monkeypatch.setattr(adapter, "_bot", None, raising=False)
    monkeypatch.setattr(adapter, "_session_store", store, raising=False)
    monkeypatch.setattr(adapter, "_accept_update", MagicMock())
    monkeypatch.setattr(adapter, "_download_observed_media", AsyncMock(
        return_value=("ok", CachedMedia(str(path), "audio/ogg", "audio", name))))
    msg, event = SimpleNamespace(voice=object() if voice else None), MessageEvent(text="", source=_SOURCE)
    await adapter._cache_observed_media(msg, event)
    adapter._observe_unmentioned_group_message(msg, event.message_type, event=event)
    return store.append_to_transcript.call_args.args[1]


async def _addressed_turn(monkeypatch, history: list[dict], *, stt_enabled: bool = True) -> tuple[str, list[str]]:
    heard: list[str] = []

    def transcribe_audio(path, *_args, **_kwargs):
        heard.append(path.rsplit("/", 1)[-1])
        return {"success": True, "transcript": f"words of {heard[-1]}", "provider": "local"}

    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", transcribe_audio)
    runner = object.__new__(GatewayRunner)
    runner.config, runner.adapters = GatewayConfig(stt_enabled=stt_enabled), {}
    runner._session_model_overrides = {}
    event = MessageEvent(text="what did Ana say?", source=_SOURCE)
    text = await runner._prepare_inbound_message_text(event=event, source=_SOURCE, history=history)
    return text or "", heard


@pytest.mark.asyncio
async def test_next_addressed_turn_hears_the_latest_observed_voice_message_once(tmp_path, monkeypatch):
    history = [await _observed_row(tmp_path, monkeypatch, "old.ogg"), await _observed_row(tmp_path, monkeypatch, "new.ogg"),
               {"role": "user", "content": "[Bo|8]\nlol", "observed": True}]
    text, heard = await _addressed_turn(monkeypatch, history)
    assert heard == ["new.ogg"]
    assert "words of new.ogg" in text and text.endswith("what did Ana say?")

    answered = [*history, {"role": "user", "content": text}, {"role": "assistant", "content": "She said…"}]
    text, heard = await _addressed_turn(monkeypatch, answered)
    assert heard == [] and "words of" not in text


@pytest.mark.asyncio
@pytest.mark.parametrize(("voice", "stt_enabled"), [(False, True), (True, False)])
async def test_music_files_and_disabled_stt_spend_no_transcription(tmp_path, monkeypatch, voice, stt_enabled):
    history = [await _observed_row(tmp_path, monkeypatch, "clip.ogg", voice=voice)]
    text, heard = await _addressed_turn(monkeypatch, history, stt_enabled=stt_enabled)
    assert heard == [] and "words of" not in text
