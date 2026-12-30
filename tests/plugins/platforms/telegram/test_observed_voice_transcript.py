"""A voice message the bot only observed reaches the next addressed turn as words in the observed
context: no agent tool can hear the cached file its observed line points at."""

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import CachedMedia
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner, _build_gateway_agent_history
from gateway.session import SessionSource, SessionStore
from plugins.platforms.telegram.adapter import TelegramAdapter

_SOURCE = SessionSource(platform=Platform.TELEGRAM, chat_id="-100", chat_type="group", user_id="7", user_name="Ana")
_PROMPT = "observed Telegram group context may be provided"


class _Group:
    """One observed group on the real session store; only the download and the STT provider are stand-ins."""

    def __init__(self, tmp_path, monkeypatch, *, stt_enabled: bool = True):
        self.tmp_path, self.monkeypatch, self.heard = tmp_path, monkeypatch, []
        config = GatewayConfig(stt_enabled=stt_enabled)
        self.store = SessionStore(tmp_path / "sessions", config)
        self.runner = object.__new__(GatewayRunner)
        self.runner.config, self.runner.adapters, self.runner.session_store = config, {}, self.store
        self.runner._session_model_overrides = {}
        self.entry = self.store.get_or_create_session(_SOURCE)
        monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", self._transcribe)

    def _transcribe(self, path, *_args, **_kwargs):
        self.heard.append(path.rsplit("/", 1)[-1])
        return {"success": True, "transcript": f"words of {self.heard[-1]}", "provider": "local"}

    def clip(self, name: str, content: str = "") -> str:
        path = self.tmp_path / "cache" / "audio" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"OggS" + (content or name).encode())
        return str(path)

    async def observe(self, name: str, *, voice: bool = True) -> None:
        """An unaddressed audio attachment, through the adapter that writes its transcript row."""
        adapter = object.__new__(TelegramAdapter)
        for attr, value in {"_bot": None, "_session_store": self.store, "_accept_update": MagicMock(),
                            "_telegram_group_observe_shared_source": lambda source: source,
                            "_download_observed_media": AsyncMock(return_value=(
                                "ok", CachedMedia(self.clip(name), "audio/ogg", "audio", "voice.ogg")))}.items():
            self.monkeypatch.setattr(adapter, attr, value, raising=False)
        msg, event = SimpleNamespace(voice=object() if voice else None), MessageEvent(text="", source=_SOURCE)
        await adapter._cache_observed_media(msg, event)
        adapter._observe_unmentioned_group_message(msg, event.message_type, event=event)

    def say(self, role: str, content: str) -> None:
        self.store.append_to_transcript(self.entry.session_id, {"role": role, "content": content})

    async def address(self, text: str = "what did Ana say?", **event) -> tuple[str, str]:
        """An addressed turn → (its own message, the observed context sent beside it)."""
        history = self.store.load_transcript(self.entry.session_id)
        message = await self.runner._prepare_inbound_message_text(
            event=MessageEvent(text=text, source=_SOURCE, channel_prompt=_PROMPT, **event), source=_SOURCE,
            history=history, session_key=self.entry.session_key)
        return message or "", _build_gateway_agent_history(history, channel_prompt=_PROMPT)[1] or ""


@pytest.mark.asyncio
async def test_latest_observed_voice_is_context_and_is_transcribed_once(tmp_path, monkeypatch):
    group = _Group(tmp_path, monkeypatch)
    group.say("user", "@bot a long task")
    await group.observe("old.ogg")
    await group.observe("new.ogg")
    group.say("assistant", "Done.")  # the turn was running when the clips arrived
    for _turn in range(2):  # the second one reads the stored words
        message, context = await group.address()
        assert "words of new.ogg" in context
        assert "words of" not in message  # someone else's speech is never part of the request
        assert group.heard == ["new.ogg"]
        group.say("user", message)
        group.say("assistant", "She said…")


@pytest.mark.asyncio
async def test_words_stay_on_their_own_line_when_the_sandbox_hides_the_cache(tmp_path, monkeypatch):
    """A Docker sandbox without the cache mount leaves every voice note with the same text, no path in it."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TERMINAL_ENV", "docker")
    monkeypatch.setenv("TERMINAL_CONTAINER_PERSISTENT", "False")
    group = _Group(tmp_path, monkeypatch)
    await group.observe("ana.ogg")
    await group.observe("bruno.ogg")
    _message, context = await group.address()
    first, _, second = context.partition("unavailable in this sandbox]")
    assert "words of" not in first and second.count("words of bruno.ogg") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("same_clip", [False, True])
async def test_spoken_reply_only_covers_the_observed_clip_it_carries(tmp_path, monkeypatch, same_clip):
    """A voice reply to the bot carries the asker's own note; a reply to the clip carries the clip itself."""
    group = _Group(tmp_path, monkeypatch)
    await group.observe("ana.ogg")
    own = group.clip("reply.ogg", "ana.ogg" if same_clip else "")
    message, context = await group.address("", media_urls=[own], media_types=["audio/ogg"], reply_to_message_id="5")
    assert "words of reply.ogg" in message
    assert group.heard == (["reply.ogg"] if same_clip else ["reply.ogg", "ana.ogg"])
    assert ("words of ana.ogg" in context) is not same_clip


@pytest.mark.asyncio
@pytest.mark.parametrize(("voice", "stt_enabled"), [(False, True), (True, False)])
async def test_music_files_and_disabled_stt_spend_no_transcription(tmp_path, monkeypatch, voice, stt_enabled):
    group = _Group(tmp_path, monkeypatch, stt_enabled=stt_enabled)
    await group.observe("clip.ogg", voice=voice)
    message, context = await group.address()
    assert group.heard == [] and "words of" not in message + context


@pytest.mark.asyncio
async def test_a_raising_backend_costs_one_attempt_and_never_the_turn(tmp_path, monkeypatch):
    group = _Group(tmp_path, monkeypatch)
    await group.observe("ana.ogg")

    def _raise(path, *_args, **_kwargs):
        group.heard.append(path)
        raise TimeoutError("backend timed out")

    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", _raise)
    for _turn in range(2):
        message, _context = await group.address("what time is it?")
        assert "what time is it?" in message
        group.say("user", message)
        group.say("assistant", "Noon.")
    assert len(group.heard) == 1


@pytest.mark.asyncio
async def test_unavailable_speech_setup_never_costs_the_turn(tmp_path, monkeypatch):
    group = _Group(tmp_path, monkeypatch)
    await group.observe("ana.ogg")
    monkeypatch.setitem(sys.modules, "speech.transcription.transcriber", None)  # its import now fails
    message, _context = await group.address("what time is it?")
    assert "what time is it?" in message
