"""Auto voice replies are a follow-up to the reply text, never a replacement for it.

Under ``voice.auto_tts`` two delivery paths synthesize audio: the base adapter loop for voice
input (``_process_message_background`` -> ``play_tts``) and the runner's detached task for every
other turn (``_spawn_voice_reply_task`` -> ``send_voice``). Both used to start synthesis and the
upload BEFORE the final text went out, so the text waited on TTS (25-80 s) — and when the
adapter's ``play_tts`` raised, the exception left the turn before ``_send_final_text`` and the
chat got the generic failure notice instead of the answer (review on #126895).

Contract pinned here: the text ships first; synthesis and the audio upload start only after it;
a TTS failure (synthesis or playback) never blocks, drops or duplicates the text. Telegram keeps
its caption optimization: a reply that fits the 1024-char caption cap rides along on the first
audio file, so it is not sent twice.
"""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import pytest

from agent.i18n import t
from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import FINAL_TEXT_DELIVERED_ATTR, MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key


class _Adapter(BasePlatformAdapter):
    """Minimal adapter recording every outbound delivery as ``(kind, payload)``."""

    def __init__(self, platform, log):
        super().__init__(PlatformConfig(enabled=True, token="t"), platform)
        self.log = log

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        return None

    async def send(self, chat_id, content, reply_to=None, metadata=None) -> SendResult:
        self.log.append(("text", content))
        return SendResult(success=True, message_id="1")

    async def send_voice(self, chat_id, audio_path, reply_to=None, metadata=None, **_kw):
        self.log.append(("upload", audio_path))
        return SendResult(success=True, message_id="2")

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def stop_typing(self, chat_id, metadata=None) -> None:
        return None

    async def get_chat_info(self, chat_id):
        return {"id": chat_id}


async def _hold_typing(*_a, **_k):
    await asyncio.Event().wait()  # stand-in typing loop; cancelled by the adapter


def _event(platform, message_type=MessageType.TEXT, text="hello") -> MessageEvent:
    return MessageEvent(
        text=text, message_type=message_type, message_id="m1",
        source=SessionSource(platform=platform, chat_id="C1", chat_type="dm"),
    )


def _fake_tts(log, fail=False):
    def tts(*, text, output_path=None, **_kw):
        log.append(("synth", text))
        if fail:
            raise RuntimeError("kokoro down")
        with open(output_path, "wb") as fh:
            fh.write(b"\x00" * 16)
        return json.dumps({"success": True, "file_path": output_path})
    return tts


def _tts_patches(log, *, fail=False, requirements=True):
    return (
        patch("tools.tts_tool.check_tts_requirements", return_value=requirements),
        patch("tools.tts_tool.text_to_speech_tool", _fake_tts(log, fail=fail)),
    )


def _runner(adapter, platform) -> GatewayRunner:
    runner = object.__new__(GatewayRunner)
    runner.adapters = {platform: adapter}
    runner._voice_mode = {}
    runner._background_tasks = set()
    return runner


def _texts(log):
    return [payload for kind, payload in log if kind == "text"]


def _reply_texts(log):
    """Text sends without main's once-per-streak voice failure notice (#151261): that interim
    diagnostic is the adapter's own contract and must follow, never replace, the reply."""
    notice = t("gateway.voice.reply_failed", error="").rstrip()
    return [payload for payload in _texts(log) if not str(payload).startswith(notice)]


def _kinds(log):
    return [kind for kind, _ in log]


async def _voice_turn(adapter, log, *, fail=False, text="reply text", requirements=True):
    """Voice input through the base adapter loop with a plain handler (no runner voice path)."""
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter._keep_typing = _hold_typing
    adapter.set_message_handler(lambda _event: asyncio.sleep(0, result=text))
    event = _event(adapter.platform, MessageType.VOICE)
    req_patch, tts_patch = _tts_patches(log, fail=fail, requirements=requirements)
    with req_patch, tts_patch:
        await adapter._process_message_background(event, build_session_key(event.source))


async def _gateway_turn(adapter, runner, *, text="reply text", streamed=False):
    """Text input through the real runner delivery decision; the adapter sends what it returns."""
    event = _event(adapter.platform)
    adapter._should_auto_tts_for_chat = lambda _chat_id: True
    adapter._keep_typing = _hold_typing

    async def handler(ev):
        delivered = await runner._hmwa_deliver_turn_response(
            ev, ev.source, None, build_session_key(ev.source), 0,
            {}, [{"role": "user", "content": "hello"}], text, "", False)
        return None if streamed else delivered

    adapter.set_message_handler(handler)
    await adapter._process_message_background(event, build_session_key(event.source))


async def _drain(runner):
    await asyncio.wait_for(asyncio.gather(*tuple(runner._background_tasks)), 2)


# ---------------------------------------------------------------- base adapter loop (voice input)

@pytest.mark.asyncio
async def test_base_voice_input_sends_text_before_synthesis_and_upload():
    log = []
    await _voice_turn(_Adapter(Platform.SLACK, log), log)
    assert _kinds(log) == ["text", "synth", "upload"], log


@pytest.mark.asyncio
async def test_base_playback_failure_still_delivers_text_once(caplog):
    """``play_tts`` raising used to leave the turn before ``_send_final_text`` (#126895 review)."""
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    adapter.play_tts = AsyncMock(side_effect=RuntimeError("upload boom"))
    with caplog.at_level("WARNING"):
        await _voice_turn(adapter, log)
    assert _texts(log) == ["reply text"], log
    assert "Auto-TTS playback failed: upload boom" in caplog.text


@pytest.mark.asyncio
async def test_base_synthesis_failure_still_delivers_text_once(caplog):
    log = []
    with caplog.at_level("WARNING"):
        await _voice_turn(_Adapter(Platform.SLACK, log), log, fail=True)
    assert _reply_texts(log) == ["reply text"], log
    assert _texts(log)[-1].startswith(t("gateway.voice.reply_failed", error="").rstrip()), log  # after the text
    assert "upload" not in _kinds(log), log


# ---------------------------------------------------------------- Telegram caption optimization kept

@pytest.mark.asyncio
async def test_telegram_short_reply_rides_the_first_audio_caption():
    """The audio IS the text on Telegram (≤1024 chars): no separate text send, nothing twice."""
    log = []
    adapter = _Adapter(Platform.TELEGRAM, log)
    seen_captions = []

    async def play_tts(chat_id, audio_path, caption=None, metadata=None, **_kw):
        seen_captions.append(caption)
        log.append(("upload", audio_path))
        return SendResult(success=True, message_id="2")

    adapter.play_tts = play_tts
    await _voice_turn(adapter, log)
    assert _kinds(log) == ["synth", "upload"], log
    assert seen_captions == ["reply text"], seen_captions


@pytest.mark.asyncio
async def test_telegram_caption_playback_failure_falls_back_to_a_text_send():
    log = []
    adapter = _Adapter(Platform.TELEGRAM, log)
    adapter.play_tts = AsyncMock(side_effect=RuntimeError("upload boom"))
    await _voice_turn(adapter, log)
    # The caption upload raised (no upload is logged by the mock); the text still went out, once.
    assert _kinds(log) == ["synth", "text"], log
    assert _texts(log) == ["reply text"], log


@pytest.mark.asyncio
async def test_telegram_long_reply_is_sent_before_the_audio():
    """Over the caption cap the text is its own message — and still precedes the audio."""
    log = []
    long_reply = "line\n" * 300
    assert len(long_reply) > 1024
    await _voice_turn(_Adapter(Platform.TELEGRAM, log), log, text=long_reply)
    assert _kinds(log) == ["text", "synth", "upload"], log
    assert _texts(log) == [long_reply.strip()], log  # extraction trims the trailing newline


# ---------------------------------------------------------------- runner's detached voice reply

@pytest.mark.asyncio
async def test_runner_voice_reply_waits_for_the_text_before_synthesis():
    """``create_task`` alone let synthesis start at the first await before the adapter's send."""
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    runner = _runner(adapter, Platform.SLACK)
    req_patch, tts_patch = _tts_patches(log)
    with req_patch, tts_patch:
        await _gateway_turn(adapter, runner)
        await _drain(runner)
    assert _kinds(log) == ["text", "synth", "upload"], log


@pytest.mark.asyncio
async def test_runner_synthesis_never_starts_while_the_text_send_is_pending():
    """Ordering is causal, not incidental: a stalled text send holds synthesis back."""
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    runner = _runner(adapter, Platform.SLACK)
    started, release = asyncio.Event(), asyncio.Event()

    async def slow_send(chat_id, content, reply_to=None, metadata=None):
        started.set()
        await release.wait()
        log.append(("text", content))
        return SendResult(success=True, message_id="1")

    adapter.send = slow_send
    req_patch, tts_patch = _tts_patches(log)
    with req_patch, tts_patch:
        task = asyncio.create_task(_gateway_turn(adapter, runner))
        await asyncio.wait_for(started.wait(), 2)  # the adapter is inside its text send
        for _ in range(5):  # give the parked voice task the floor: it must stay on the gate
            await asyncio.sleep(0)
        assert log == [], log  # nothing synthesized while the text is still in flight
        release.set()
        await asyncio.wait_for(task, 2)
        await _drain(runner)
    assert _kinds(log) == ["text", "synth", "upload"], log


@pytest.mark.asyncio
async def test_runner_tts_failure_still_delivers_text_exactly_once():
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    runner = _runner(adapter, Platform.SLACK)
    req_patch, tts_patch = _tts_patches(log, fail=True)
    with req_patch, tts_patch:
        await _gateway_turn(adapter, runner)
        await _drain(runner)
    assert _reply_texts(log) == ["reply text"], log
    assert _texts(log)[-1].startswith(t("gateway.voice.reply_failed", error="").rstrip()), log  # after the text
    assert "upload" not in _kinds(log), log


@pytest.mark.asyncio
async def test_runner_upload_failure_still_delivers_text_exactly_once():
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    adapter.send_voice = AsyncMock(side_effect=RuntimeError("upload boom"))
    runner = _runner(adapter, Platform.SLACK)
    req_patch, tts_patch = _tts_patches(log)
    with req_patch, tts_patch:
        await _gateway_turn(adapter, runner)
        await _drain(runner)
    assert _reply_texts(log) == ["reply text"], log
    assert _texts(log)[-1].startswith(t("gateway.voice.reply_failed", error="").rstrip()), log  # after the text


@pytest.mark.asyncio
async def test_streamed_turn_releases_the_voice_reply_without_a_text_send():
    """Streaming already delivered the body (handler returns None): audio may start at once."""
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    runner = _runner(adapter, Platform.SLACK)
    req_patch, tts_patch = _tts_patches(log)
    with req_patch, tts_patch:
        await _gateway_turn(adapter, runner, streamed=True)
        await _drain(runner)
    assert _kinds(log) == ["synth", "upload"], log


@pytest.mark.asyncio
async def test_failed_text_send_still_releases_the_voice_reply():
    """The gate is released in the adapter's finally: a raised send must not strand the audio."""
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    runner = _runner(adapter, Platform.SLACK)
    adapter.send_final_ledgered = AsyncMock(side_effect=RuntimeError("platform down"))
    req_patch, tts_patch = _tts_patches(log)
    with req_patch, tts_patch:
        await _gateway_turn(adapter, runner)
        await _drain(runner)
    # The turn's failure notice went out (not the reply), and the best-effort audio was not
    # stranded behind it.
    assert len(_texts(log)) == 1 and _texts(log)[0] != "reply text", log
    assert _kinds(log)[-2:] == ["synth", "upload"], log


@pytest.mark.asyncio
async def test_final_text_gate_is_armed_per_pass_and_released():
    log = []
    adapter = _Adapter(Platform.SLACK, log)
    adapter.set_message_handler(lambda _event: asyncio.sleep(0, result="reply text"))
    event = _event(Platform.SLACK)
    await adapter._process_message_background(event, build_session_key(event.source))
    gate = getattr(event, FINAL_TEXT_DELIVERED_ATTR)
    assert isinstance(gate, asyncio.Event) and gate.is_set()
    assert _texts(log) == ["reply text"], log
