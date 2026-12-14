"""A genuine PTB voice update follows the chat's input preference without a second turn."""

import base64
import json
import shutil
import struct
import subprocess
from typing import Any
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageType
from gateway.run import GatewayRunner
from hermes_constants import get_hermes_home
from tests.plugins.test_telegram_update_admission import connected
from tests.waiting import async_wait_until

telegram = pytest.importorskip("telegram")
CODEX_URL = "https://chatgpt.com/backend-api/codex"
ASTRA = "gpt-6.3-astra"
FALLBACK_URL = "https://backup.example.test/v1"
FALLBACK = {"provider": "custom", "model": "backup-audio-model", "api_mode": "codex_responses",
            "base_url": FALLBACK_URL, "api_key": "offline-backup"}


def _update(bot, *, uid, note_size=None, text="/voiceinput on codex", user=88, group=False):
    body = {
        "message_id": uid,
        "date": 1800000000,
        "chat": {"id": -1 if group else user, "type": "supergroup" if group else "private"},
        "from": {"id": user, "is_bot": False, "first_name": "Human"},
    }
    if note_size is not None:
        body["voice"] = {"file_id": "beeps", "file_unique_id": "beeps", "duration": 1,
                         "mime_type": "audio/ogg", "file_size": note_size}
    else:
        body["text"] = text
        if text.startswith("/"):
            body["entities"] = [{"type": "bot_command", "offset": 0, "length": len(text.split()[0])}]
    return telegram.Update.de_json({"update_id": body["message_id"], "message": body}, bot)


@pytest.fixture
def beep_note(tmp_path, monkeypatch):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not shutil.which("ffprobe"):
        pytest.skip("needs ffmpeg and ffprobe for synthetic Ogg/Opus")
    from agent import media_input

    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    clip = tmp_path / "beeps.ogg"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i",
                    "aevalsrc=0.5*sin(2*PI*440*t)*lt(mod(t\\,0.18)\\,0.06)*"
                    "(lt(t\\,0.49)+between(t\\,0.69\\,0.99)):s=16000:d=1",
                    "-c:a", "libopus", str(clip)], check=True, stdin=subprocess.DEVNULL)
    raw = clip.read_bytes()
    file = AsyncMock(file_path="voice/beeps.ogg")
    file.download_as_bytearray.return_value = bytearray(raw)
    download = AsyncMock(return_value=file)
    monkeypatch.setattr(telegram.Voice, "get_file", download)
    return raw, download


@pytest.fixture
def codex_wire(monkeypatch):
    """Real Responses converter, stream/runtime and SDK. Replace HTTP only."""
    from run_agent import AIAgent

    requests = []
    fail_primary = set()
    response: dict[str, Any] = {"id": "response-fixture", "object": "response", "created_at": 0,
                "status": "completed", "model": ASTRA, "output": [
                    {"type": "message", "id": "message-fixture", "role": "assistant", "status": "completed",
                     "content": [{"type": "output_text", "text": "Offline reply", "annotations": []}]},
                ]}
    [output] = response["output"]

    def respond(request):
        assert request.url.path.endswith("/responses")
        requests.append((str(request.url), json.loads(request.content)))
        if request.url.host in fail_primary:
            return httpx.Response(404, json={"error": {"message": "The model does not exist", "code": "model_not_found"}})
        events = [
            {"type": "response.output_item.done", "output_index": 0, "item": output},
            {"type": "response.completed", "response": response},
        ]
        content = "".join(f"data: {json.dumps(event)}\n\n" for event in events)
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=content + "data: [DONE]\n\n")

    def http_client(*_args, **_kwargs):
        return httpx.Client(transport=httpx.MockTransport(respond))

    monkeypatch.setattr(AIAgent, "_build_keepalive_http_client", staticmethod(http_client))
    return requests, fail_primary


def _runner(tmp_path, adapter, monkeypatch, route, *, fallback=False, voice_chat=False, video=False):
    from gateway import run

    home = get_hermes_home()
    monkeypatch.setattr(run, "_hermes_home", home)
    auxiliary: dict[str, Any] = {"title_generation": {"enabled": False}}
    if voice_chat:
        auxiliary["voice_chat"] = FALLBACK
    cfg: dict[str, Any] = {"model": {"default": ASTRA, "provider": "openai-codex", "supports_audio": True},
                          "auxiliary": auxiliary}
    if video:
        cfg["agent"] = {"video_input_mode": "native"}
        cfg["model"]["supports_vision"] = True
    if fallback:
        cfg["fallback_providers"] = [FALLBACK]
    home.joinpath("config.yaml").write_text(
        json.dumps(cfg), encoding="utf-8",
    )
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", platforms={Platform.TELEGRAM: adapter.config}))
    runner.adapters[Platform.TELEGRAM] = adapter
    monkeypatch.setattr(adapter, "send", AsyncMock())
    monkeypatch.setattr(runner, "_resolve_session_agent_runtime", lambda **_: (ASTRA, dict(route)))
    stt = Mock(return_value={"success": True, "transcript": "transcribed words", "provider": "offline-fixture"})
    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", stt)
    return runner, stt


def _route():
    return {"provider": "openai-codex", "requested_provider": "openai-codex", "api_mode": "codex_responses",
            "base_url": CODEX_URL, "api_key": "offline-fixture"}


def _audio_parts(payload):
    return [part for item in payload["input"] if isinstance(item.get("content"), list)
            for part in item["content"] if part.get("type") == "input_audio"]


def _beep_peaks(payload):
    [part] = _audio_parts(payload)
    header, encoded = part["audio_url"].split(",", 1)
    assert header == "data:audio/mpeg;base64"
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    pcm = subprocess.run([ffmpeg, "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ar", "16000", "-ac", "1", "pipe:1"],
                         input=base64.b64decode(encoded, validate=True), capture_output=True, check=True).stdout
    samples = [x[0] for x in struct.iter_unpack("<h", pcm)]
    return [max(abs(x) for x in samples[int(t * 16000):int((t + 0.025) * 16000)])
            for t in (0.02, 0.20, 0.38, 0.58, 0.73, 0.92)]


async def _send(app, delivered, runner, **kwargs):
    await app.process_update(_update(app.bot, **kwargs))
    await async_wait_until(lambda: bool(delivered))
    return await runner._primary_message_handler()(delivered.pop())


@pytest.mark.asyncio
async def test_opted_in_telegram_voice_note_reaches_first_model_turn(monkeypatch, tmp_path, beep_note, codex_wire):
    raw, download = beep_note
    captured, _ = codex_wire
    async with connected(monkeypatch) as (adapter, app, delivered):
        route = _route()
        runner, stt = _runner(tmp_path, adapter, monkeypatch, route, voice_chat=True)
        disclosure = await _send(app, delivered, runner, uid=1, text="/voiceinput")
        assert disclosure and "is off" in disclosure and "OpenAI Codex" in disclosure and "usage" in disclosure
        consent = await _send(app, delivered, runner, uid=2)
        assert consent and "is on" in consent and "/voiceinput off" in consent
        await app.process_update(_update(app.bot, uid=3, note_size=len(raw)))
        note = delivered.pop()
        assert note.message_type == MessageType.VOICE
        download.assert_awaited_once()
        assert await runner._primary_message_handler()(note) == "Offline reply"
        stt.assert_not_called()
        [(url, payload)] = captured
        assert url == f"{CODEX_URL}/responses" and payload["model"] == ASTRA
        assert [p > 1000 for p in _beep_peaks(payload)] == [True, True, True, False, True, True]
        # A later route on the same session gets neither the previous bytes nor new direct audio.
        route.update(provider="custom", requested_provider="custom", base_url=FALLBACK_URL)
        assert await _send(app, delivered, runner, uid=4, text="follow-up") == "Offline reply"
        assert captured[-1][0] == f"{FALLBACK_URL}/responses" and not _audio_parts(captured[-1][1])
        assert await _send(app, delivered, runner, uid=5, note_size=len(raw)) == "Offline reply"
        assert not _audio_parts(captured[-1][1]) and "audio was not attached" in str(adapter.send.await_args_list)
        stt.assert_not_called()


@pytest.mark.asyncio
async def test_codex_failure_retries_same_turn_on_other_provider_without_the_recording(monkeypatch, tmp_path, beep_note, codex_wire):
    raw, _ = beep_note
    captured, fail_primary = codex_wire
    fail_primary.add("chatgpt.com")
    async with connected(monkeypatch) as (adapter, app, delivered):
        runner, stt = _runner(tmp_path, adapter, monkeypatch, _route(), fallback=True)
        await _send(app, delivered, runner, uid=1)
        assert await _send(app, delivered, runner, uid=2, note_size=len(raw)) == "Offline reply"
        stt.assert_not_called()
        [(primary_url, primary), (backup_url, backup)] = captured
        assert primary_url == f"{CODEX_URL}/responses" and _audio_parts(primary)
        assert backup_url == f"{FALLBACK_URL}/responses" and not _audio_parts(backup)
        assert "audio was not attached" in str(adapter.send.await_args_list)


@pytest.mark.asyncio
async def test_voice_input_default_authorization_isolation_and_revocation(monkeypatch, tmp_path, beep_note, codex_wire):
    raw, download = beep_note
    captured, _ = codex_wire
    async with connected(monkeypatch) as (adapter, app, delivered):
        runner, stt = _runner(tmp_path, adapter, monkeypatch, _route())
        # An unauthorized command and note do not reach the gateway, even with valid SDK objects.
        await app.process_update(_update(app.bot, uid=1, user=99))
        await app.process_update(_update(app.bot, uid=2, user=99, note_size=len(raw)))
        assert delivered == []
        download.assert_not_awaited()
        assert await _send(app, delivered, runner, uid=3, note_size=len(raw)) == "Offline reply"
        stt.assert_called_once()
        assert not _audio_parts(captured[-1][1]) and "transcribed words" in str(captured[-1][1]["input"])
        await _send(app, delivered, runner, uid=4)
        # A different authorized DM does not inherit consent.
        monkeypatch.setenv("TELEGRAM_ALLOWED_USERS", "88,99")
        assert await _send(app, delivered, runner, uid=5, user=99, note_size=len(raw)) == "Offline reply"
        assert not _audio_parts(captured[-1][1])
        assert await _send(app, delivered, runner, uid=6, note_size=len(raw)) == "Offline reply"
        assert _audio_parts(captured[-1][1])
        off = await _send(app, delivered, runner, uid=7, text="/voiceinput off")
        assert off and "is off" in off
        assert await _send(app, delivered, runner, uid=8, note_size=len(raw)) == "Offline reply"
        assert not _audio_parts(captured[-1][1]) and "transcribed words" in str(captured[-1][1]["input"])
        assert stt.call_count == 3


@pytest.mark.asyncio
async def test_group_and_another_receiving_bot_cannot_reuse_dm_consent(monkeypatch, tmp_path):
    async with connected(monkeypatch, extra={"group_allowed_chats": ["-1"]}) as (first, app, delivered):
        runner, _ = _runner(tmp_path, first, monkeypatch, _route())
        refusal = await _send(app, delivered, runner, uid=1, group=True, text="/voiceinput@offline_bot on codex")
        assert refusal and "only in a private chat" in refusal
        assert "is on" in (await _send(app, delivered, runner, uid=2) or "")
        async with connected(monkeypatch, bot_id=112) as (second, other_app, other_delivered):
            runner.adapters[Platform.TELEGRAM] = second
            status = await _send(other_app, other_delivered, runner, uid=3, text="/voiceinput status")
            assert status and "is off" in status
        runner.adapters[Platform.TELEGRAM] = first
        assert "is on" in (await _send(app, delivered, runner, uid=4, text="/voiceinput status") or "")


@pytest.mark.asyncio
async def test_undecodable_voice_note_is_text_only_with_notice(monkeypatch, tmp_path, beep_note, codex_wire):
    _, download = beep_note
    captured, _ = codex_wire
    raw = b"unreadable audio fixture"
    download.return_value.download_as_bytearray.return_value = bytearray(raw)
    async with connected(monkeypatch) as (adapter, app, delivered):
        runner, stt = _runner(tmp_path, adapter, monkeypatch, _route())
        await _send(app, delivered, runner, uid=1)
        assert await _send(app, delivered, runner, uid=2, note_size=len(raw)) == "Offline reply"
        stt.assert_not_called()
        [(_, payload)] = captured
        assert not _audio_parts(payload)
        assert "audio was not attached" in str(adapter.send.await_args_list)


@pytest.fixture
def red_video(tmp_path):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("needs ffmpeg for synthetic video")
    clip = tmp_path / "red.mp4"
    subprocess.run([ffmpeg, "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x64:d=1", str(clip)],
                   stdin=subprocess.DEVNULL, check=True)
    return clip.read_bytes()


@pytest.mark.asyncio
async def test_native_attachments_do_not_displace_the_buffered_voice_note(monkeypatch, tmp_path, beep_note, codex_wire, red_video):
    from gateway.platforms.base import merge_pending_message_event

    raw, _ = beep_note
    captured, _ = codex_wire
    file = AsyncMock(file_path="video/red.mp4")
    file.download_as_bytearray.return_value = bytearray(red_video)
    monkeypatch.setattr(telegram.Video, "get_file", AsyncMock(return_value=file))
    async with connected(monkeypatch) as (adapter, app, delivered):
        runner, stt = _runner(tmp_path, adapter, monkeypatch, _route(), video=True)
        await _send(app, delivered, runner, uid=1)
        await app.process_update(_update(app.bot, uid=2, note_size=len(raw)))
        update = telegram.Update.de_json({"update_id": 3, "message": {
            "message_id": 3, "date": 1800000000, "chat": {"id": 88, "type": "private"},
            "from": {"id": 88, "is_bot": False, "first_name": "Human"},
            "video": {"file_id": "red", "file_unique_id": "red", "duration": 1,
                      "width": 64, "height": 64, "mime_type": "video/mp4", "file_size": len(red_video)},
        }}, app.bot)
        await app.process_update(update)
        voice, video = delivered
        pending = {"queued": voice}
        merge_pending_message_event(pending, "queued", video)
        assert await runner._primary_message_handler()(pending["queued"]) == "Offline reply"
        stt.assert_not_called()
        [(_, payload)] = captured
        assert [p > 1000 for p in _beep_peaks(payload)] == [True, True, True, False, True, True]
        assert any(p.get("type") == "input_image" for p in payload["input"][-1]["content"])
