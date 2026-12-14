"""Inbound audio files and videos ride the turn natively when the model takes them (per-session buffer)."""

import shutil
import struct
import subprocess
import wave
from types import SimpleNamespace

import pytest

from gateway.config import GatewayConfig, Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource, build_session_key


def _make_runner(modes) -> GatewayRunner:
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(platforms={Platform.TELEGRAM: PlatformConfig(enabled=True, token="fake")})
    runner.adapters = {}
    runner._model = "gpt-6.3-astra"
    runner._base_url = None
    runner._decide_image_input_mode = lambda **_: "native"
    runner._decide_media_input_modes = lambda **_: modes
    return runner


def _source(chat_id: str) -> SessionSource:
    return SessionSource(platform=Platform.TELEGRAM, chat_id=chat_id, chat_type="private", user_name=f"u-{chat_id}")


def _event(source, path, mime, mtype) -> MessageEvent:
    return MessageEvent(text="what is in it?", message_type=mtype, source=source, media_urls=[path], media_types=[mime])


@pytest.mark.asyncio
async def test_native_audio_and_video_buffer_per_session_and_skip_path_note():
    from gateway.run_inbound_native_media import consume_native_media

    runner = _make_runner(("native", "native"))
    a, b = _source("chat-a"), _source("chat-b")
    text_a = await runner._prepare_inbound_message_text(
        event=_event(a, "/tmp/a.wav", "audio/wav", MessageType.AUDIO), source=a, history=[])
    text_b = await runner._prepare_inbound_message_text(
        event=_event(b, "/tmp/b.mp4", "video/mp4", MessageType.VIDEO), source=b, history=[])

    assert "audio file attachment" not in text_a and "video attachment" not in text_b
    assert consume_native_media(runner, build_session_key(a)) == {"audio": ["/tmp/a.wav"], "video": [], "video_audio": True}
    assert consume_native_media(runner, build_session_key(b)) == {"audio": [], "video": ["/tmp/b.mp4"], "video_audio": True}
    assert consume_native_media(runner, build_session_key(a)) == {}  # one-shot


@pytest.mark.asyncio
async def test_text_mode_keeps_path_notes_and_voice_notes_never_buffer():
    from gateway.run_inbound_native_media import consume_native_media

    runner = _make_runner(("text", "text"))
    src = _source("chat-a")
    text = await runner._prepare_inbound_message_text(
        event=_event(src, "/tmp/a.mp4", "video/mp4", MessageType.VIDEO), source=src, history=[])
    assert "[The user sent a video attachment" in text
    assert consume_native_media(runner, build_session_key(src)) == {}


def _wav(path, seconds=0.5):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"".join(struct.pack("<h", 0) for _ in range(int(16000 * seconds))))
    return str(path)


def test_turn_content_carries_audio_and_notes_skipped_clip(tmp_path):
    from gateway.run_inbound_native_media import native_media_run_content

    sent = []
    adapter = SimpleNamespace(send=lambda chat, text, metadata=None: sent.append(text) or "coro")
    turn = SimpleNamespace(
        _ctx=SimpleNamespace(source=_source("chat-a"), _status_thread_metadata=None),
        _runner=SimpleNamespace(_delivery_adapter_for=lambda _s: adapter,
                                _prepend_inbound_media_file_notes=GatewayRunner._prepend_inbound_media_file_notes),
        _schedule=lambda coro, _msg: None,
    )
    good, missing = _wav(tmp_path / "ok.wav"), str(tmp_path / "gone.mp4")
    parts = native_media_run_content(turn, "listen", [], {"audio": [good], "video": [missing], "video_audio": True})

    assert isinstance(parts, list) and parts[0]["type"] == "text"
    assert f"[Audio attached at: {good} |" in parts[0]["text"]
    assert "[The user sent a video attachment" in parts[0]["text"] and "gone.mp4: the file is missing" in parts[0]["text"]
    assert [p["input_audio"]["format"] for p in parts if p["type"] == "input_audio"] == ["wav"]
    assert len(sent) == 1 and "gone.mp4" in sent[0]


def test_skipped_clip_paths_stay_out_of_warning_logs(tmp_path, caplog):
    """Gateway logs at INFO+ are shared in debug uploads: a skipped clip is counted there, its path only at DEBUG."""
    import logging

    from gateway.run_inbound_native_media import native_media_run_content

    turn = SimpleNamespace(
        _ctx=SimpleNamespace(source=_source("chat-a"), _status_thread_metadata=None),
        _runner=SimpleNamespace(_delivery_adapter_for=lambda _s: None,
                                _prepend_inbound_media_file_notes=GatewayRunner._prepend_inbound_media_file_notes),
        _schedule=lambda coro, _msg: None,
    )
    missing = str(tmp_path / "private-name.mp4")
    with caplog.at_level(logging.DEBUG, logger="gateway.run"):
        native_media_run_content(turn, "look", [], {"audio": [], "video": [missing], "video_audio": True})
    loud = [r.getMessage() for r in caplog.records if r.levelno >= logging.INFO]
    assert any("skipped 1 path" in m for m in loud)
    assert not any("private-name" in m for m in loud), loud
    assert any("private-name" in r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG)


@pytest.mark.asyncio
async def test_opted_in_discord_voice_bypasses_stt_only_for_a_confirmed_route(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from hermes_cli import config
    from gateway.run_inbound_native_media import consume_native_media

    runner = _make_runner(("native", "text"))
    source = SessionSource(platform=Platform.DISCORD, chat_id="channel", chat_type="dm")
    clip = _wav(tmp_path / "note.wav")
    cfg = {"agent": {"native_voice_notes": True, "audio_input_mode": "native"},
           "model": {"provider": "custom", "default": "hears", "supports_audio": True}}
    monkeypatch.setattr(config, "load_config", lambda: cfg)
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_: None)
    stt = AsyncMock(return_value="transcribed")
    monkeypatch.setattr(runner, "_enrich_inbound_voice", stt)
    for model, expected in (("hears", True), ("unknown", False), ("hears", True)):
        monkeypatch.setattr(runner, "_resolve_session_agent_runtime", lambda **_: (
            model, {"provider": "custom", "api_mode": "chat_completions"}))
        event = _event(source, clip, "audio/wav", MessageType.VOICE)
        runner._draining = False
        key = runner._session_key_for_source(source)
        adapter = SimpleNamespace(_pending_messages={key: event})
        adapter.get_pending_message = adapter._pending_messages.pop
        pending, _ = await runner._run_agent_drain_pending({"final_response": "done"}, adapter, source, key)
        assert pending is event
        assert not hasattr(event, "_gateway_pending_stt_text")
        text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
        assert text is not None
        assert ("transcribed" not in text) is expected
        media = consume_native_media(runner, build_session_key(source))
        assert bool(media.get("voice")) is expected
        assert consume_native_media(runner, build_session_key(source)) == {}
    stt.assert_awaited_once()
    for settings in ({}, {"native_voice_notes": False, "audio_input_mode": "native"},
                     {"native_voice_notes": True, "audio_input_mode": "text"}):
        cfg["agent"] = settings
        text = await runner._prepare_inbound_message_text(event=event, source=source, history=[])
        assert text and "transcribed" in text
        assert consume_native_media(runner, key) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["native", "rejected", "oversize", "route_changed", "disabled_stt"])
async def test_voice_note_reaches_provider_only_on_its_turn(tmp_path, monkeypatch, outcome):
    import asyncio
    import base64
    import json
    from pathlib import Path
    import hermes_yaml as yaml
    from unittest.mock import AsyncMock
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    from run_agent import AIAgent
    from tests.fakes.fake_llm_provider import Error, FakeLLMServer, Text, write_hermes_home

    rejected = outcome in {"rejected", "disabled_stt", "oversize"}
    error = Error(413, "Request body too large") if outcome == "oversize" else Error(400, "This model does not support input_audio")
    steps = [error] if rejected else []
    with FakeLLMServer([*steps, Text("first reply"), Text("second reply")]) as provider:
        home = write_hermes_home(tmp_path / "home", provider.base_url)
        config = home / "config.yaml"
        cfg = yaml.safe_load(config.read_text())
        cfg["model"]["supports_audio"] = True
        cfg["agent"]["native_voice_notes"] = True
        config.write_text(yaml.safe_dump(cfg))
        monkeypatch.setenv("HERMES_HOME", str(home))
        runner = _make_runner(("native", "text"))
        source = SessionSource(platform=Platform.DISCORD, chat_id="channel", chat_type="dm")
        key = runner._session_key_for_source(source)
        model = cfg["model"]["default"]
        monkeypatch.setattr(runner, "_resolve_session_agent_runtime", lambda **_: (
            model, {"provider": "custom", "api_mode": "chat_completions"}))
        stt = AsyncMock(return_value=("spoken request", '"spoken request"'))
        monkeypatch.setattr(runner, "_transcribe_one_clip", stt)
        clip = _wav(tmp_path / "note.wav")
        text = await runner._prepare_inbound_message_text(
            event=_event(source, clip, "audio/wav", MessageType.VOICE), source=source, history=[])
        if outcome == "route_changed":
            model = "text-model"
            monkeypatch.setattr("agent.models_dev.get_model_info", lambda *_: None)
        runner.config.stt_enabled = outcome != "disabled_stt"
        agent = AIAgent(model=model, provider="custom", base_url=provider.base_url, api_key="fixture",
                        skip_memory=True, skip_context_files=True, quiet_mode=True, enabled_toolsets=["memory"], session_id="voice-test")
        ctx = TurnContext(source=source, message=text, session_key=key, session_id="voice-test")
        turn = TurnRunner(runner, ctx)
        from agent.prompt_cache_lifecycle import get_prompt_cache_warmer
        warmer = get_prompt_cache_warmer(agent)
        warmable_audio = []
        can_replay = warmer._refusal

        def refusal(kwargs):
            refused = can_replay(kwargs)
            if '"input_audio"' in json.dumps(kwargs.get("messages")):
                warmable_audio.append(refused)
            return refused

        monkeypatch.setattr(warmer, "_refusal", refusal)
        first = await asyncio.to_thread(turn._run_conversation_with_approval, agent, [], None, text, None)
        assert first["final_response"] == "first reply"
        ctx.message = "typed follow-up"
        second = await asyncio.to_thread(turn._run_conversation_with_approval, agent, first["messages"], None, None, None)
        assert second["final_response"] == "second reply"
        requests = [json.dumps(r["messages"]) for r in provider.main_requests()]
        assert ('"input_audio"' in requests[0]) == (outcome != "route_changed")
        payload = base64.b64encode(Path(clip).read_bytes()).decode("ascii")
        assert (payload in requests[0]) == (outcome != "route_changed")
        assert all('"input_audio"' not in r and payload not in r for r in requests[1:])
        assert stt.await_count == int(outcome in {"rejected", "oversize", "route_changed"})
        if outcome in {"rejected", "oversize", "route_changed"}:
            assert "spoken request" in requests[int(rejected)]
            assert "spoken request" in requests[-1], "later turns must remember the STT fallback"
        if outcome != "route_changed":
            assert warmable_audio and all(warmable_audio), "idle cache replay must never retain a native voice note"
        if outcome == "disabled_stt":
            assert "The user sent a voice message:" in requests[1]


@pytest.mark.asyncio
async def test_unreadable_native_note_uses_configured_transcription(tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    from gateway.run_inbound_native_media import consume_native_media

    runner = _make_runner(("native", "text"))
    src = _source("chat-a")
    cfg = {"agent": {"native_voice_notes": True}, "model": {"supports_audio": True}}
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    monkeypatch.setattr(runner, "_resolve_session_agent_runtime", lambda **_: (
        "model", {"provider": "custom", "api_mode": "chat_completions"}))
    stt = AsyncMock(return_value=("heard", '"heard"'))
    monkeypatch.setattr(runner, "_transcribe_one_clip", stt)
    text = await runner._prepare_inbound_message_text(event=_event(
        src, str(tmp_path / "missing.ogg"), "audio/ogg", MessageType.VOICE), source=src, history=[])
    assert text and '"heard"' in text
    assert consume_native_media(runner, build_session_key(src)) == {}
    stt.assert_awaited_once()


def _audio_only_mp4(path):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=440:d=1", "-c:a", "aac", str(path)],
                   check=True, stdin=subprocess.DEVNULL)
    return str(path)


@pytest.mark.asyncio
@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="needs ffmpeg")
async def test_audio_only_clip_labelled_video_rides_as_audio(tmp_path, monkeypatch):
    """Every client's ``video/*`` MIME is extension-derived: the gateway settles an audio-only .mp4 by its streams."""
    from agent import media_input
    from gateway.run_inbound_native_media import consume_native_media

    monkeypatch.setattr(media_input, "_resolve_ffmpeg_tool", shutil.which)
    clip = _audio_only_mp4(tmp_path / "voice.mp4")
    runner = _make_runner(("native", "native"))
    src = _source("chat-a")
    await runner._prepare_inbound_message_text(event=_event(src, clip, "video/mp4", MessageType.VIDEO), source=src, history=[])
    assert consume_native_media(runner, build_session_key(src)) == {"audio": [clip], "video": [], "video_audio": True}
