"""Voice notes on the real gateway and model request path, with no live providers."""

import asyncio
import base64
from copy import deepcopy
from unittest.mock import AsyncMock
import wave

from openai.types.chat import ChatCompletion
import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session import SessionSource
from gateway.turn_context import TurnContext
from run_agent import AIAgent


class _BadRequest(ValueError):
    status_code = 400


@pytest.fixture
def note(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(
        "agent:\n  native_voice_notes: true\nmodel:\n  provider: custom\n  default: ears\n  supports_audio: true\n",
        encoding="utf-8")
    monkeypatch.setattr("agent.models_dev.get_model_info", lambda *a, **kw: None)
    path = tmp_path / "speech.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(bytes(3200))
    source = SessionSource(platform=Platform.DISCORD, chat_id="dm", chat_type="dm", user_id="user")
    return MessageEvent(text="caption", message_type=MessageType.VOICE, source=source,
                        media_urls=[str(path)], media_types=["audio/wav"])


@pytest.fixture
def runner():
    instance = GatewayRunner.__new__(GatewayRunner)
    instance.config = GatewayConfig()
    instance.adapters = {}
    instance._resolve_session_agent_runtime = lambda **kw: ("ears", {"provider": "custom", "api_mode": "chat_completions"})
    instance._transcribe_one_clip = AsyncMock(return_value=("heard", '"heard"'))
    instance._should_echo_stt_transcripts = lambda: False
    return instance


@pytest.fixture
def model():
    backup = {"provider": "custom", "model": "text-only", "api_mode": "chat_completions",
              "base_url": "http://127.0.0.1:1/v1", "api_key": "test"}
    agent = AIAgent(fallback_model=backup,
                    provider="custom", model="ears", api_mode="chat_completions", api_key="test",
                    base_url="http://127.0.0.1:1/v1", enabled_toolsets=[], quiet_mode=True,
                    skip_context_files=True, skip_memory=True, save_trajectories=False)
    requests = []

    def send(kwargs, **_):
        requests.append(deepcopy(kwargs["messages"]))
        if "input_audio" in str(requests[-1]):
            from agent.prompt_cache_lifecycle.warmer import get_prompt_cache_warmer
            assert get_prompt_cache_warmer(agent)._refusal(kwargs) is not None
        return ChatCompletion(id="test", created=0, model="ears", object="chat.completion", choices=[
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}])

    agent._interruptible_streaming_api_call = agent._interruptible_api_call = send
    return agent, requests


async def _turn(runner, event, model):
    text = await runner._prepare_inbound_message_text(event=event, source=event.source, history=[], session_key="key")
    turn = TurnRunner(runner, TurnContext(message=text, source=event.source, session_key="key", session_id="sid"))
    result = await asyncio.to_thread(turn._run_conversation_with_approval, model, [], None, None, None)
    assert result["final_response"] == "ok"
    return result["messages"]


@pytest.mark.asyncio
async def test_discord_voice_reaches_only_the_current_model_turn(runner, note, model):
    agent, requests = model
    history = await _turn(runner, note, agent)
    runner._transcribe_one_clip.assert_not_awaited()
    parts = requests[0][-1]["content"]
    assert "caption" in parts[0]["text"]
    assert base64.b64decode(parts[-1]["input_audio"]["data"])[:4] == b"RIFF"
    assert "input_audio" not in str(history)
    await asyncio.to_thread(agent.run_conversation, "next", conversation_history=history)
    assert len(requests) == 2 and "input_audio" not in str(requests[-1])


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["unsupported", "rejected", "too-large", "disabled", "quota", "budget"])
async def test_fallback_uses_stt_policy_once_and_keeps_caption(runner, note, model, failure):
    agent, requests = model
    runner.config.stt_enabled = failure != "disabled"
    send = agent._interruptible_streaming_api_call
    if failure == "unsupported":
        # The agent resolved a different route after inbound processing.
        agent.model = "text-only"
    elif failure == "budget":
        agent._outbound_audio_budget_seconds = 0.01
    else:
        def reject_audio(kwargs, **extra):
            if not requests:
                requests.append(deepcopy(kwargs["messages"]))
                error = _BadRequest("audio_too_large" if failure == "too-large" else "This model does not support input_audio")
                if failure == "quota":
                    error = _BadRequest("Insufficient credits")
                    error.status_code = 402
                raise error
            return send(kwargs, **extra)

        agent._interruptible_streaming_api_call = agent._interruptible_api_call = reject_audio
    await _turn(runner, note, agent)
    if failure == "quota":
        assert agent.model == "text-only"
    if failure not in ("unsupported", "budget"):
        assert len(requests) == 2 and "input_audio" in str(requests[0])
    final = str(requests[-1][-1]["content"])
    assert "input_audio" not in final and "caption" in final
    if failure == "disabled":
        runner._transcribe_one_clip.assert_not_awaited()
        assert "speech.wav" in final
    else:
        runner._transcribe_one_clip.assert_awaited_once()
        assert "heard" in final


@pytest.mark.asyncio
async def test_queued_voice_follows_current_session_route_at_drain(runner, note):
    from gateway.run_inbound_native_media import consume_native_media
    from tests.gateway.test_queued_native_image_session_key import CaptureAdapter

    adapter = CaptureAdapter()
    runner._draining = False
    note.text = ""
    for name in ("ears", "unknown", "ears"):
        runner._resolve_session_agent_runtime = lambda **kw: (name, {"provider": "custom", "api_mode": "chat_completions"})
        runner._enqueue_fifo("key", deepcopy(note), adapter)
        pending, text = await runner._run_agent_drain_pending({"final_response": "ok"}, adapter, note.source, "key")
        assert text and pending
        prepared = await runner._prepare_inbound_message_text(event=pending, source=note.source, history=[], session_key="key")
        assert ("heard" in prepared) == (name == "unknown")
        assert bool(consume_native_media(runner, "key")) == (name == "ears")
    runner._transcribe_one_clip.assert_awaited_once()


@pytest.mark.asyncio
async def test_spoken_wake_reuses_gate_transcript_instead_of_sending_audio(runner, note):
    from gateway.run_inbound_transcription import remember_gate_transcript

    remember_gate_transcript(note.media_urls[0], "Hermes listen")
    text = await runner._prepare_inbound_message_text(event=note, source=note.source, history=[], session_key="key")
    assert "Hermes listen" in text
    runner._transcribe_one_clip.assert_not_awaited()


@pytest.mark.asyncio
async def test_native_recording_stays_on_main_route(runner, note, model, monkeypatch):
    from unittest.mock import Mock

    agent, _ = model
    agent._voice_turn_pending = True
    auxiliary = Mock(return_value=None)
    monkeypatch.setattr("agent.voice_turn_route._route_target", auxiliary)
    await _turn(runner, note, agent)
    auxiliary.assert_not_called()


@pytest.mark.asyncio
async def test_config_changes_and_missing_clip_use_existing_transcription(runner, note, tmp_path):
    from gateway.run_inbound_native_media import consume_native_media

    cfg = tmp_path / "config.yaml"
    enabled = cfg.read_text(encoding="utf-8")
    for setting, native in [(enabled, True), ("agent: {}\n", False), (enabled, True), (enabled, False)]:
        cfg.write_text(setting, encoding="utf-8")
        if not native and setting == enabled:
            note.media_urls = [str(tmp_path / "missing.ogg")]
        text = await runner._prepare_inbound_message_text(event=note, source=note.source, history=[], session_key="key")
        assert ("heard" not in text) == native
        assert bool(consume_native_media(runner, "key")) == native
    assert runner._transcribe_one_clip.await_count == 2


def test_fallback_tool_followup_does_not_rewrite_an_earlier_note(model):
    from agent.media_input import VOICE_NOTE_MARKER, VoiceNote

    agent, _ = model
    voice = VoiceNote([], lambda: "new speech")
    assert voice.reject(_BadRequest("unsupported input_audio"))
    history = [{"role": "user", "content": "previous " + VOICE_NOTE_MARKER},
               {"role": "assistant", "content": "previous reply"},
               {"role": "user", "content": "current " + VOICE_NOTE_MARKER}]
    retry = voice.for_request(agent, history)
    voice.remember_fallback(agent, history)
    assert retry == history and retry[-1]["content"] == "current new speech"
    history.extend([{"role": "assistant", "tool_calls": [{"id": "call"}]},
                    {"role": "tool", "tool_call_id": "call", "content": "done"}])
    expected = deepcopy(history)
    assert voice.for_request(agent, history) == expected
    assert history == expected and expected[0]["content"] == "previous " + VOICE_NOTE_MARKER


@pytest.mark.parametrize("multimodal", [False, True])
def test_fallback_rewrites_only_the_clean_stored_turn_and_its_api_shadow(tmp_path, model, multimodal):
    from agent.media_input import VOICE_NOTE_MARKER, VoiceNote
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_read import transcript_rows
    from tests.fixtures.storage_seed import seed_messages, seed_session

    agent, _ = model
    db = open_persistence(profile_scope(home=tmp_path))
    try:
        seed_session(db, "sid", "discord")
        agent.persistence = agent._session_db = db
        agent.session_id = "sid"
        agent._persist_user_message_idx = 2
        image = {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}}

        def content(text):
            return [image, {"type": "text", "text": text}] if multimodal else text

        clean = "caption " + VOICE_NOTE_MARKER
        live = "routing instruction\n" + clean
        shadow = None if multimodal else live + "\nobserved context"
        agent._persist_user_message_override = content(clean)
        history = [{"role": "user", "content": VOICE_NOTE_MARKER}, {"role": "assistant", "content": "ok"}]
        seed_messages(db, "sid", *history, {"role": "user", "content": content(clean), "api_content": shadow})
        row_id = transcript_rows(db, "sid")[-1]["id"]
        row = {"role": "user", "content": content(live), "_row_id": row_id, "api_content": shadow}
        history.append(row)
        voice = VoiceNote([], lambda: "heard")
        assert voice.reject(_BadRequest("unsupported input_audio"))
        voice.remember_fallback(agent, history)
        stored = transcript_rows(db, "sid")
        assert stored[0]["content"] == VOICE_NOTE_MARKER
        assert stored[-1]["content"] == content("caption heard")
        assert stored[-1]["api_content"] == row["api_content"] == (
            None if multimodal else "routing instruction\ncaption heard\nobserved context")
        assert row["content"] == content("routing instruction\ncaption heard")
        agent._apply_persist_user_message_override(history)
        assert row["content"] == stored[-1]["content"]
    finally:
        db.close()
