"""Configured STT fallback notices belong to gateway echo, not turn content."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.run_inbound_transcription import transcribe_one_clip
from gateway.session import SessionSource
from persistence import ProfileScope
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptRead
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId
from persistence_assembly import open_persistence
from speech.transcription import transcriber


@pytest.mark.asyncio
@pytest.mark.parametrize("lane", ["fresh", "pending", "clarify"])
@pytest.mark.parametrize("echo_enabled", [True, False])
async def test_fallback_notice_is_only_in_enabled_echo(monkeypatch, tmp_path, lane, echo_enabled):
    monkeypatch.setenv("HERMES_LANGUAGE", "fr")
    configured = Mock(return_value={
        "success": True, "transcript": "2", "provider": "local",
        "fallback_from": "command-asr", "fallback_reason": "private diagnostic",
    })
    monkeypatch.setattr(transcriber, "transcribe_audio", configured)
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.config = GatewayConfig(stt_enabled=True, stt_echo_transcripts=echo_enabled)
    send = AsyncMock(return_value=SimpleNamespace(success=True))
    adapter = SimpleNamespace(send=send)
    monkeypatch.setattr(runner, "_delivery_adapter_for", lambda _: adapter)
    source = SessionSource(platform=Platform.TELEGRAM, chat_id="123", chat_type="dm", thread_id="42")
    path = str(tmp_path / "voice.wav")
    event = MessageEvent(text="", message_type=MessageType.VOICE, source=source,
                         media_urls=[path], media_types=["audio/wav"])

    async def receive() -> str:
        if lane == "fresh":
            return await runner._enrich_inbound_voice(event, source, "", [path])
        if lane == "pending":
            text, _ = await runner._transcribe_and_echo_pending_voice(
                event, adapter, source, "", log_context="Pending transcript",
            )
            return text
        return await runner._prepare_clarify_reply_text(event)

    text = await receive()
    if lane != "fresh":
        assert await receive() == text
    configured.assert_called_once_with(path, None, "gateway")
    assert type(text) is str
    if lane == "clarify":
        assert text == "2"
    else:
        assert text.startswith('"2"\n[User sent audio: ')
    assert "private diagnostic" not in text
    assert "command-asr" not in text
    assert "faster-whisper" not in text
    if lane == "fresh" and echo_enabled:
        await asyncio.to_thread(_check_transcript_readback, tmp_path, text)
    if echo_enabled:
        send.assert_awaited_once()
        call = send.await_args
        assert call is not None
        assert call.args == (
            "123", '🎙️ "2"\n\n⚠️ Repli STT : command-asr a échoué ; Hermes a donc utilisé local / faster-whisper.',
        )
        assert call.kwargs["metadata"]["thread_id"] == "42"
        if lane == "clarify":
            assert call.kwargs["metadata"]["_interim_send"] is True
    else:
        send.assert_not_awaited()


def _check_transcript_readback(profile_dir, text):
    """Read the gateway's user text back through the durable and model replay projections."""
    scope = ProfileScope(profile_dir=profile_dir, name="default")
    session_id = SessionId("voice-turn")
    with open_persistence(scope) as store:
        store.sessions.create(NewSession(session_id=session_id, source="telegram"))
        store.messages.append(session_id, NewMessage(role="user", content=text))
        row, = store.messages.read_transcript(session_id, TranscriptRead())
        message, = store.messages.read_conversation(session_id, ConversationRequest())
        assert row.as_wire_row()["content"] == text
        assert not row.as_wire_row().get("display_metadata")
        assert message.as_openai_message()["content"] == text


@pytest.mark.asyncio
@pytest.mark.parametrize("already_attempted", [True, False])
async def test_gateway_passive_retry_does_not_repeat_configured_local_fallback(tmp_path, already_attempted):
    failure = {"success": False, "error": "private diagnostic"}
    if already_attempted:
        failure["fallback_from"] = "command-asr"
    local = Mock(return_value={"success": True, "transcript": "recovered", "provider": "local"})
    path = str(tmp_path / "voice.wav")
    transcript, note = await transcribe_one_clip(path, Mock(return_value=failure), local)

    assert "private diagnostic" not in note
    if already_attempted:
        local.assert_not_called()
        assert transcript is None
        assert note.startswith("[voice message could not be transcribed automatically;")
    else:
        local.assert_called_once_with(path)
        assert transcript == "recovered"
