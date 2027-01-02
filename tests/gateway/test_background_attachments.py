"""A message sent with /bg hands its attachments to the background agent as a chat turn would."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import SendResult
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run import GatewayRunner
from gateway.session import SessionSource

SOURCE = SessionSource(platform=Platform.TELEGRAM, chat_id="67890", user_id="12345", chat_type="dm")


async def _run_bg(runner, event):
    """Drive /bg through its command handler → (reply, what the agent was given, what the chat was sent)."""
    adapter = AsyncMock()
    adapter.send.return_value = SendResult(success=True, message_id="1")
    adapter.extract_media = adapter.extract_images = lambda text: ([], text)
    runner.adapters[Platform.TELEGRAM] = adapter
    agent = MagicMock()
    agent.run_conversation.return_value = {"final_response": "done", "messages": []}
    with patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "test-key"}), \
         patch("gateway.run._load_gateway_config", return_value={}), \
         patch("run_agent.AIAgent", return_value=agent):
        reply = await runner._handle_background_command(event)
        for task in list(runner._background_tasks):
            await task
    given = [call.kwargs["user_message"] for call in agent.run_conversation.call_args_list]
    return reply, given, [str(call.kwargs.get("content") or call.args[1]) for call in adapter.send.call_args_list]


@pytest.fixture
def make_runner(monkeypatch, tmp_path):
    monkeypatch.setenv("TERMINAL_ENV", "local")
    heard = {"one.ogg": "compare the flights", "two.ogg": "and book the cheaper one"}

    def transcribe(path, *_args):
        text = heard.get(path.rsplit("/", 1)[-1])
        return {"success": True, "transcript": text} if text else {"success": False, "error": "no provider"}

    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio", transcribe)
    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio_local_fallback", transcribe)

    def make(stt_enabled=True):
        runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / "sessions", stt_enabled=stt_enabled))
        monkeypatch.setattr(runner, "_decide_image_input_mode", lambda **_: "text")
        monkeypatch.setattr(runner, "_enrich_message_with_vision", AsyncMock(side_effect=lambda text, _: f"[a map]\n\n{text}"))
        return runner
    return make


@pytest.mark.asyncio
@pytest.mark.parametrize("kind, files, stt_enabled", [
    (MessageType.VOICE, {"one.ogg": "audio/ogg", "two.ogg": "audio/ogg", "map.png": "image/png"}, True),
    (MessageType.VOICE, {"unheard.ogg": "audio/ogg"}, True),
    (MessageType.VOICE, {"one.ogg": "audio/ogg"}, False),
    (MessageType.AUDIO, {"song.mp3": "audio/mpeg"}, True),
    (MessageType.VIDEO, {"clip.mp4": "video/mp4"}, True),
    (MessageType.DOCUMENT, {"report.pdf": "application/pdf"}, True),
], ids=["clips-and-photo", "stt-fails", "stt-off", "audio-file", "video", "document"])
async def test_bg_agent_gets_what_a_chat_turn_gets(make_runner, tmp_path, kind, files, stt_enabled):
    for name in files:
        (tmp_path / name).write_bytes(name.encode())
    event = MessageEvent(
        text="sum this up", message_type=kind, source=SOURCE, message_id="7", attachment_note="[One more file failed.]",
        media_urls=[str(tmp_path / name) for name in files], media_types=list(files.values()))
    runner = make_runner(stt_enabled)
    chat_turn = await runner._prepare_inbound_message_text(event=event, source=SOURCE, history=[])
    assert chat_turn != "sum this up"
    event.text = "/bg sum this up"
    _reply, given, _sent = await _run_bg(runner, event)
    assert given == [chat_turn]


@pytest.mark.asyncio
async def test_voice_note_alone_is_the_prompt(make_runner, tmp_path):
    (tmp_path / "one.ogg").write_bytes(b"one")
    event = MessageEvent(text="/bg", message_type=MessageType.VOICE, source=SOURCE, message_id="7",
                         media_urls=[str(tmp_path / "one.ogg")], media_types=["audio/ogg"])
    reply, given, sent = await _run_bg(make_runner(), event)
    assert "voice message" in reply
    assert len(given) == 1 and "compare the flights" in given[0]
    assert 'Prompt: "compare the flights"' in sent[-1]

    _reply, given, _sent = await _run_bg(make_runner(), MessageEvent(text="/bg", source=SOURCE))
    assert given == []  # nothing to run: the usage line, as before


@pytest.mark.asyncio
async def test_a_recording_replied_to_is_context_never_the_senders_prompt(make_runner, tmp_path):
    clip = tmp_path / "one.ogg"
    clip.write_bytes(b"one")

    def reply_with(text):
        return MessageEvent(text=text, message_type=MessageType.COMMAND, source=SOURCE, message_id="7",
                            media_urls=[str(clip)], media_types=["audio/ogg"], media_origin={str(clip): "quoted"})

    reply, given, _sent = await _run_bg(make_runner(), reply_with("/bg"))
    assert given == [] and "voice message" not in reply

    _reply, given, sent = await _run_bg(make_runner(), reply_with("/bg sum this up"))
    assert given[0].startswith("[From the message the user replied to, not sent by the user: ")
    assert "compare the flights" in given[0]
    assert 'Prompt: "sum this up"' in sent[-1]

@pytest.mark.asyncio
async def test_bg_reply_reaches_model_once_without_leaking_into_notices(make_runner):
    event = MessageEvent(text="/bg explain", source=SOURCE, message_id="8",
                         reply_to_message_id="7", reply_to_text="selected subject")
    ack, given, sent = await _run_bg(make_runner(), event)
    assert given == ['[Replying to: "selected subject"]\n\nexplain']
    assert "selected subject" not in ack and all("selected subject" not in msg for msg in sent)
