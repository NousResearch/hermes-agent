import asyncio
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import BasePlatformAdapter, SendResult
from gateway.platforms.event import MessageEvent, MessageType
from plugins.platforms.telegram.adapter import TelegramAdapter
from gateway.run import GatewayRunner
from gateway.session import SessionSource


def _source():
    return SessionSource(platform=Platform.TELEGRAM, chat_id="12345", chat_type="dm")


def _runner(adapter=None):
    runner = object.__new__(GatewayRunner)
    runner.config = SimpleNamespace(
        stt_enabled=True,
        group_sessions_per_user=True,
        thread_sessions_per_user=False,
    )
    runner.adapters = {Platform.TELEGRAM: adapter} if adapter else {}
    runner._consume_pending_native_image_paths = lambda _key: []
    runner._session_key_for_source = lambda _source: "telegram:dm:12345"
    runner._thread_metadata_for_source = lambda *_args, **_kwargs: {}
    runner._reply_anchor_for_event = lambda _event: None
    return runner


class _PendingVoiceAdapter(BasePlatformAdapter):
    def __init__(self):
        super().__init__(PlatformConfig(enabled=True, token="test"), Platform.TELEGRAM)
        self.sent = []

    async def connect(self, *, is_reconnect: bool = False) -> bool:
        return True

    async def disconnect(self) -> None:
        self._mark_disconnected()

    async def send(self, chat_id, content, reply_to=None, metadata=None):
        self.sent.append((chat_id, content, metadata))
        return SendResult(success=True, message_id="voice-echo")

    async def send_typing(self, chat_id, metadata=None) -> None:
        return None

    async def stop_typing(self, chat_id) -> None:
        return None

    async def get_chat_info(self, chat_id):
        return {"id": chat_id, "type": "dm"}


class _PendingVoiceAgent:
    messages = []

    def __init__(self, **kwargs):
        self.tools = []
        self.model = "test-model"
        self.provider = "test-provider"
        self._interrupt_requested = False
        self._interrupt_message = None
        self._interrupted = threading.Event()

    @property
    def is_interrupted(self):
        return self._interrupt_requested

    def interrupt(self, message):
        self._interrupt_requested = True
        self._interrupt_message = message
        self._interrupted.set()

    def run_conversation(self, message, conversation_history=None, task_id=None, **kwargs):
        type(self).messages.append(message)
        if len(type(self).messages) == 1:
            assert self._interrupted.wait(timeout=3), "pending voice interrupt was not delivered"
            return {
                "final_response": "interrupted",
                "messages": [],
                "api_calls": 1,
                "interrupted": True,
                "interrupt_message": self._interrupt_message,
            }
        return {
            "final_response": "follow-up complete",
            "messages": [],
            "api_calls": 1,
            "interrupted": False,
        }


def _run_agent_runner(adapter):
    runner = _runner(adapter)
    runner._voice_mode = {}
    runner._prefill_messages = []
    runner._ephemeral_system_prompt = ""
    runner._reasoning_config = None
    runner._provider_routing = {}
    runner._fallback_model = None
    runner._session_db = None
    runner._running_agents = {}
    runner._draining = False
    runner.hooks = SimpleNamespace(loaded_hooks=False)
    runner._should_echo_stt_transcripts = lambda: True
    return runner


@pytest.mark.asyncio
async def test_pending_voice_interrupt_reuses_transcript_and_echo():
    adapter = SimpleNamespace(send=AsyncMock())
    runner = _runner(adapter)
    source = _source()
    event = MessageEvent(
        text="",
        message_type=MessageType.VOICE,
        source=source,
        media_urls=["/tmp/telegram-voice.ogg"],
        media_types=["audio/ogg"],
    )

    with patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "hello once", "provider": "mock"},
    ) as mock_transcribe:
        interrupt_text, interrupt_transcripts = await runner._transcribe_pending_audio_event_once(
            event,
            event.text,
        )
        await runner._echo_pending_stt_transcripts_once(
            event,
            adapter,
            source,
            interrupt_transcripts,
        )

        drain_text, drain_transcripts = await runner._transcribe_pending_audio_event_once(
            event,
            event.text,
        )
        await runner._echo_pending_stt_transcripts_once(
            event,
            adapter,
            source,
            drain_transcripts,
        )

    # The enriched text now carries the `[User sent audio: <path>]` marker on
    # its own line after the quoted transcript, so assert on the transcript
    # prefix rather than exact equality. What this test pins is that the
    # transcript is reused rather than re-transcribed, and
    # mock_transcribe.assert_called_once_with below still checks that exactly.
    assert interrupt_text.startswith('"hello once"')
    assert drain_text == interrupt_text
    assert drain_transcripts == interrupt_transcripts == ["hello once"]
    mock_transcribe.assert_called_once_with("/tmp/telegram-voice.ogg", None, "gateway")
    adapter.send.assert_awaited_once_with(
        "12345",
        '🎙️ "hello once"',
        metadata=None,
    )


@pytest.mark.asyncio
async def test_monitor_to_drain_transcribes_and_echoes_pending_voice_once(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setenv("HERMES_TOOL_PROGRESS_MODE", "off")
    monkeypatch.setenv("HERMES_GATEWAY_NOTIFY_INTERVAL", "0")
    monkeypatch.setitem(sys.modules, "dotenv", types.SimpleNamespace(load_dotenv=lambda: None))
    monkeypatch.setitem(sys.modules, "run_agent", types.SimpleNamespace(AIAgent=_PendingVoiceAgent))

    adapter = _PendingVoiceAdapter()
    runner = _run_agent_runner(adapter)
    source = _source()
    session_key = "telegram:dm:12345"
    event = MessageEvent(
        text="",
        message_type=MessageType.VOICE,
        source=source,
        media_urls=["/tmp/telegram-pending-voice.ogg"],
        media_types=["audio/ogg"],
    )
    adapter._pending_messages[session_key] = event
    adapter._active_sessions[session_key] = asyncio.Event()
    adapter._active_sessions[session_key].set()
    _PendingVoiceAgent.messages = []

    with (
        patch("gateway.run._hermes_home", tmp_path),
        patch("gateway.run._resolve_runtime_agent_kwargs", return_value={"api_key": "fake"}),
        patch(
            "speech.transcription.transcriber.transcribe_audio",
            return_value={"success": True, "transcript": "hello once", "provider": "mock"},
        ) as mock_transcribe,
    ):
        result = await runner._run_agent(
            message="initial turn",
            context_prompt="",
            history=[],
            source=source,
            session_id="pending-voice-session",
            session_key=session_key,
        )

    assert result["final_response"] == "follow-up complete"
    # Same reason as above: tolerate the appended `[User sent audio: <path>]`
    # line while still pinning that exactly two messages reached the agent, in
    # order, the second being the voice transcript.
    assert len(_PendingVoiceAgent.messages) == 2
    assert _PendingVoiceAgent.messages[0] == "initial turn"
    assert _PendingVoiceAgent.messages[1].startswith('"hello once"')
    mock_transcribe.assert_called_once_with("/tmp/telegram-pending-voice.ogg", None, "gateway")
    assert adapter.sent == [("12345", '🎙️ "hello once"', None)]


@pytest.mark.asyncio
async def test_telegram_video_size_gate_rejects_oversized_media_before_download():
    adapter = object.__new__(TelegramAdapter)
    adapter._max_doc_bytes = 1024
    adapter._should_process_message = lambda _message: True
    adapter._build_message_event = lambda _message, _type, update_id=None: SimpleNamespace(
        text="caption",
        media_urls=[],
        media_types=[],
    )
    adapter._apply_telegram_group_observe_attribution = lambda event: event

    handled = []

    async def handle_message(event):
        handled.append(event)

    adapter.handle_message = handle_message

    class OversizedVideo:
        file_size = 2048

        async def get_file(self):  # pragma: no cover - failure path assertion
            pytest.fail("oversized videos must not be downloaded")

    msg = SimpleNamespace(
        caption=None,
        sticker=None,
        photo=None,
        voice=None,
        audio=None,
        video=OversizedVideo(),
        document=None,
        media_group_id=None,
    )
    update = SimpleNamespace(message=msg, update_id=1)

    await TelegramAdapter._handle_media_message(adapter, update, SimpleNamespace())

    assert len(handled) == 1
    assert handled[0].media_urls == []
    assert handled[0].media_types == []
    assert "video file" in handled[0].text
    assert "exceeds" in handled[0].text


def test_telegram_media_size_allowed_rejects_unverifiable_size():
    """Missing or non-positive file_size cannot be validated against _max_doc_bytes;
    it must be rejected before download rather than treated as unbounded."""
    adapter = object.__new__(TelegramAdapter)
    adapter._max_doc_bytes = 1024

    for bad_size in [None, 0, -1]:
        allowed, note = adapter._telegram_media_size_allowed(
            SimpleNamespace(file_size=bad_size),
            "voice message",
        )
        assert allowed is False
        assert "could not be verified" in note
        assert "voice message" in note


@pytest.mark.asyncio
@pytest.mark.parametrize("media_field,label", [
    ("voice", "voice message"),
    ("audio", "audio file"),
    ("video", "video file"),
    ("video_note", "video note"),
])
@pytest.mark.parametrize("unverifiable_size", [None, 0, -1])
async def test_telegram_av_size_gate_rejects_unverifiable_size_before_download(
    media_field, label, unverifiable_size, caplog
):
    caplog.set_level("INFO")
    adapter = object.__new__(TelegramAdapter)
    adapter._max_doc_bytes = 1024
    adapter._should_process_message = lambda _message: True
    adapter._build_message_event = lambda _message, _type, update_id=None: SimpleNamespace(
        text="caption",
        media_urls=[],
        media_types=[],
    )
    adapter._apply_telegram_group_observe_attribution = lambda event: event

    handled = []

    async def handle_message(event):
        handled.append(event)

    adapter.handle_message = handle_message

    downloads = []

    class UnverifiableMedia:
        file_size = unverifiable_size

        async def get_file(self):  # pragma: no cover - failure path assertion
            downloads.append(True)
            pytest.fail("unverifiable media must not be downloaded")

    media_fields = dict(
        caption=None,
        sticker=None,
        photo=None,
        voice=None,
        audio=None,
        video=None,
        video_note=None,
        document=None,
        media_group_id=None,
    )
    media_fields[media_field] = UnverifiableMedia()
    msg = SimpleNamespace(**media_fields)
    update = SimpleNamespace(message=msg, update_id=1)

    await TelegramAdapter._handle_media_message(adapter, update, SimpleNamespace())

    assert len(handled) == 1
    assert downloads == []
    assert handled[0].media_urls == []
    assert handled[0].media_types == []
    assert label in handled[0].text
    assert "could not be verified" in handled[0].text
    assert "unverifiable or over-limit size" in caplog.text


def test_telegram_media_size_allowed_accepts_only_positive_sizes_within_limit():
    adapter = object.__new__(TelegramAdapter)
    adapter._max_doc_bytes = 1024

    for size in (1, 1024):
        assert adapter._telegram_media_size_allowed(SimpleNamespace(file_size=size), "audio file") == (True, None)

    allowed, note = adapter._telegram_media_size_allowed(SimpleNamespace(file_size=1025), "audio file")
    assert allowed is False
    assert "exceeds" in note


@pytest.mark.asyncio
async def test_telegram_document_size_gate_rejects_negative_size_before_download(caplog):
    caplog.set_level("INFO")
    adapter = object.__new__(TelegramAdapter)
    adapter._max_doc_bytes = 1024
    downloads = []

    class NegativeSizeDocument:
        file_name = "notes.txt"
        mime_type = "text/plain"
        file_size = -1

        async def get_file(self):
            downloads.append(True)
            pytest.fail("documents with invalid sizes must not be downloaded")

    async def surface_failure(*_args):
        return None

    adapter._surface_media_cache_failure = surface_failure
    event = MessageEvent(text="caption")
    handled = await adapter._cache_inbound_document(
        SimpleNamespace(document=NegativeSizeDocument()),
        event,
    )

    assert handled is False
    assert downloads == []
    assert "could not be verified" in event.text
    assert "unverifiable or over-limit size" in caplog.text


def _voice_event(source, urls, text=""):
    return MessageEvent(
        text=text,
        message_type=MessageType.VOICE,
        source=source,
        media_urls=list(urls),
        media_types=["audio/ogg"] * len(urls),
    )




@pytest.mark.asyncio
async def test_voice_note_merged_during_pending_stt_is_transcribed():
    """A 2nd voice note merged into the pending event while the interrupt monitor's STT is in
    flight must not be dropped by the monitor publishing a transcript of the 1st note only."""
    from gateway.platforms.base import merge_pending_message_event

    runner = _runner()
    source = _source()
    stt_started = asyncio.Event()
    release = asyncio.Event()

    async def fake_enrich(text, paths, _clip_memo=None):
        stt_started.set()
        await release.wait()
        transcripts = [f"<{Path(p).name}>" for p in paths]
        return text + " ".join(transcripts), transcripts

    runner._enrich_message_with_transcription = fake_enrich
    pending = {}
    merge_pending_message_event(pending, "k", _voice_event(source, ["/tmp/A.ogg"]))
    event = pending["k"]

    monitor = asyncio.create_task(runner._transcribe_pending_audio_event_once(event, ""))
    await stt_started.wait()
    merge_pending_message_event(pending, "k", _voice_event(source, ["/tmp/B.ogg"]))
    release.set()
    await monitor

    drain_text, drain_transcripts = await runner._transcribe_pending_audio_event_once(event, "")

    assert drain_transcripts == ["<A.ogg>", "<B.ogg>"]
    assert "<B.ogg>" in drain_text


@pytest.mark.asyncio
async def test_caption_of_voice_note_merged_during_pending_stt_is_kept():
    """The interrupt path hands over a snapshot of the caption; the merged note's caption lands on
    ``event.text`` during the STT await and must reach both the interrupt and the cached drain text."""
    from gateway.platforms.base import merge_pending_message_event

    runner = _runner()
    source = _source()
    stt_started = asyncio.Event()
    release = asyncio.Event()

    async def fake_enrich(text, paths, _clip_memo=None):
        stt_started.set()
        await release.wait()
        transcripts = [f"<{Path(p).name}>" for p in paths]
        return " ".join(transcripts) + " | " + text, transcripts

    runner._enrich_message_with_transcription = fake_enrich
    pending = {}
    merge_pending_message_event(pending, "k", _voice_event(source, ["/tmp/A.ogg"], "first caption"))
    event = pending["k"]

    interrupt = asyncio.create_task(runner._transcribe_and_echo_pending_voice(
        event, None, source, event.text or "", log_context="Voice-priority-interrupt",
    ))
    await stt_started.wait()
    merge_pending_message_event(pending, "k", _voice_event(source, ["/tmp/B.ogg"], "second caption"))
    release.set()
    interrupt_text, _ = await interrupt

    drain_text, _ = await runner._transcribe_and_echo_pending_voice(
        event, None, source, event.text or "", log_context="Voice-drain",
    )

    for text in (interrupt_text, drain_text):
        assert "<B.ogg>" in text
        assert "first caption" in text
        assert "second caption" in text


@pytest.mark.asyncio
async def test_burst_of_merged_voice_notes_transcribes_each_clip_once():
    """STT is paid and delays the interrupt: a re-run after a merge must transcribe only the new
    clips, and so must the drain path's re-run after a later merge drops the cached result."""
    from gateway.platforms.base import merge_pending_message_event

    runner = _runner()
    source = _source()
    pending = {}
    merge_pending_message_event(pending, "k", _voice_event(source, ["/tmp/A.ogg"]))
    event = pending["k"]
    burst = ["/tmp/B.ogg", "/tmp/C.ogg", "/tmp/D.ogg"]
    calls = []

    async def fake_clip(path, *_stt):
        calls.append(Path(path).name)
        if burst:  # the next note of the burst arrives while this clip is being transcribed
            merge_pending_message_event(pending, "k", _voice_event(source, [burst.pop(0)]))
        await asyncio.sleep(0)
        return f"<{Path(path).name}>", f"<{Path(path).name}>"

    runner._transcribe_one_clip = fake_clip
    _, transcripts = await runner._transcribe_pending_audio_event_once(event)
    assert transcripts == ["<A.ogg>", "<B.ogg>", "<C.ogg>", "<D.ogg>"]

    merge_pending_message_event(pending, "k", _voice_event(source, ["/tmp/E.ogg"]))
    _, drain_transcripts = await runner._transcribe_pending_audio_event_once(event)

    assert drain_transcripts == ["<A.ogg>", "<B.ogg>", "<C.ogg>", "<D.ogg>", "<E.ogg>"]
    assert calls == ["A.ogg", "B.ogg", "C.ogg", "D.ogg", "E.ogg"]
