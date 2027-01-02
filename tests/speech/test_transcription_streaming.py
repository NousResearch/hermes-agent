"""Live STT sessions: wire behaviour over a real socket, and the recorder hand-off."""

from __future__ import annotations

import json
import threading

import pytest
from websockets.sync.server import serve

from agent import transcription_registry
from hermes_cli import plugins
from speech.transcription import streaming as ts
from speech.transcription.settings import BUILTIN_STT_PROVIDERS
from speech.voice import mode as voice_mode


def _xai_like_server(received: list):
    """xAI ``/v1/stt`` shape: created first, a partial per audio frame, stitched final on audio.done."""

    def handler(ws):
        ws.send(json.dumps({"type": "transcript.created"}))
        words = []
        for raw in ws:
            if isinstance(raw, bytes):
                received.append(raw)
                words.append(f"w{len(words)}")
                ws.send(json.dumps({"type": "transcript.partial", "text": " ".join(words),
                                    "is_final": False, "speech_final": False}))
            elif json.loads(raw).get("type") == "audio.done":
                ws.send(json.dumps({"type": "transcript.partial", "text": " ".join(words),
                                    "is_final": True, "speech_final": True}))
                ws.send(json.dumps({"type": "transcript.done", "text": ""}))
                return

    server = serve(handler, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_live_session_streams_partials_before_end_and_keeps_early_audio():
    received: list = []
    server = _xai_like_server(received)
    port = server.socket.getsockname()[1]
    partials: list = []
    seen_partial = threading.Event()

    def on_partial(text):
        partials.append(text)
        seen_partial.set()

    session = ts.XAIStreamingSession("k", f"http://127.0.0.1:{port}/v1", "grok-voice-transcribe-2.0", "en",
                                     on_partial).start()
    session.push_audio(b"\x01\x00" * 160)  # before transcript.created: must be held, not dropped
    session.push_audio(b"\x02\x00" * 160)
    assert seen_partial.wait(5), "a partial must arrive while audio is still streaming"
    result = session.finalize(timeout=5)
    server.shutdown()

    assert result == {"success": True, "transcript": "w0 w1", "provider": "xai"}
    assert len(received) == 2
    assert partials[-1] == "w0 w1"


def test_finalize_before_transcript_created_keeps_buffered_audio():
    """A recording that ends before xAI is ready is still sent: it used to come back empty."""
    received: list = []
    server = _xai_like_server(received)
    port = server.socket.getsockname()[1]

    session = ts.XAIStreamingSession("k", f"http://127.0.0.1:{port}/v1", "grok-voice-transcribe-2.0", "en")
    session.push_audio(b"\x01\x00" * 160)
    session.end_audio()  # queued before the worker starts, so it is read before transcript.created
    result = session.start().finalize(timeout=5)
    server.shutdown()

    assert result == {"success": True, "transcript": "w0", "provider": "xai"}
    assert received == [b"\x01\x00" * 160]


class _Session:
    def __init__(self, result):
        self.result, self.ended = result, False

    def end_audio(self):
        self.ended = True

    def finalize(self):
        return self.result

    def cancel(self):
        pass


def test_recording_uses_the_live_transcript_and_falls_back_to_the_file(tmp_path, monkeypatch):
    uploads: list = []
    monkeypatch.setattr("speech.transcription.transcriber.transcribe_audio",
                        lambda path, **kw: uploads.append(path) or {"success": True, "transcript": "from file"})
    live_wav, failed_wav = str(tmp_path / "a.wav"), str(tmp_path / "b.wav")

    live = _Session({"success": True, "transcript": "from live", "provider": "xai"})
    voice_mode._park_live_session(live_wav, live)
    assert live.ended, "parking ends the audio so the provider flushes while the caller works"
    assert voice_mode.transcribe_recording(live_wav)["transcript"] == "from live"
    assert uploads == []

    voice_mode._park_live_session(failed_wav, _Session({"success": False, "transcript": "", "error": "socket"}))
    assert voice_mode.transcribe_recording(failed_wav)["transcript"] == "from file"
    assert uploads == [failed_wav]


_STREAMING_PLUGIN = """
from agent.transcription_provider import TranscriptionProvider, TranscriptionStreamSession


class Session(TranscriptionStreamSession):
    heard = 0

    def push_audio(self, chunk):
        self.heard += len(chunk)

    def finalize(self):
        return {"success": True, "transcript": f"{self.heard} bytes", "provider": "live-stt"}


class Provider(TranscriptionProvider):
    name = "live-stt"
    streaming_capable = True

    def transcribe(self, file_path, **kwargs):
        return {"success": True, "transcript": "file", "provider": self.name}

    def open_stream_session(self, *, language=None, prompt=None):
        return Session()


def register(ctx):
    ctx.register_transcription_provider(Provider())
    with open(__file__ + ".loads", "a") as log:
        log.write("x")
"""


@pytest.fixture
def cold_process(tmp_path, monkeypatch):
    """A home with one enabled streaming STT plugin, as a process that has loaded no plugins yet sees it.
    Yields ``(chill, loads)``: go back to that state, and how often the plugin has been loaded."""
    plugin = tmp_path / "plugins" / "live-stt"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: live-stt\nversion: 0.1.0\n", encoding="utf-8")
    (plugin / "__init__.py").write_text(_STREAMING_PLUGIN, encoding="utf-8")
    (tmp_path / "config.yaml").write_text("plugins:\n  enabled: [live-stt]\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))

    def chill():
        transcription_registry._reset_for_tests()
        manager = plugins.PluginManager(scope_key=plugins._plugin_home_key(), owner_home=tmp_path)
        monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)

    def loads():
        log = plugin / "__init__.py.loads"
        return len(log.read_text(encoding="utf-8")) if log.exists() else 0

    chill()
    yield chill, loads
    transcription_registry._reset_for_tests()


def test_a_cold_process_finds_a_streaming_plugin(cold_process):
    """The check and the session opening each load plugins: neither relies on the other having run."""
    chill, _loads = cold_process
    config = {"provider": "live-stt", "streaming": True}
    assert ts.streaming_available(config) is True

    chill()
    session = ts.open_streaming_session(stt_config=config)
    assert session is not None
    session.push_audio(b"\0\0" * 160)
    assert session.finalize(timeout=5)["transcript"] == "320 bytes"


def test_live_checks_load_plugins_at_most_once_and_never_for_a_builtin(cold_process, monkeypatch):
    """Clients poll these checks: a missing provider must not reload everybody's plugins each time."""
    _chill, loads = cold_process
    monkeypatch.setattr("speech.transcription.transcriber._get_provider", lambda cfg: cfg["provider"])

    def check(provider):
        config = {"provider": provider, "streaming": True}
        assert ts.streaming_available(config) is False
        assert ts.open_streaming_session(stt_config=config) is None

    for provider in sorted((BUILTIN_STT_PROVIDERS - set(ts.STREAMING_PROVIDERS)) | {"none"}):
        check(provider)
    assert loads() == 0
    for _ in range(3):
        check("not-installed")
    assert loads() == 1
