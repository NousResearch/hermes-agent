"""Voice mode off closes the microphone (#161255).

A finished take keeps the recorder's input stream open for the next one, so unless voice mode going
off closes it the OS lists the process as using the microphone until it exits. These drive the voice
RPCs over the real recorder and a fake PortAudio that only knows whether each stream is open.
"""

import types

import pytest

from gateway.config import Platform
from gateway.session_config import local_voice_transition
from hermes_cli import voice
from tui_gateway import server
from tui_gateway.transport import bind_transport, reset_transport

np = pytest.importorskip("numpy")

_TRANSPORT = types.SimpleNamespace(_closed=False, write=lambda _obj: True, close=lambda: None)


class _Microphone:
    """``sounddevice`` stand-in: every stream it opened, and a hook that runs while one is opening."""

    def __init__(self):
        self.streams, self.while_opening = [], None

    def InputStream(self, *, callback, **_kwargs):
        stream = types.SimpleNamespace(active=False, hear=lambda block: callback(block, len(block), None, None))

        def start():
            hook, self.while_opening = self.while_opening, None
            if hook:
                hook()
            stream.active = True
        stream.start = start
        stream.stop = stream.close = lambda: setattr(stream, "active", False)
        self.streams.append(stream)
        return stream

    @property
    def in_use(self) -> bool:
        return any(stream.active for stream in self.streams)


def _rpc(method: str, **params) -> dict:
    token = bind_transport(_TRANSPORT)
    try:
        return server.handle_request({"id": "v", "method": method, "params": params})["result"]
    finally:
        reset_transport(token)


@pytest.fixture
def mic(monkeypatch, tmp_path):
    microphone = _Microphone()
    monkeypatch.setattr("speech.voice.mode._import_audio", lambda: (microphone, np))
    monkeypatch.setattr("speech.voice.mode._recordings_dir", lambda: str(tmp_path))
    monkeypatch.setattr("speech.voice.mode._termux_voice_capture_available", lambda: False)
    monkeypatch.setattr(voice, "_play_beep", lambda **_kwargs: None)
    monkeypatch.setattr(voice, "_continuous_recorder", None)
    monkeypatch.setattr(voice, "_continuous_active", False)
    monkeypatch.setattr(voice, "_continuous_no_speech_count", 0)
    monkeypatch.setattr(server, "_tts_lease_async", lambda *_args: None)
    monkeypatch.setattr(server, "_voice_capture_sid", "")
    monkeypatch.setenv("HERMES_VOICE", "0")
    monkeypatch.setenv("HERMES_VOICE_TTS", "0")
    _rpc("voice.toggle", action="on")
    yield microphone
    voice.stop_continuous()


def _take(mic, monkeypatch, said: str = "", session_id: str = "") -> None:
    """One push-to-talk take that ends by itself on silence, as the recorder's silence callback does."""
    monkeypatch.setattr(voice, "transcribe_recording", lambda _path: {"success": True, "transcript": said})
    assert _rpc("voice.record", action="start", session_id=session_id)["status"] == "recording"
    if said:
        mic.streams[-1].hear(np.full((16000, 1), 9000, dtype=np.int16))
    voice._continuous_on_silence()


def test_voice_off_closes_the_stream_a_finished_take_left_open(mic, monkeypatch):
    _take(mic, monkeypatch, "hello")
    assert mic.in_use, "between takes the recorder keeps its stream"

    _rpc("voice.toggle", action="off")
    assert not mic.in_use

    _rpc("voice.toggle", action="on")
    _rpc("voice.record", action="start")
    assert mic.streams[-1].active and len(mic.streams) == 2, "the next take opens a new stream"


def test_voice_off_during_a_take_closes_its_stream(mic):
    _rpc("voice.record", action="start")
    voice.release_microphone()
    assert mic.in_use, "a take that started meanwhile keeps its stream"
    _rpc("voice.toggle", action="off")
    assert not mic.in_use


def test_voice_off_while_the_stream_is_opening_closes_it(mic, monkeypatch):
    """``voice.toggle`` and ``voice.record`` run on different pool threads, so off can land inside the open."""
    states = []
    monkeypatch.setattr(server, "_emit", lambda _event, _sid, payload=None: states.append((payload or {}).get("state")))
    mic.while_opening = lambda: _rpc("voice.toggle", action="off")

    _rpc("voice.record", action="start")

    assert not mic.in_use
    assert "listening" not in states


def test_a_spoken_stop_phrase_closes_the_stream(mic, monkeypatch):
    _take(mic, monkeypatch, "stop")
    assert not mic.in_use


def test_the_no_speech_limit_closes_the_stream(mic, monkeypatch):
    """Clients show voice off after ``no_speech_limit`` and send no ``voice.toggle``."""
    _take(mic, monkeypatch)
    _take(mic, monkeypatch)
    assert mic.in_use
    _take(mic, monkeypatch)
    assert not mic.in_use


def test_a_sessions_own_voice_off_closes_only_its_capture(mic, monkeypatch):
    _take(mic, monkeypatch, "hello", session_id="mine")

    local_voice_transition(types.SimpleNamespace(platform=Platform.LOCAL, chat_id="other"), "off")
    assert mic.in_use

    local_voice_transition(types.SimpleNamespace(platform=Platform.LOCAL, chat_id="mine"), "off")
    assert not mic.in_use
