"""/api/audio/speak-stream — desktop streaming TTS over WebSocket."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock
from urllib.parse import urlencode

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from hermes_cli import web_server
import hermes_cli.web_server_gateway as _web_server_gateway


@pytest.fixture
def stream_client(monkeypatch, _isolate_hermes_home):
    previous_auth_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False

    client = TestClient(web_server.app)
    try:
        yield client
    finally:
        close = getattr(client, "close", None)
        if close is not None:
            close()
        if previous_auth_required is None:
            if hasattr(web_server.app.state, "auth_required"):
                delattr(web_server.app.state, "auth_required")
        else:
            web_server.app.state.auth_required = previous_auth_required


def _url(token: str | None = None) -> str:
    return f"/api/audio/speak-stream?{urlencode({'token': token or web_server._SESSION_TOKEN})}"


def _managed_openai_stream(monkeypatch, config: str = ""):
    """Select Nous TTS on a mocked managed route; returns (route, OpenAI mock, create mock, response)."""
    from speech.synthesis import openai_compatible

    monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(
        "tts:\n  provider: nous\n" + config, encoding="utf-8"
    )
    route = ("managed", "https://audio.example/v1", True)
    monkeypatch.setattr(openai_compatible, "_managed_openai_audio_route", lambda: route)
    client = MagicMock()
    monkeypatch.setattr("openai.OpenAI", client)
    create = client.return_value.audio.speech.with_streaming_response.create
    response = create.return_value.__enter__.return_value
    response.headers = {}
    response.iter_bytes.return_value = [b"\x01\x02"]
    return route, client, create, response


def _speak(stream_client, *sentences: str) -> dict:
    with stream_client.websocket_connect(_url()) as conn:
        for i, text in enumerate(sentences):
            conn.send_json({"text": text, "done": i == len(sentences) - 1})
        start = conn.receive_json()
        assert start["type"] == "start"
        audio = b""
        while True:
            frame = conn.receive()
            if frame.get("bytes") is not None:
                audio += frame["bytes"]
            elif json.loads(frame["text"]) == {"type": "end"}:
                break
        assert audio == b"\x01\x02" * len(sentences)
    return start


@pytest.mark.parametrize("direct_key", [None, "personal"])
def test_nous_speak_stream_uses_only_the_managed_route(stream_client, monkeypatch, direct_key):
    from speech.synthesis import openai_compatible
    from speech.voice.client_config import resolve_client_voice_config

    monkeypatch.setenv("OPENAI_API_KEY", direct_key or "")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://personal.example/v1")
    route, client, create, _ = _managed_openai_stream(monkeypatch, "  openai:\n    model: custom-voice\n")
    assert resolve_client_voice_config()["tts"]["mode"] == "relay"

    _speak(stream_client, "Hello there.")

    client.assert_called_once_with(api_key=route[0], base_url=route[1])
    assert create.call_args.kwargs["model"] == openai_compatible.DEFAULT_OPENAI_MODEL


def test_nous_speak_stream_sends_one_idempotency_key_per_sentence(stream_client, monkeypatch):
    _, _, create, _ = _managed_openai_stream(monkeypatch)

    _speak(stream_client, "The first sentence is long enough to stand alone. ",
           "The second sentence is also long enough to stand alone.")

    keys = [c.kwargs.get("extra_headers", {}).get("x-idempotency-key") for c in create.call_args_list]
    assert len(keys) == 2 and all(keys) and keys[0] != keys[1]


@pytest.mark.parametrize(("config", "speed"), [
    ("  speed: 1.75\n", 1.75),
    ("  speed: 1.75\n  openai:\n    speed: 1.5\n", 1.5),
    ("  speed: 0.1\n", 0.25),
    ("  speed: 6\n", 4.0),
    ("", None),
])
def test_nous_speak_stream_keeps_the_configured_speed(stream_client, monkeypatch, config, speed):
    _, _, create, _ = _managed_openai_stream(monkeypatch, config)

    _speak(stream_client, "Hello there.")

    assert create.call_args.kwargs.get("speed") == speed


@pytest.mark.parametrize(("headers", "rate"), [({}, 24000), ({"x-audio-sample-rate": "32000"}, 32000)])
def test_nous_speak_stream_ignores_a_custom_servers_sample_rate(stream_client, monkeypatch, headers, rate):
    _, _, _, response = _managed_openai_stream(monkeypatch, "  openai:\n    pcm_sample_rate: 44100\n")
    response.headers = headers

    assert _speak(stream_client, "Hello there.")["sample_rate"] == rate


class _FakeStreamer:
    sample_rate = 24000
    channels = 1

    def __init__(self, chunks):
        self.chunks = chunks
        self.requests: list[str] = []

    def stream(self, text):
        self.requests.append(text)
        yield from self.chunks


def _patch_provider(monkeypatch, streamer, cap=4000):
    monkeypatch.setattr("speech.synthesis.streaming.resolve_streaming_provider", lambda cfg: streamer)
    monkeypatch.setattr("tools.tts_tool._load_tts_config", dict)
    monkeypatch.setattr("tools.tts_tool._get_provider", lambda cfg: "fake")
    monkeypatch.setattr("tools.tts_tool._resolve_max_text_length", lambda provider, cfg: cap)


class _RateLearningStreamer(_FakeStreamer):
    """Mimics the OpenAI-compatible streamer: the true PCM rate is only known once
    the endpoint's response headers arrive inside stream()."""

    def stream(self, text):
        self.sample_rate = 44100
        yield from super().stream(text)


def test_start_frame_carries_rate_learned_during_first_stream(stream_client, monkeypatch):
    streamer = _RateLearningStreamer([b"\x01\x02"])
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "Hello there.", "done": True}))
        assert conn.receive_json() == {"type": "start", "sample_rate": 44100, "channels": 1}
        assert conn.receive_bytes() == b"\x01\x02"
        assert conn.receive_json() == {"type": "end"}


def test_streams_pcm_frames_then_end(stream_client, monkeypatch):
    streamer = _FakeStreamer([b"\x01\x02\x03\x04", b"\x05\x06"])
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "Hello there.", "done": True}))
        start = conn.receive_json()
        assert start == {"type": "start", "sample_rate": 24000, "channels": 1}

        assert conn.receive_bytes() == b"\x01\x02\x03\x04"
        assert conn.receive_bytes() == b"\x05\x06"
        assert conn.receive_json() == {"type": "end"}

    assert streamer.requests == ["Hello there."]


def test_short_cjk_opener_is_synthesized_alone_with_configured_min_len(stream_client, monkeypatch):
    """speak_stream_ws cuts with the requesting profile's tts.streaming.min_len (#96927): a 7-char
    CJK opener gets its own provider request instead of riding behind the second sentence."""
    streamer = _FakeStreamer([b"\x00\x00"])
    _patch_provider(monkeypatch, streamer)
    monkeypatch.setattr("tools.tts_tool._load_tts_config", lambda: {"streaming": {"min_len": 6}})

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "记得，叫团团. 然后我们再说第二句话，这一句要长一些才行. ", "done": True}))
        # The start frame is deferred until the first PCM chunk (rate learned from the endpoint).
        assert conn.receive_json()["type"] == "start"
        while True:
            message = conn.receive()
            if message.get("bytes") is None:
                assert json.loads(message["text"]) == {"type": "end"}
                break

    assert streamer.requests[0] == "记得，叫团团.", streamer.requests








def test_long_text_is_split_across_provider_requests(stream_client, monkeypatch):
    streamer = _FakeStreamer([b"\x00\x00"])
    _patch_provider(monkeypatch, streamer, cap=24)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(
            json.dumps(
                {"text": "First sentence here. Second sentence here. Third one.", "done": True}
            )
        )
        assert conn.receive_json()["type"] == "start"
        # One PCM frame per split piece, then end.
        frames = 0
        while True:
            message = conn.receive()
            if message.get("bytes") is not None:
                frames += 1
            else:
                assert json.loads(message["text"]) == {"type": "end"}
                break

    assert len(streamer.requests) > 1
    assert frames == len(streamer.requests)
    # Nothing lost in the split: every sentence reached the provider.
    joined = " ".join(streamer.requests)
    for fragment in ("First sentence here.", "Second sentence here.", "Third one."):
        assert fragment in joined


def test_split_text_respects_cap_and_preserves_content():
    text = "Alpha beta. Gamma delta epsilon. Zeta eta theta iota kappa."
    pieces = _web_server_gateway._split_text_for_speak_stream(text, 30)
    assert pieces
    assert all(len(piece) <= 30 for piece in pieces)
    joined = " ".join(pieces)
    for word in text.replace(".", "").split():
        assert word in joined


def test_edge_speak_stream_speaks_each_sentence_instead_of_whole_text_fallback(
    stream_client, monkeypatch, tmp_path
):
    """Edge has no chunked API, but the documented path is per-sentence sync
    synthesis. speak-stream must stream that PCM — not ``type: fallback``,
    which makes Desktop POST the whole reply and wait for it.
    """
    first = "The first spoken sentence is long enough to stand alone."
    second = "The second spoken sentence is also long enough to stand alone."
    reply = f"{first} {second}"
    pcm = [b"\x11\x00\x22\x00", b"\x33\x00\x44\x00"]
    calls: list[str] = []
    pcm_for: dict[str, bytes] = {}

    def fake_tts(*args, **kwargs):
        raw = kwargs.get("text") if "text" in kwargs else (args[0] if args else "")
        text = raw if isinstance(raw, str) else ""
        calls.append(text)
        path = kwargs.get("output_path") or str(tmp_path / f"sent-{len(calls)}.mp3")
        # Edge's sync tool writes MP3 bytes, not a WAV container.
        with open(path, "wb") as fh:
            fh.write(b"ID3not-a-wav")
        pcm_for[path] = pcm[len(calls) - 1]
        return json.dumps({"success": True, "file_path": path, "file_paths": [path]})

    def fake_ffmpeg(_ffmpeg, args, **_kwargs):
        import subprocess

        path = args[args.index("-i") + 1]
        assert "s16le" in args and "pipe:1" in args
        return subprocess.CompletedProcess(args, 0, stdout=pcm_for[path], stderr=b"")

    monkeypatch.setattr("speech.synthesis.streaming.resolve_streaming_provider", lambda cfg: None)
    monkeypatch.setattr(
        "tools.tts_tool._load_tts_config",
        lambda: {"provider": "edge", "streaming": {"min_len": 6}},
    )
    monkeypatch.setattr("tools.tts_tool._get_provider", lambda cfg: "edge")
    monkeypatch.setattr("tools.tts_tool._resolve_max_text_length", lambda provider, cfg: 4000)
    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)
    monkeypatch.setattr("speech.synthesis.delivery._ffmpeg_run", fake_ffmpeg)
    monkeypatch.setattr("shutil.which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": reply, "done": True}))
        frames = []
        while True:
            message = conn.receive()
            if message.get("bytes") is not None:
                frames.append(message["bytes"])
                continue
            frames.append(json.loads(message["text"]))
            if frames[-1].get("type") in {"end", "fallback"}:
                break

    assert {"type": "fallback"} not in frames
    assert frames[0] == {"type": "start", "sample_rate": 24000, "channels": 1}
    assert frames[-1] == {"type": "end"}
    assert frames[1:-1] == pcm
    assert len(calls) == 2
    assert first in calls[0] and second not in calls[0]
    assert second in calls[1] and first not in calls[1]
    assert reply not in calls


class _RejectingStreamer(_FakeStreamer):
    def stream(self, text):
        raise RuntimeError("ElevenLabs HTTP 401: invalid_api_key")
        yield b""  # pragma: no cover - makes this a generator


def test_failed_synthesis_fallback_says_why(stream_client, monkeypatch):
    """A rejected key ends the stream with ``fallback`` AND the reason, so Desktop can tell the
    user why replies are unspoken instead of going silent."""
    _patch_provider(monkeypatch, _RejectingStreamer([]))

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "Hello there, this is a reply.", "done": True}))
        frame = conn.receive_json()

    assert frame["type"] == "fallback"
    assert "invalid_api_key" in frame["error"] and "401" in frame["error"]


class _IncrementalStreamer:
    """Incremental provider fake for speak-stream: one PCM frame per fed delta."""

    sample_rate = 24000
    channels = 1
    supports_streaming = True

    def __init__(self, tts_config=None, section=None, *, chunk=b"\x01\x02", open_error=None):
        self.calls: list = []
        self.requests: list[str] = []
        self._chunk = chunk
        self._open_error = open_error
        self._q: queue.Queue = queue.Queue()
        self._session_done = threading.Event()

    # Mirrors StreamingTTSProvider.session_done (the public end-of-stream signal).
    session_done = property(lambda self: self._session_done)

    @staticmethod
    def available():
        return True

    def stream(self, text):
        self.requests.append(text)
        yield b"\x09\x08"

    def open_session(self):
        self.calls.append("open")
        if self._open_error is not None:
            raise self._open_error
        self._session_done.clear()

    def feed(self, text_delta):
        self.calls.append(("feed", text_delta))
        self._q.put(self._chunk)

    def iter_audio(self, timeout=0.0):
        if timeout:
            try:
                yield self._q.get(timeout=timeout)
            except queue.Empty:
                return
        while True:
            try:
                yield self._q.get_nowait()
            except queue.Empty:
                return

    def flush(self):
        self.calls.append("flush")
        self._session_done.set()

    def close_session(self):
        self.calls.append("close")


def _receive_speak_frames(conn) -> tuple[dict, bytes, dict]:
    start = conn.receive_json()
    audio = b""
    while True:
        frame = conn.receive()
        if frame.get("bytes") is not None:
            audio += frame["bytes"]
        else:
            return start, audio, json.loads(frame["text"])


def test_speak_stream_incremental_forwards_deltas_and_streams_pcm(stream_client, monkeypatch):
    """supports_streaming providers get deltas forwarded and audio drained as it arrives,
    not buffered until a sentence boundary."""
    streamer = _IncrementalStreamer()
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "The compass ", "done": False}))
        conn.send_text(json.dumps({"text": "holds steady.", "done": True}))
        start, audio, end = _receive_speak_frames(conn)

    assert start == {"type": "start", "sample_rate": 24000, "channels": 1}
    assert end == {"type": "end"}
    assert streamer.requests == [], "incremental provider must not use the sentence stream() path"
    kinds = [c[0] if isinstance(c, tuple) else c for c in streamer.calls]
    feeds = [c[1] for c in streamer.calls if isinstance(c, tuple)]
    assert kinds == ["open", "feed", "feed", "feed", "flush", "close"], streamer.calls
    assert "".join(feeds) == "The compass holds steady.", feeds
    assert audio == b"\x01\x02" * len(feeds)


def test_speak_stream_incremental_open_failure_falls_back_to_sentence_path(stream_client, monkeypatch):
    streamer = _IncrementalStreamer(open_error=RuntimeError("ws handshake refused"))
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "Hello there.", "done": True}))
        start, audio, end = _receive_speak_frames(conn)

    assert start["type"] == "start" and end == {"type": "end"}
    assert audio == b"\x09\x08", "reply went silent after open_session failed"
    assert streamer.requests == ["Hello there."]
    assert streamer.calls[0] == "open"


def test_speak_stream_discovers_plugins_before_resolving_streamer(stream_client, monkeypatch):
    """A plugin streamer registered into speech.synthesis.streaming._REGISTRY from the
    plugin entry point must be found on the first speak-stream connect."""
    from speech.synthesis import streaming as ts

    class _PluginStreamer(_IncrementalStreamer):
        pass

    discovered: list[bool] = []

    def _fake_discover(force=False):
        discovered.append(force)
        monkeypatch.setitem(ts._REGISTRY, "plugin-incr", _PluginStreamer)

    monkeypatch.setattr("hermes_cli.plugins._ensure_plugins_discovered", _fake_discover)
    monkeypatch.setattr("tools.tts_tool._load_tts_config", lambda: {"provider": "plugin-incr"})
    monkeypatch.setattr("tools.tts_tool._get_provider", lambda cfg: "plugin-incr")
    monkeypatch.setattr("tools.tts_tool._resolve_max_text_length", lambda provider, cfg: 4000)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({"text": "Hello there.", "done": True}))
        start, audio, end = _receive_speak_frames(conn)

    assert discovered == [False], "speak-stream resolved the streamer without plugin discovery"
    assert start["type"] == "start" and end == {"type": "end"}
    assert audio == b"\x01\x02"


# The desktop speak-stream dispatcher must project deltas through the same
# incremental text projection as the CLI pump: the joined feeds equal the
# complete-text projection of the joined input.
@pytest.mark.parametrize("chunks", [
    ["Good morning."],
    ["Good ", "morning."],
    ["Good", " morning."],
    ["Good", " ", "morning."],
    ["Act", "ive."],
    ["**Bright", " day**."],
    ["12", "% today."],
])
def test_speak_stream_incremental_projection_matches_complete_text(chunks, stream_client, monkeypatch):
    from speech.synthesis.text_normalize import prepare_spoken_text

    streamer = _IncrementalStreamer()
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        for i, chunk in enumerate(chunks):
            conn.send_text(json.dumps({"text": chunk, "done": i == len(chunks) - 1}))
        start, _audio, end = _receive_speak_frames(conn)

    assert start["type"] == "start" and end == {"type": "end"}
    feeds = [c[1] for c in streamer.calls if isinstance(c, tuple)]
    assert "".join(feeds) == prepare_spoken_text("".join(chunks)), feeds
