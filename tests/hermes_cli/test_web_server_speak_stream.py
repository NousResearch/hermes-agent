"""/api/audio/speak-stream — desktop streaming TTS over WebSocket."""

from __future__ import annotations

import json
import os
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


class _FailNthSentenceStreamer(_FakeStreamer):
    """Fails like an Edge TTS 1006 drop on the given request number(s), then speaks the rest."""

    def __init__(self, chunks, fail_on):
        super().__init__(chunks)
        self.fail_on = {fail_on} if isinstance(fail_on, int) else set(fail_on)

    def stream(self, text):
        self.requests.append(text)
        if len(self.requests) in self.fail_on:
            raise RuntimeError("ConnectionClosedBeforeAudio: server closed the connection (1006)")
        yield from self.chunks


class _FailAfterFirstStreamer(_FakeStreamer):
    """Speaks the first sentence, then every later one fails."""

    def stream(self, text):
        self.requests.append(text)
        if len(self.requests) > 1:
            raise RuntimeError("ConnectionClosedBeforeAudio: server closed the connection (1006)")
        yield from self.chunks


def test_failed_first_sentence_falls_back_so_the_reply_can_be_replayed(stream_client, monkeypatch):
    """Nothing has been spoken yet when the first sentence fails: keep main's `fallback`, which
    makes the client replay the whole reply. Skipping it would lose that sentence behind a normal
    `end` — the client would never know part of the reply was never spoken."""
    streamer = _FailNthSentenceStreamer([b"\x01\x02"], fail_on=1)
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({
            "text": "The first sentence dies on the wire. The second sentence is never asked for.",
            "done": True,
        }))
        frame = conn.receive_json()

    assert frame["type"] == "fallback"
    assert "ConnectionClosedBeforeAudio" in frame["error"]
    assert len(streamer.requests) == 1


def test_one_failed_later_sentence_does_not_silence_the_rest(stream_client, monkeypatch):
    streamer = _FailNthSentenceStreamer([b"\x01\x02"], fail_on=2)
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({
            "text": "The first sentence speaks. The second sentence dies on the wire. The third sentence still speaks.",
            "done": True,
        }))
        frames = []
        while True:
            message = conn.receive()
            if message.get("bytes") is not None:
                frames.append(message["bytes"])
                continue
            frames.append(json.loads(message["text"]))
            if frames[-1].get("type") in {"end", "fallback"}:
                break

    assert len(streamer.requests) == 3
    assert frames[0]["type"] == "start"
    assert frames[-1] == {"type": "end"}
    assert frames.count(b"\x01\x02") == 2


def test_failed_sentences_do_not_accumulate_when_they_are_not_consecutive(stream_client, monkeypatch):
    """A spoken sentence resets the consecutive-failure streak: two occasional 1006 drops in
    one reply must not stop it the way two in a row would."""
    streamer = _FailNthSentenceStreamer([b"\x01\x02"], fail_on={2, 4})
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({
            "text": ("One sentence speaks loudly here. Two sentence dies on the wire. "
                     "Three sentence speaks loudly here. Four sentence dies on the wire. "
                     "Five sentence still speaks loudly."),
            "done": True,
        }))
        frames = []
        while True:
            message = conn.receive()
            if message.get("bytes") is not None:
                frames.append(message["bytes"])
                continue
            frames.append(json.loads(message["text"]))
            if frames[-1].get("type") in {"end", "fallback"}:
                break

    assert len(streamer.requests) == 5
    assert frames[-1] == {"type": "end"}
    assert frames.count(b"\x01\x02") == 3


def test_two_consecutive_failures_stop_trying_after_audio_started(stream_client, monkeypatch):
    """The provider goes down mid-reply: stop after two failures in a row instead of grinding
    through the remaining sentences (each one costs a full retry window)."""
    streamer = _FailAfterFirstStreamer([b"\x01\x02"])
    _patch_provider(monkeypatch, streamer)

    with stream_client.websocket_connect(_url()) as conn:
        conn.send_text(json.dumps({
            "text": ("The first sentence speaks. The second sentence fails. "
                     "The third sentence fails. The fourth one is never tried."),
            "done": True,
        }))
        frames = []
        while True:
            message = conn.receive()
            if message.get("bytes") is not None:
                frames.append(message["bytes"])
                continue
            frames.append(json.loads(message["text"]))
            if frames[-1].get("type") in {"end", "fallback"}:
                break

    assert len(streamer.requests) == 3
    assert frames[0]["type"] == "start"
    assert frames[-1] == {"type": "end"}
    assert b"\x01\x02" in frames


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
