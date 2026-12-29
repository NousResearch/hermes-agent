"""OpenAI retires every ``/v1/audio/speech`` model on 2027-01-06: once it refuses the configured one,
speech moves to the Realtime API. The wire runs against a loopback WebSocket server."""

import base64
import json
import socket
import socketserver
import threading
import wave
from types import SimpleNamespace

import httpx
import openai
import pytest

from speech.synthesis import openai_compatible, openai_realtime, streaming
from tools import tts_tool

PCM = b"\x01\x00" * 2400


def _refusal(status):
    request = httpx.Request("POST", "https://api.openai.com/v1/audio/speech")
    body = {"code": "model_not_found", "message": "The model has been deprecated"}
    return openai.APIStatusError("refused", response=httpx.Response(status, request=request), body=body)


@pytest.fixture
def wire(monkeypatch):
    """A Speech API that refuses every request, and a Realtime API that reads. Records both."""
    from websockets.sync.server import serve

    seen = SimpleNamespace(speech=[], urls=[], sessions=[], scripts=[], status=404)

    def realtime(ws):
        seen.sessions.append(json.loads(ws.recv())["session"])
        for message in ws:
            seen.scripts.append(json.loads(message)["response"]["input"][0]["content"][0]["text"].split('"""')[1].strip())
            ws.send(json.dumps({"type": "response.output_audio.delta", "delta": base64.b64encode(PCM).decode()}))
            ws.send(json.dumps({"type": "response.done", "response": {"status": "completed"}}))

    server = serve(realtime, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    seen.port = server.socket.getsockname()[1]
    stream = httpx.Client.stream

    def dial(self, method, url, **kwargs):
        seen.urls.append(url)
        return stream(self, method, f"http://127.0.0.1:{seen.port}/", **kwargs)

    def refuse(**kwargs):
        seen.speech.append(kwargs["model"])
        raise _refusal(seen.status)

    speech = SimpleNamespace(create=refuse, with_streaming_response=SimpleNamespace(create=refuse))
    sdk = lambda **_kwargs: SimpleNamespace(audio=SimpleNamespace(speech=speech))
    monkeypatch.setattr(httpx.Client, "stream", dial)
    monkeypatch.setattr(openai, "OpenAI", sdk)
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: sdk)
    monkeypatch.setattr(openai_realtime, "_refused", set())
    yield seen
    server.shutdown()


def test_speech_moves_to_realtime_once_openai_refuses_the_retired_model(wire, monkeypatch, tmp_path):
    section = {"model": "gpt-4o-mini-tts", "voice": "onyx", "api_key": "key-a", "instructions": "Calm."}
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"openai": section})
    out = tmp_path / "reply.wav"

    openai_compatible._generate_openai_tts("Is it done?", str(out), {"openai": section})
    with wave.open(str(out)) as clip:
        assert (clip.getframerate(), clip.readframes(clip.getnframes())) == (24000, PCM)
    assert b"".join(streaming.OpenAIStreamer({}, section).stream("Next sentence.")) == PCM

    assert wire.speech == ["gpt-4o-mini-tts"]  # refused once, not once per sentence
    assert wire.urls == ["https://api.openai.com/v1/realtime?model=gpt-realtime-2.1-mini"] * 2
    assert wire.scripts == ["Is it done?", "Next sentence."]
    assert {s["audio"]["output"]["voice"] for s in wire.sessions} == {"cedar"}  # Realtime has no onyx
    assert all(s["instructions"].endswith("Delivery: Calm.") for s in wire.sessions)
    assert openai_realtime.realtime_model_for("gpt-4o-mini-tts", "key-b", None) is None

    # The model silently stops partway through a long script, so it only ever gets short ones.
    wire.scripts.clear()
    long = " ".join(f"Sentence number {n} of a long reply." for n in range(100)) + " " + "x" * 1200
    list(streaming.OpenAIStreamer({}, section).stream(long))
    assert "".join(wire.scripts).replace(" ", "") == long.replace(" ", "")
    assert max(map(len, wire.scripts)) <= 500


@pytest.mark.parametrize("status, section", [
    (429, {"model": "gpt-4o-mini-tts"}),
    (404, {"model": "gpt-4o-mini-tts", "base_url": "http://speech.example/v1"}),
    (404, {"model": "my-typo"}),
])
def test_any_other_refusal_is_reported_not_rerouted(wire, tmp_path, status, section):
    wire.status = status
    with pytest.raises(openai.APIStatusError):
        openai_compatible._generate_openai_tts("Hi", str(tmp_path / "x.wav"), {"openai": section}, api_key="key-a")
    with pytest.raises(openai.APIStatusError):
        list(streaming.OpenAIStreamer({}, {**section, "api_key": "key-a"}).stream("Hi"))
    assert wire.urls == []


def test_realtime_speech_goes_through_the_proxy_the_speech_api_used(wire, monkeypatch):
    """ALL_PROXY with SOCKS: the OpenAI SDK dials it today, a plain ``websockets.connect`` does not."""
    asked = []

    def pump(source, sink):
        try:
            while data := source.recv(65536):
                sink.sendall(data)
            sink.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # the other side hung up first

    class Socks5(socketserver.BaseRequestHandler):
        def handle(self):
            self.request.recv(3)
            self.request.sendall(b"\x05\x00")
            asked.append(self.request.recv(512))
            self.request.sendall(b"\x05\x00\x00\x01" + bytes(6))
            with socket.create_connection(("127.0.0.1", wire.port)) as upstream:
                threading.Thread(target=pump, args=(upstream, self.request), daemon=True).start()
                pump(self.request, upstream)

    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), Socks5) as proxy:
        proxy.daemon_threads = True
        threading.Thread(target=proxy.serve_forever, daemon=True).start()
        monkeypatch.setenv("ALL_PROXY", f"socks5://127.0.0.1:{proxy.server_address[1]}")
        section = {"model": "gpt-realtime-2.1-mini", "api_key": "key-a"}
        assert b"".join(streaming.OpenAIStreamer({}, section).stream("Behind a proxy.")) == PCM
        proxy.shutdown()
    assert len(asked) == 1
