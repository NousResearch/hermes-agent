"""Nous Subscription speech: once the gateway refuses the OpenAI model, speech moves to the FAL gateway."""

import io
import wave
from types import SimpleNamespace

import httpx
import openai
import pytest

from speech.synthesis import nous_speech, openai_compatible, streaming
from tools import tts_tool

PCM = b"\x01\x00" * 24000  # one second
RETIRED_AT_OPENAI = (404, {"code": "model_not_found"})
NO_LONGER_SOLD = (409, {"code": "BILLING_ERROR", "details": {"chargeIntentErrorCode": "unsupported_pricing_meter"}})


def _wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as clip:
        clip.setnchannels(1), clip.setsampwidth(2), clip.setframerate(24000)
        clip.writeframes(PCM)
    return buffer.getvalue()


@pytest.fixture
def gateway(monkeypatch):
    """A Nous audio gateway that refuses every model with ``seen.refusal``, and a FAL gateway that speaks."""
    seen = SimpleNamespace(openai=[], fal=[], refusal=RETIRED_AT_OPENAI, managed=True)

    def refuse(**kwargs):
        seen.openai.append(kwargs["model"])
        status, body = seen.refusal
        request = httpx.Request("POST", "https://openai-audio-gateway.example/v1/audio/speech")
        raise openai.APIStatusError("refused", response=httpx.Response(status, request=request), body=body)

    speech = SimpleNamespace(create=refuse, with_streaming_response=SimpleNamespace(create=refuse))
    sdk = lambda **_kwargs: SimpleNamespace(audio=SimpleNamespace(speech=speech))
    route = lambda: ("token", "https://openai-audio-gateway.example/v1", seen.managed)
    monkeypatch.setattr(openai, "OpenAI", sdk)
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: sdk)
    monkeypatch.setattr(streaming, "read_selection", lambda _tool: "nous")
    monkeypatch.setattr(streaming, "_resolve_openai_audio_client_config", route)
    monkeypatch.setattr(openai_compatible, "_resolve_openai_audio_client_config", route)
    monkeypatch.setattr(nous_speech, "_refused", set())
    monkeypatch.setattr(nous_speech, "_speak", lambda text, voice, _fmt: seen.fal.append((text, voice)) or _wav())
    return seen


@pytest.mark.parametrize("refusal", [RETIRED_AT_OPENAI, NO_LONGER_SOLD])
def test_speech_moves_to_fal_once_the_gateway_refuses_the_model(gateway, tmp_path, refusal):
    gateway.refusal = refusal
    out = tmp_path / "reply.wav"
    openai_compatible._generate_openai_tts("Is it done?", str(out), {"openai": {"voice": "onyx"}})
    with wave.open(str(out)) as clip:
        assert clip.readframes(clip.getnframes()) == PCM
    streamer = streaming.OpenAIStreamer({}, {"voice": "onyx"})
    chunks = list(streamer.stream("Next sentence."))
    assert b"".join(chunks) == PCM
    assert max(map(len, chunks)) <= len(PCM) // 5  # an interruption stops speech between chunks
    assert gateway.fal == [("Is it done?", "onyx"), ("Next sentence.", "onyx")]
    assert len(gateway.openai) == 1  # refused once, not once per sentence


@pytest.mark.parametrize("refusal, managed", [
    ((402, {"code": "BILLING_ERROR"}), True),
    ((409, {"code": "BILLING_ERROR", "details": {"chargeIntentErrorCode": "insufficient_funds"}}), True),
    ((503, None), True),
    ((409, NO_LONGER_SOLD[1]), False),
])
def test_any_other_refusal_is_reported(gateway, tmp_path, refusal, managed):
    gateway.refusal, gateway.managed = refusal, managed
    with pytest.raises(openai.APIStatusError):
        openai_compatible._generate_openai_tts("Hi", str(tmp_path / "x.wav"), {})
    with pytest.raises(openai.APIStatusError):
        list(streaming.OpenAIStreamer({}, {}).stream("Hi"))
    assert gateway.fal == []
