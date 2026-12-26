"""OpenAI-compatible TTS: walk mp3 then wav when a backend rejects the format.

`_generate_openai_tts` derives ``response_format`` from the output extension,
so a ``.ogg`` target requests ``opus``. Servers that do not implement opus
reject the request with an HTTP 400/422 *before any bytes exist* — wav/pcm-only
self-hosted servers like Speaches/Kokoro (#161948) and mp3/pcm-only routes like
OpenRouter (#73470) — so the post-synthesis ``_repair_ogg_container`` hook
(which only rescues backends that silently *ignore* the parameter) never runs
and every voice reply fails. The fallback walks mp3 then wav and lets the
existing repair step rebuild the Ogg/Opus container. See issue #73470
(follow-up to #57184).
"""

from pathlib import Path

import pytest

from speech.synthesis import openai_compatible as tts_tool_openai
from tools import tts_tool


def _riff_wave(payload: bytes = b"pcm-bytes") -> bytes:
    """Minimal valid RIFF/WAVE (PCM mono 24 kHz 16-bit) so sniff_container claims it."""
    import struct

    fmt = struct.pack("<HHIIHH", 1, 1, 24000, 48000, 2, 16)
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<I", len(fmt)) + fmt
        + b"data" + struct.pack("<I", len(payload)) + payload
    )
    return b"RIFF" + struct.pack("<I", len(body)) + body


class _RejectResponseFormat(Exception):
    """Mimics the OpenAI SDK's UnprocessableEntityError shape."""

    def __init__(self, status_code: int = 422):
        self.status_code = status_code
        super().__init__(
            "Error code: 422 - {'detail': [{'type': 'literal_error', "
            "'loc': ['body', 'response_format'], "
            "'msg': \"Input should be 'mp3', 'flac', 'wav' or 'pcm'\", "
            "'input': 'opus'}]}"
        )


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._payload = payload

    def stream_to_file(self, output_path: str) -> None:
        Path(output_path).write_bytes(self._payload)


class _FakeSpeech:
    """WAV-only backend: rejects opus and mp3, succeeds on WAV."""

    def __init__(self, calls: list):
        self._calls = calls

    def create(self, **kwargs):
        self._calls.append(kwargs)
        if kwargs.get("response_format") != "wav":
            raise _RejectResponseFormat()
        return _FakeResponse(_riff_wave())


class _FakeAudio:
    def __init__(self, calls: list):
        self.speech = _FakeSpeech(calls)


class _FakeClient:
    def __init__(self, calls: list):
        self.audio = _FakeAudio(calls)
        self.closed = False

    def close(self) -> None:
        self.closed = True


# --------------------------------------------------------------------------
# _is_response_format_rejection
# --------------------------------------------------------------------------
class TestIsResponseFormatRejection:
    def test_422_naming_response_format_is_a_rejection(self):
        assert tts_tool_openai._is_response_format_rejection(_RejectResponseFormat(422))

    def test_400_naming_response_format_is_a_rejection(self):
        assert tts_tool_openai._is_response_format_rejection(_RejectResponseFormat(400))

    def test_other_4xx_is_not_a_rejection(self):
        err = _RejectResponseFormat(404)
        assert not tts_tool_openai._is_response_format_rejection(err)

    def test_422_not_naming_response_format_is_not_a_rejection(self):
        class _Other(Exception):
            status_code = 422

        assert not tts_tool_openai._is_response_format_rejection(_Other("bad voice id"))

    def test_error_without_status_code_is_not_a_rejection(self):
        assert not tts_tool_openai._is_response_format_rejection(
            RuntimeError("response_format is wrong but no status")
        )


# --------------------------------------------------------------------------
# _openai_speech_create_with_format_fallback
# --------------------------------------------------------------------------
class TestSpeechCreateFallback:
    def test_opus_rejection_walks_chain_to_wav(self):
        calls: list = []
        client = _FakeClient(calls)
        create_kwargs = {
            "model": "kokoro",
            "voice": "af_heart",
            "input": "hi",
            "response_format": "opus",
            "extra_headers": {"x-idempotency-key": "original"},
        }

        resp = tts_tool_openai._openai_speech_create_with_format_fallback(client, create_kwargs)

        assert isinstance(resp, _FakeResponse)
        assert [c["response_format"] for c in calls] == ["opus", "mp3", "wav"]
        # Retry is a distinct request → a fresh idempotency key, per step.
        assert calls[1]["extra_headers"]["x-idempotency-key"] != "original"
        assert (
            calls[2]["extra_headers"]["x-idempotency-key"]
            != calls[1]["extra_headers"]["x-idempotency-key"]
        )
        # Non-format kwargs are carried through unchanged.
        assert calls[1]["voice"] == "af_heart"
        assert calls[1]["input"] == "hi"

    def test_mp3_only_backend_recovered_via_chain(self):
        calls: list = []

        class _Mp3OnlySpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                if kwargs.get("response_format") != "mp3":
                    raise _RejectResponseFormat()
                return _FakeResponse(b"ID3mp3-bytes")

        client = _FakeClient(calls)
        client.audio.speech = _Mp3OnlySpeech()
        resp = tts_tool_openai._openai_speech_create_with_format_fallback(
            client, {"response_format": "opus"}
        )
        assert isinstance(resp, _FakeResponse)
        assert [c["response_format"] for c in calls] == ["opus", "mp3"]

    def test_non_format_error_on_mp3_retry_stops_the_chain(self):
        calls: list = []

        class _Mp3BrokenSpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                if kwargs.get("response_format") == "opus":
                    raise _RejectResponseFormat()
                raise RuntimeError("mp3 route down")

        client = _FakeClient(calls)
        client.audio.speech = _Mp3BrokenSpeech()
        with pytest.raises(RuntimeError, match="mp3 route down"):
            tts_tool_openai._openai_speech_create_with_format_fallback(
                client, {"response_format": "opus"}
            )
        # A non-format error at the mp3 step propagates; the chain must not walk on.
        assert [c["response_format"] for c in calls] == ["opus", "mp3"]

    def test_all_chain_formats_rejected_propagates(self):
        calls: list = []

        class _RejectAllSpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                raise _RejectResponseFormat()

        client = _FakeClient(calls)
        client.audio.speech = _RejectAllSpeech()
        with pytest.raises(_RejectResponseFormat):
            tts_tool_openai._openai_speech_create_with_format_fallback(
                client, {"response_format": "opus"}
            )
        assert [c["response_format"] for c in calls] == ["opus", "mp3", "wav"]

    def test_native_opus_support_makes_no_extra_call(self):
        calls: list = []

        class _OkSpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                return _FakeResponse(b"OggS-opus")

        client = _FakeClient(calls)
        client.audio.speech = _OkSpeech()

        resp = tts_tool_openai._openai_speech_create_with_format_fallback(
            client, {"response_format": "opus"}
        )

        assert isinstance(resp, _FakeResponse)
        assert len(calls) == 1

    def test_unrelated_error_propagates_without_retry(self):
        calls: list = []

        class _BoomSpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                raise RuntimeError("connection reset")

        client = _FakeClient(calls)
        client.audio.speech = _BoomSpeech()

        with pytest.raises(RuntimeError, match="connection reset"):
            tts_tool_openai._openai_speech_create_with_format_fallback(
                client, {"response_format": "opus"}
            )
        assert len(calls) == 1

    def test_mp3_rejection_is_not_retried(self):
        calls: list = []

        class _RejectSpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                raise _RejectResponseFormat()

        client = _FakeClient(calls)
        client.audio.speech = _RejectSpeech()

        # A non-opus target must not be relabeled; propagate.
        with pytest.raises(_RejectResponseFormat):
            tts_tool_openai._openai_speech_create_with_format_fallback(
                client, {"response_format": "mp3"}
            )
        assert len(calls) == 1

    @pytest.mark.parametrize("requested", ["wav", "flac", "pcm"])
    def test_non_opus_rejection_is_not_retried_as_wav(self, requested):
        """Only opus has a post-synthesis container repair. Retrying a rejected
        wav/flac/pcm request as WAV would write WAV bytes under a .wav/.flac/.pcm
        path, so those rejections must propagate untouched (#73470 review)."""
        calls: list = []

        class _RejectSpeech:
            def create(self, **kwargs):
                calls.append(kwargs)
                raise _RejectResponseFormat()

        client = _FakeClient(calls)
        client.audio.speech = _RejectSpeech()

        with pytest.raises(_RejectResponseFormat):
            tts_tool_openai._openai_speech_create_with_format_fallback(
                client, {"response_format": requested}
            )
        # No WAV retry — the single failed call is the only one.
        assert [c["response_format"] for c in calls] == [requested]


# --------------------------------------------------------------------------
# End-to-end through _generate_openai_tts (opus .ogg target recovers to WAV)
# --------------------------------------------------------------------------
def test_generate_openai_tts_recovers_from_opus_rejection(tmp_path, monkeypatch):
    calls: list = []
    client = _FakeClient(calls)
    # ``_generate_openai_tts`` builds its client via ``_origin()._import_openai_client()``,
    # and ``_origin()`` resolves to ``tools.tts_tool`` — patch the seam there.
    monkeypatch.setattr(tts_tool, "_import_openai_client", lambda: (lambda **kw: client))

    out = tmp_path / "reply.ogg"
    result = tts_tool_openai._generate_openai_tts(
        "testing",
        str(out),
        {},
        api_key="sk-test",
        base_url="http://speaches:8100/v1",
        model="speaches-ai/Kokoro-82M-v1.0-ONNX",
        voice="af_heart",
    )

    assert result == str(out)
    # opus requested first (from the .ogg extension), then mp3, then WAV.
    assert [c["response_format"] for c in calls] == ["opus", "mp3", "wav"]
    assert client.closed is True
    # The payload is a valid RIFF/WAVE, so the delivery repair step actually
    # runs on it now: sniff_container claims the WAV and the container is
    # rebuilt (transcode stubbed for determinism).
    from speech.synthesis import delivery as delivery_mod

    def _fake_transcode(path, **kw):
        Path(path).write_bytes(b"OggS" + b"\x00" * 8)
        return path

    monkeypatch.setattr("gateway.platforms.base.transcode_to_ogg_opus", _fake_transcode)
    repaired = delivery_mod._repair_ogg_container(str(out))
    assert repaired == str(out)
    assert out.read_bytes().startswith(b"OggS")
