"""The local whisper path must report silence the same way the cloud providers do.

Before this, a local (faster-whisper) run that heard nothing returned an ordinary empty success:
the caller could not tell "the user said nothing / the capture was silent" apart from "the engine
produced no text", and the only trace was faster-whisper's own INFO line about the VAD drop.

Cloud providers already return the ``no_speech`` envelope for the same physical event
(``speech/transcription/cloud.py``), and ``transcribe_recording`` documents the semantics it must
honour: ``no_speech`` = heard no words, not a failure, so a voice loop re-listens quietly instead
of surfacing a hard error. These tests pin the local path to that contract, and pin the
rate-limit on the new WARNING: silence is routine in a continuous loop, so it must not log once
per quiet turn.
"""

import logging
from types import SimpleNamespace

import pytest

from speech.transcription import transcriber
from speech.voice import mode as voice_mode


class _EmptyModel:
    """Stands in for a loaded faster-whisper model that decoded nothing (silent input)."""

    supported_languages = None

    def transcribe(self, file_path, **kwargs):
        return iter(()), SimpleNamespace(language="en", duration=4.0)


@pytest.fixture()
def silent_clip(tmp_path):
    # Contents are irrelevant: the model is stubbed, so nothing decodes this file.
    path = tmp_path / "silent.wav"
    path.write_bytes(b"RIFF....WAVE")
    return str(path)


def _stub_empty_local(monkeypatch):
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_get_or_load_local_model", lambda *a, **k: _EmptyModel())
    monkeypatch.setattr(transcriber, "build_local_transcribe_kwargs", lambda *a, **k: {})


def test_local_empty_transcript_returns_no_speech_envelope(monkeypatch, silent_clip):
    _stub_empty_local(monkeypatch)

    result = transcriber._transcribe_local(silent_clip, "base")

    assert result["transcript"] == ""
    assert result["no_speech"] is True
    # The wording matters: the desktop endpoint special-cases silence by matching this phrase.
    assert "empty transcript" in result["error"].lower()


def test_local_no_speech_warning_is_rate_limited(monkeypatch, silent_clip, caplog):
    _stub_empty_local(monkeypatch)
    transcriber._transcribe_local._no_speech_warned_at = 0.0

    with caplog.at_level(logging.WARNING, logger="speech.transcription.transcriber"):
        transcriber._transcribe_local(silent_clip, "base")
        transcriber._transcribe_local(silent_clip, "base")
        transcriber._transcribe_local(silent_clip, "base")

    warnings = [
        record for record in caplog.records
        if record.levelno == logging.WARNING and "heard no speech" in record.getMessage()
    ]
    assert len(warnings) == 1, "silence must not warn once per quiet turn in a continuous loop"


def test_recording_passes_the_no_speech_envelope_through(monkeypatch, silent_clip):
    monkeypatch.setattr(voice_mode, "_live_result", lambda *a, **k: None)
    monkeypatch.setattr(
        transcriber, "transcribe_audio",
        lambda *a, **k: {"success": False, "transcript": "", "no_speech": True,
                         "error": "Local whisper returned an empty transcript (silent audio)"},
    )

    result = voice_mode.transcribe_recording(silent_clip)

    assert result["transcript"] == ""
    assert result["no_speech"] is True


def test_recording_treats_an_empty_success_as_no_speech(monkeypatch, silent_clip):
    # A provider that reports silence as a plain successful empty string (the pre-patch local
    # shape) still has to come out as no_speech, not as a transcript the agent would act on.
    monkeypatch.setattr(voice_mode, "_live_result", lambda *a, **k: None)
    monkeypatch.setattr(
        transcriber, "transcribe_audio",
        lambda *a, **k: {"success": True, "transcript": "", "provider": "local"},
    )

    result = voice_mode.transcribe_recording(silent_clip)

    assert result["transcript"] == ""
    assert result.get("no_speech") is True
