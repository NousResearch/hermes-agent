"""Opt-in Scribe word-confidence marking (part of #162023); HTTP is mocked."""

from unittest.mock import Mock

import pytest

from hermes_cli.config import atomic_config_write
from speech.transcription.cloud import _transcribe_elevenlabs


@pytest.fixture
def transcribe(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("speech.transcription.transcriber._resolve_provider_key", lambda *args: "test-key")
    audio = tmp_path / "audio.ogg"
    audio.write_bytes(b"mock audio")
    post = Mock(return_value=Mock(status_code=200))
    monkeypatch.setattr("requests.post", post)

    def run(config, body):
        atomic_config_write(home / "config.yaml", {"stt": {"elevenlabs": config}})
        post.return_value.json.return_value = body
        return _transcribe_elevenlabs(str(audio), "scribe_v2"), post

    return run


@pytest.mark.parametrize("config, expected", [
    ({}, "cash cash,\n猫! (laughing)"),
    ({"flag_below_logprob": None}, "cash cash,\n猫! (laughing)"),
    ({"flag_below_logprob": -1.0}, "cash[?] cash,\n猫! (laughing)"),
    ({"flag_below_logprob": 0}, "cash[?] cash,[?]\n猫![?] (laughing)"),
])
def test_confidence_marks_only_below_threshold_without_changing_request(transcribe, config, expected):
    body = {"text": " cash cash,\n猫! (laughing) ", "words": [
        {"text": "cash", "type": "word", "logprob": -1.01},
        {"text": " ", "type": "spacing", "logprob": -10},
        {"text": "cash,", "type": "word", "logprob": -1.0},
        {"text": "\n", "type": "spacing"},
        {"text": "猫!", "type": "word", "logprob": -0.5},
        {"text": " ", "type": "spacing"},
        {"text": "(laughing)", "type": "audio_event", "logprob": -10},
    ]}
    result, post = transcribe(config, body)
    assert result == {"success": True, "transcript": expected, "provider": "elevenlabs"}
    post.assert_called_once()
    assert post.call_args.kwargs["data"] == {
        "model_id": "scribe_v2", "tag_audio_events": "false", "diarize": "false", "language_code": "en",
    }
    assert post.call_args.kwargs["headers"] == {"xi-api-key": "test-key"}
    assert post.call_args.kwargs["timeout"] == 120
    assert set(post.call_args.kwargs["files"]) == {"file"}


@pytest.mark.parametrize("words", [
    None, [], {}, [None], [{"type": "word", "logprob": -2}],
    [{"text": "different", "type": "word", "logprob": -2}],
    [{"text": "cash", "type": "word"}],
    [{"text": "cash", "type": "word", "logprob": None}],
    [{"text": "cash", "type": "word", "logprob": "-2"}],
    [{"text": "cash", "type": "word", "logprob": False}],
    [{"text": "cash", "type": "word", "logprob": float("nan")}],
    [{"text": "cash", "type": "word", "logprob": float("-inf")}],
])
def test_missing_or_unusable_word_metadata_preserves_text(transcribe, words):
    result, _ = transcribe({"flag_below_logprob": -1.0}, {"text": " cash ", "words": words})
    assert result == {"success": True, "transcript": "cash", "provider": "elevenlabs"}


@pytest.mark.parametrize("words", [
    None, [], [{"text": "", "type": "word", "logprob": -2}],
    [{"text": " ", "type": "word", "logprob": -2}],
    [{"text": "\t\n", "type": "word", "logprob": -2}],
    [{"text": "　", "type": "word", "logprob": -2}],
])
def test_blank_words_preserve_no_speech(transcribe, words):
    text = "".join(word["text"] for word in words or [])
    body = {"text": text, "words": words}
    plain, _ = transcribe({}, body)
    marked, _ = transcribe({"flag_below_logprob": -1}, body)
    assert marked == plain == {
        "success": False, "transcript": "", "error": "ElevenLabs Scribe returned empty transcript",
        "no_speech": True,
    }


@pytest.mark.parametrize("blank", ["", " ", "\t", "\n"])
def test_blank_words_do_not_invent_marks_or_change_spacing(transcribe, blank):
    body = {"text": f"{blank}cash{blank}tea{blank}", "words": [
        {"text": blank, "type": "word", "logprob": -2},
        {"text": "cash", "type": "word", "logprob": 0},
        {"text": blank, "type": "word", "logprob": -2},
        {"text": "tea", "type": "word", "logprob": -2},
        {"text": blank, "type": "word", "logprob": -2},
    ]}
    result, _ = transcribe({"flag_below_logprob": -1}, body)
    assert result == {"success": True, "transcript": f"cash{blank}tea[?]", "provider": "elevenlabs"}


@pytest.mark.parametrize("token", [" cash", "cash ", "\tcash", "cash\n"])
def test_boundary_padded_words_preserve_plain_transcript(transcribe, token):
    body = {"text": f"{token} tea", "words": [
        {"text": token, "type": "word", "logprob": -2},
        {"text": " ", "type": "spacing"},
        {"text": "tea", "type": "word", "logprob": -2},
    ]}
    result, _ = transcribe({"flag_below_logprob": -1}, body)
    assert result == {"success": True, "transcript": body["text"].strip(), "provider": "elevenlabs"}


@pytest.mark.parametrize("threshold", [False, True, "-1", [], float("nan"), float("inf")])
def test_invalid_threshold_fails_before_upload(transcribe, threshold):
    result, post = transcribe({"flag_below_logprob": threshold}, {"text": "cash"})
    assert result == {
        "success": False, "transcript": "",
        "error": "stt.elevenlabs.flag_below_logprob must be a finite number or null (off)",
    }
    post.assert_not_called()
