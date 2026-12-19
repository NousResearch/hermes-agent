"""A transcript that only echoes stt.prompt is decoded again without the prompt (#155798)."""
from unittest.mock import patch

import pytest

PROMPT = "Hermes, Teknium, Nous Research, kanban, Ollama"


def _transcribe(tmp_path, answers, prompt=PROMPT, provider="groq"):
    wav = tmp_path / "a.wav"
    wav.write_bytes(b"RIFF0000WAVE")
    calls = []

    def fake_provider(file_path, model_name, *, language=None, prompt=None):
        calls.append(prompt)
        return answers[len(calls) - 1]

    config = {"provider": provider, "enabled": True}
    if prompt is not None:
        config["prompt"] = prompt
    from speech.transcription import transcriber

    with patch.object(transcriber, f"_transcribe_{provider}", side_effect=fake_provider):
        return transcriber._route_stt_provider(str(wav), provider, config, None, None, prompt), calls


def _ok(text):
    return {"success": True, "transcript": text, "provider": "groq"}


@pytest.mark.parametrize("echo", [PROMPT, "hermes teknium nous research kanban ollama.", " Hermes, Teknium, Nous Research, kanban, Ollama "])
def test_an_echoed_prompt_is_retried_without_the_prompt(tmp_path, echo):
    result, calls = _transcribe(tmp_path, [_ok(echo), _ok("")])
    assert calls == [PROMPT, None]
    assert result["transcript"] == ""


def test_a_real_transcript_is_kept_and_not_retried(tmp_path):
    result, calls = _transcribe(tmp_path, [_ok("Ask Hermes to move the kanban card to done")])
    assert calls == [PROMPT]
    assert result["transcript"] == "Ask Hermes to move the kanban card to done"


def test_no_prompt_means_no_echo_check(tmp_path):
    result, calls = _transcribe(tmp_path, [_ok(PROMPT)], prompt=None)
    assert calls == [None]
    assert result["transcript"] == PROMPT


def test_a_failed_decode_is_not_retried(tmp_path):
    failure = {"success": False, "transcript": "", "error": "boom"}
    result, calls = _transcribe(tmp_path, [failure])
    assert calls == [PROMPT]
    assert result is failure


def test_a_long_repeated_prompt_echo_is_still_caught(tmp_path):
    # Past 200 characters difflib's autojunk would discard the common letters and miss this echo.
    long_prompt = ", ".join(["Hermes, Teknium, Nous Research, kanban, Ollama"] * 6)
    result, calls = _transcribe(tmp_path, [_ok("So " + long_prompt), _ok("")], prompt=long_prompt)
    assert calls == [long_prompt, None]
    assert result["transcript"] == ""


@pytest.mark.parametrize("provider", ["xai", "elevenlabs", "local_command"])
def test_a_provider_that_ignores_the_prompt_is_not_billed_twice(tmp_path, provider):
    # These providers never send the prompt, so a matching transcript is what was actually said.
    result, calls = _transcribe(tmp_path, [_ok(PROMPT)], provider=provider)
    assert calls == [PROMPT]
    assert result["transcript"] == PROMPT
