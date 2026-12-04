"""Command STT fallback through the public dispatcher (#50564)."""

from unittest.mock import Mock

import hermes_yaml as yaml
import pytest

from hermes_constants import get_hermes_home
from speech.transcription import transcriber
from tests.speech.test_transcription_command_providers import _make_silent_wav


@pytest.mark.parametrize(
    "fallback,local_config,chunked,expected_model",
    [
        ({"fallback_provider": "local"}, None, False, transcriber.DEFAULT_LOCAL_MODEL),
        ({"fallback": "faster-whisper"}, {"model": "small"}, False, "small"),
        ({"fallback_provider": "local"}, {"model": "small"}, True, "small"),
        ({}, None, False, None),
    ],
)
def test_command_stt_fallback_uses_one_local_attempt_for_the_recording(
    tmp_path, monkeypatch, fallback, local_config, chunked, expected_model,
):
    path = str(_make_silent_wav(tmp_path / "voice.wav"))
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"stt": {
        "provider": "command-asr",
        "providers": {"command-asr": {"type": "command", "command": "unused", **fallback}},
        "prompt": "shared hint",
        "local": local_config,
    }}), encoding="utf-8")
    failure = {"success": False, "error": "command diagnostic", "provider": "command-asr"}
    if chunked:
        monkeypatch.setattr(transcriber, "exceeds_upload_limit", lambda *_: True)

        def transcribe_parts(_path, _limit, dispatch):
            assert dispatch("part-1.wav")["success"]
            return dispatch("part-2.wav")

        monkeypatch.setattr(transcriber, "transcribe_oversized", transcribe_parts)
        command = Mock(side_effect=[{"success": True, "transcript": "first part"}, failure])
    else:
        command = Mock(return_value=failure)
    local = Mock(return_value={"success": True, "transcript": "recovered recording", "provider": "local"})
    monkeypatch.setattr(transcriber, "_transcribe_command_stt", command)
    monkeypatch.setattr(transcriber, "_transcribe_local", local)
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)

    result = transcriber.transcribe_audio(path, model="command-only-model")

    assert command.call_args.kwargs["model_override"] == "command-only-model"
    if expected_model is None:
        assert result == failure
        local.assert_not_called()
        return
    assert result["success"] is True
    assert result["transcript"] == "recovered recording"
    assert result["provider"] == "local"
    assert result["fallback_from"] == "command-asr"
    assert result["fallback_reason"] == "command diagnostic"
    local.assert_called_once_with(path, expected_model, language=None, prompt="shared hint")


@pytest.mark.parametrize("outcome", ["command-success", "local-failure", "local-unavailable"])
def test_command_stt_fallback_reports_only_a_local_attempt_that_ran(tmp_path, monkeypatch, outcome):
    path = str(_make_silent_wav(tmp_path / "voice.wav"))
    config = {"provider": "command-asr", "providers": {"command-asr": {
        "type": "command", "command": "unused", "fallback_provider": "local",
    }}}
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: config)
    original_result = {"provider": "command-asr", "success": outcome == "command-success"}
    if original_result["success"]:
        original_result["transcript"] = "command transcript"
    else:
        original_result["error"] = "command diagnostic"
    monkeypatch.setattr(transcriber, "_transcribe_command_stt", Mock(return_value=original_result))
    lazy_install = Mock(return_value=False)
    monkeypatch.setattr(transcriber, "_try_lazy_install_stt", lazy_install)
    local = Mock(return_value={"success": False, "error": "local diagnostic"})
    if outcome == "local-unavailable":
        monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", False)
    else:
        monkeypatch.setattr(transcriber, "_transcribe_local", local)

    result = transcriber.transcribe_audio(path)

    if outcome == "local-failure":
        local.assert_called_once()
        assert result["success"] is False
        assert result["fallback_from"] == "command-asr"
        assert result["fallback_reason"] == "command diagnostic"
        assert "local diagnostic" in result["error"]
    else:
        assert result == original_result
        if outcome == "command-success":
            local.assert_not_called()
        else:
            lazy_install.assert_called_once_with()
