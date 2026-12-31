import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from gateway.session_context import _UNSET, _VAR_MAP
from tools import tts_tool


def _reset_session_context() -> None:
    for var in _VAR_MAP.values():
        var.set(_UNSET)


@pytest.fixture(autouse=True)
def _clean_session_platform(monkeypatch):
    _reset_session_context()
    monkeypatch.delenv("HERMES_SESSION_PLATFORM", raising=False)
    monkeypatch.delenv("HERMES_CRON_AUTO_DELIVER_PLATFORM", raising=False)
    yield
    _reset_session_context()


async def _write_edge_output(_text: str, output_path: str, _tts_config: dict) -> str:
    Path(output_path).write_bytes(b"mp3")
    return output_path


def test_edge_cli_preserves_native_mp3(tmp_path, monkeypatch):
    out = tmp_path / "speech.mp3"
    convert = Mock()

    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "edge"})
    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_edge_tts", _write_edge_output)
    monkeypatch.setattr(tts_tool, "_convert_to_opus", convert)

    result = json.loads(tts_tool.text_to_speech_tool("hello", output_path=str(out)))

    assert result["success"] is True
    assert result["file_path"] == str(out)
    assert result["voice_compatible"] is False
    assert result["media_tag"] == f"MEDIA:{out}"
    convert.assert_not_called()


def _interactive_telegram_context(monkeypatch) -> None:
    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "telegram")


def _cron_telegram_context(_monkeypatch) -> None:
    # Cron runs bind no session platform; the job's delivery target decides the format (#146239).
    _VAR_MAP["HERMES_SESSION_PLATFORM"].set("")
    _VAR_MAP["HERMES_CRON_AUTO_DELIVER_PLATFORM"].set("telegram")


@pytest.mark.parametrize(
    "bind_context",
    [_interactive_telegram_context, _cron_telegram_context],
    ids=["interactive", "cron"],
)
def test_edge_telegram_converts_to_opus_voice(tmp_path, monkeypatch, bind_context):
    out = tmp_path / "speech.mp3"
    opus = tmp_path / "speech.ogg"

    def fake_convert(path: str) -> str:
        assert path == str(out)
        opus.write_bytes(b"ogg")
        return str(opus)

    convert = Mock(side_effect=fake_convert)

    bind_context(monkeypatch)
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "edge"})
    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_edge_tts", _write_edge_output)
    monkeypatch.setattr(tts_tool, "_convert_to_opus", convert)

    result = json.loads(tts_tool.text_to_speech_tool("hello", output_path=str(out)))

    assert result["success"] is True
    assert result["file_path"] == str(opus)
    assert result["voice_compatible"] is True
    assert result["media_tag"] == f"[[audio_as_voice]]\nMEDIA:{opus}"
    convert.assert_called_once_with(str(out))


def test_edge_matrix_converts_to_opus_voice(tmp_path, monkeypatch):
    """Matrix voice bubbles need Ogg/Opus too (MSC3245, issue #14841)."""
    out = tmp_path / "speech.mp3"
    opus = tmp_path / "speech.ogg"

    def fake_convert(path: str) -> str:
        assert path == str(out)
        opus.write_bytes(b"ogg")
        return str(opus)

    convert = Mock(side_effect=fake_convert)

    monkeypatch.setenv("HERMES_SESSION_PLATFORM", "matrix")
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "edge"})
    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_edge_tts", _write_edge_output)
    monkeypatch.setattr(tts_tool, "_convert_to_opus", convert)

    result = json.loads(tts_tool.text_to_speech_tool("hello", output_path=str(out)))

    assert result["success"] is True
    assert result["file_path"] == str(opus)
    assert result["voice_compatible"] is True
    assert result["media_tag"] == f"[[audio_as_voice]]\nMEDIA:{opus}"
    convert.assert_called_once_with(str(out))


def test_cron_non_opus_primary_target_keeps_mp3(tmp_path, monkeypatch):
    """Fanout publishes only the first destination, so its platform decides the format for every
    destination: a job delivering to Discord first, then Telegram, keeps native MP3."""
    from cron.scheduler_delivery import (
        _resolve_delivery_target,
        _resolve_delivery_targets,
    )

    job = {"deliver": "discord:123,telegram:456"}
    assert [t["platform"] for t in _resolve_delivery_targets(job)] == [
        "discord",
        "telegram",
    ]
    primary = _resolve_delivery_target(job)

    out = tmp_path / "speech.mp3"
    convert = Mock()

    _VAR_MAP["HERMES_SESSION_PLATFORM"].set("")
    _VAR_MAP["HERMES_CRON_AUTO_DELIVER_PLATFORM"].set(primary["platform"])
    monkeypatch.setattr(tts_tool, "_load_tts_config", lambda: {"provider": "edge"})
    monkeypatch.setattr(tts_tool, "_import_edge_tts", lambda: object())
    monkeypatch.setattr(tts_tool, "_generate_edge_tts", _write_edge_output)
    monkeypatch.setattr(tts_tool, "_convert_to_opus", convert)

    result = json.loads(tts_tool.text_to_speech_tool("hello", output_path=str(out)))

    assert result["success"] is True
    assert result["file_path"] == str(out)
    assert result["voice_compatible"] is False
    assert result["media_tag"] == f"MEDIA:{out}"
    convert.assert_not_called()


def test_session_platform_wins_over_cron_delivery_platform(monkeypatch):
    _VAR_MAP["HERMES_SESSION_PLATFORM"].set("discord")
    _VAR_MAP["HERMES_CRON_AUTO_DELIVER_PLATFORM"].set("telegram")

    assert tts_tool._session_platform() == ("discord", False)
