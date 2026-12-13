"""Cloud preprocessing must keep recording names out of failure diagnostics."""

import logging
from pathlib import Path
from unittest.mock import Mock

from speech.transcription import audio, transcriber


def test_retained_trim_before_cloud_failure_keeps_filenames_private(tmp_path, monkeypatch, caplog):
    source = tmp_path / "personal-recording.wav"
    source.write_bytes(b"original")
    detail = "private backend response"
    client = Mock()
    create = client.audio.transcriptions.create
    create.side_effect = RuntimeError(detail)

    def encode(ffmpeg, input_path, output_path, *, audio_filter):
        assert input_path == str(source)
        Path(output_path).write_bytes(b"trimmed")

    monkeypatch.setattr(audio, "_find_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(audio, "_probe_audio_duration", Mock(side_effect=[60.0, 30.0]))
    monkeypatch.setattr(audio, "_run_ffmpeg_stt_encode", encode)
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: {"groq": {"language": "en"}})
    monkeypatch.setattr(transcriber, "_action_provider", lambda config: "groq")
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_resolve_provider_key", lambda *args: "unused")
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda name: False)
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)

    with caplog.at_level(logging.INFO):
        result = transcriber._transcribe_prepared_audio(str(source))

    create.assert_called_once()
    upload = Path(create.call_args.kwargs["file"].name)
    assert upload != source and not upload.parent.exists()
    assert source.read_bytes() == b"original"
    assert not result["success"] and detail in result["error"]
    assert "RuntimeError" in caplog.text
    assert all(value in caplog.text for value in ("60.0s", "30.0s", "50%"))
    for private in (source.name, upload.name, str(upload.parent), detail):
        assert private not in caplog.text
