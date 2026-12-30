"""STT callers retain error details while normal logs keep only diagnostics."""

import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speech.transcription import audio, chunking, cloud, command, local, streaming, transcriber

PRIVATE = "private transcript from backend"
CLIP = "personal-recording"


def fail(*args, **kwargs):
    raise RuntimeError(PRIVATE)


@pytest.fixture
def diagnostics(caplog):
    caplog.set_level(logging.INFO)

    def check(expected="RuntimeError"):
        assert PRIVATE not in caplog.text
        assert CLIP not in caplog.text
        assert any(expected in record.getMessage() and record.levelno >= logging.WARNING
                   for record in caplog.records)

    return check


@pytest.mark.parametrize("backend", ["sdk", "rest"])
def test_cloud_error_details_stay_with_caller(monkeypatch, diagnostics, backend):
    if backend == "sdk":
        client = Mock()
        monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
        monkeypatch.setattr(transcriber, "_load_stt_config", dict)
        result = cloud._with_openai_client("unused", None, CLIP, "Example", fail)
        client.close.assert_called_once_with()
    else:
        result = cloud._rest_provider(CLIP, "example", "Example", fail, None, None, None)
    assert not result["success"] and PRIVATE in result["error"]
    diagnostics()


@pytest.mark.parametrize("available", [True, False])
def test_plugin_failure(monkeypatch, diagnostics, available):
    plugin = SimpleNamespace(is_available=(lambda: True) if available else fail, transcribe=fail)
    monkeypatch.setattr("hermes_cli.plugins._ensure_plugins_discovered", lambda: None)
    monkeypatch.setattr("agent.transcription_registry.get_provider", lambda key: plugin)
    result = command._dispatch_to_plugin_provider(CLIP, "example")
    assert not result["success"]
    assert (PRIVATE if available else "not available") in result["error"]
    diagnostics()


def test_stream_worker_failure(diagnostics):
    class Session(streaming.StreamingSession):
        provider = "example"

        def _session(self):
            fail()

    session = Session()
    session._run()
    result = session.finalize(timeout=2)
    assert not result["success"] and PRIVATE in result["error"]
    diagnostics()


def test_stream_open_failure(monkeypatch, diagnostics):
    monkeypatch.setattr("hermes_cli.config.load_config", dict)
    monkeypatch.setattr(transcriber, "_get_provider", lambda cfg: "example")
    monkeypatch.setattr(streaming, "_plugin_session", fail)
    assert streaming.open_streaming_session(stt_config={"streaming": True}) is None
    diagnostics()


def test_silk_failure(monkeypatch, diagnostics):
    monkeypatch.setattr(transcriber, "_HAS_PILK", True)
    monkeypatch.setitem(sys.modules, "pilk", SimpleNamespace(silk_to_wav=fail))
    path, directory, result = audio._prepare_audio_for_transcription(CLIP + ".silk")
    assert path is directory is None
    assert not result["success"] and PRIVATE in result["error"]
    diagnostics()


@pytest.mark.parametrize("operation", ["upload", "unexpected", "local", "timeout", "caf"])
def test_decoder_failure(tmp_path, monkeypatch, diagnostics, operation):
    def decode(argv, **kwargs):
        if operation == "unexpected":
            fail()
        if operation == "timeout":
            raise subprocess.TimeoutExpired(argv, 300)
        raise subprocess.CalledProcessError(17, argv, stderr=PRIVATE)

    monkeypatch.setattr(audio, "_find_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(audio.shutil, "which", lambda name: None)
    monkeypatch.setattr(audio, "_run_quiet", decode)
    source = str(tmp_path / (CLIP + ".caf"))
    if operation == "caf":
        assert audio._convert_caf_to_wav(source, str(tmp_path)) is None
    else:
        convert = (audio._prepare_local_audio if operation in ("local", "timeout")
                   else audio._transcode_audio_for_stt)
        path, error = convert(source, str(tmp_path))
        assert path is None and ("timed out" if operation == "timeout" else PRIVATE) in error
    diagnostics({"unexpected": "RuntimeError", "timeout": "TimeoutExpired"}.get(operation, "17"))


@pytest.mark.parametrize("stream", ["stdout", "stderr", "timeout"])
def test_local_command_failure(monkeypatch, diagnostics, stream):
    def run(argv, **kwargs):
        if stream == "timeout":
            raise subprocess.TimeoutExpired(argv, 300)
        raise subprocess.CalledProcessError(17, argv, **{"output" if stream == "stdout" else "stderr": PRIVATE})

    monkeypatch.setenv(local.LOCAL_STT_COMMAND_ENV, "example {input_path}")
    monkeypatch.setattr(local, "_run_quiet", run)
    result = local._transcribe_local_command(CLIP + ".wav", "base", language="en")
    assert not result["success"]
    assert (CLIP if stream == "timeout" else PRIVATE) in result["error"]
    diagnostics("TimeoutExpired" if stream == "timeout" else "17")


@pytest.mark.parametrize("retry", [True, False])
def test_local_whisper_failure(monkeypatch, diagnostics, retry):
    def decode(*args, **kwargs):
        if retry:
            raise RuntimeError("cublas64_12.dll cannot be loaded " + PRIVATE)
        fail()

    monkeypatch.setattr(local, "_cuda_unusable", None)
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_load_stt_config", dict)
    monkeypatch.setattr(transcriber, "_get_or_load_local_model", lambda *_: SimpleNamespace(transcribe=decode))
    cpu = Mock(return_value=SimpleNamespace(transcribe=fail))
    monkeypatch.setattr(transcriber, "_replace_cached_model_on_cpu", cpu)
    result = transcriber._transcribe_local(CLIP, "base")
    assert not result["success"] and PRIVATE in result["error"]
    assert cpu.call_count == int(retry)
    diagnostics()


def test_command_provider_does_not_log_input_on_failure(tmp_path, monkeypatch, caplog):
    clip = tmp_path / (CLIP + ".wav")
    clip.write_bytes(b"audio")
    error = subprocess.CalledProcessError(17, ["example", str(clip)], stderr=PRIVATE)
    monkeypatch.setattr(command, "_run_command_stt", Mock(side_effect=error))
    with caplog.at_level(logging.INFO):
        result = command._transcribe_command_stt(
            str(clip), "example", {"command": "example {input_path}"}, {}, language_override="en")
    assert not result["success"] and "17" in result["error"]
    assert CLIP not in caplog.text and PRIVATE not in caplog.text


@pytest.mark.parametrize("provider", ["groq", "openai", "deepinfra"])
@pytest.mark.parametrize("body_fails", [False, True])
@pytest.mark.parametrize("close_fails", [False, True])
def test_sdk_success_log_waits_for_close(
    tmp_path, monkeypatch, caplog, provider, body_fails, close_fails
):
    clip = tmp_path / (CLIP + ".wav")
    clip.write_bytes(b"audio")
    client = Mock()
    client.audio.transcriptions.create.side_effect = RuntimeError("body " + PRIVATE) if body_fails else None
    client.audio.transcriptions.create.return_value = "  recognized speech  "
    client.close.side_effect = RuntimeError("close " + PRIVATE) if close_fails else None
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_load_stt_config", dict)
    monkeypatch.setattr(transcriber, "_resolve_provider_key", lambda *_: "unused")
    monkeypatch.setattr(transcriber, "_resolve_stt_language", lambda *_: None)
    with caplog.at_level(logging.INFO):
        if provider == "groq":
            result = cloud._transcribe_groq(str(clip), "whisper-large-v3")
        else:
            result = cloud._transcribe_openai(
                str(clip), "whisper-1", api_key="unused", provider_label=provider)
    client.audio.transcriptions.create.assert_called_once()
    client.close.assert_called_once_with()
    assert clip.read_bytes() == b"audio"
    if body_fails or close_fails:
        # Cleanup failure still takes precedence over a simultaneous body failure.
        detail = ("close " if close_fails else "body ") + PRIVATE
        assert not result["success"]
        assert result["error"] == "Transcription failed: " + detail
        assert CLIP not in caplog.text and str(clip) not in caplog.text
        assert PRIVATE not in caplog.text
        assert "RuntimeError" in caplog.text
    else:
        assert result == {"success": True, "transcript": "recognized speech", "provider": provider}
        assert clip.name in caplog.text and "Transcribed" in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize("cleanup_fails", [False, True])
def test_local_command_success_log_waits_for_cleanup(tmp_path, monkeypatch, caplog, cleanup_fails):
    clip = tmp_path / (CLIP + ".wav")
    clip.write_bytes(b"audio")
    output = tmp_path / "output"
    output.mkdir()
    (output / "transcript.txt").write_text("recognized speech", encoding="utf-8")
    directory = Mock()
    directory.__enter__ = Mock(return_value=str(output))
    directory.__exit__ = Mock(side_effect=RuntimeError(PRIVATE) if cleanup_fails else None, return_value=False)
    monkeypatch.setattr(local.tempfile, "TemporaryDirectory", lambda **kwargs: directory)
    monkeypatch.setenv(local.LOCAL_STT_COMMAND_ENV, "example {input_path}")
    monkeypatch.setattr(local, "_prepare_local_audio", lambda *_: (str(clip), None))
    run = Mock()
    monkeypatch.setattr(local, "_run_quiet", run)
    with caplog.at_level(logging.INFO):
        result = local._transcribe_local_command(str(clip), "base", language="en")
    run.assert_called_once()
    directory.__exit__.assert_called_once()
    assert clip.read_bytes() == b"audio"
    if cleanup_fails:
        assert not result["success"] and result["error"] == "Local transcription failed: " + PRIVATE
        assert CLIP not in caplog.text and PRIVATE not in caplog.text
        assert "RuntimeError" in caplog.text
    else:
        assert result == {"success": True, "transcript": "recognized speech", "provider": "local_command"}
        assert clip.name in caplog.text and "Transcribed" in caplog.text


@pytest.mark.parametrize("watcher_fails", [False, True])
def test_local_whisper_success_log_waits_for_finalization(monkeypatch, caplog, watcher_fails):
    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(text="recognized speech")],
                                     SimpleNamespace(language="en", duration=1.0))
    watcher = Mock(side_effect=RuntimeError(PRIVATE) if watcher_fails else None)
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: {"local": {"unload_after_idle_seconds": 10}})
    monkeypatch.setattr(transcriber, "_get_or_load_local_model", lambda *_: model)
    monkeypatch.setattr(transcriber, "_touch_transcription_time", Mock())
    monkeypatch.setattr(transcriber, "_start_idle_unload_watcher", watcher)
    with caplog.at_level(logging.INFO):
        result = transcriber._transcribe_local(CLIP + ".wav", "base", language="en")
    model.transcribe.assert_called_once()
    watcher.assert_called_once_with(10)
    if watcher_fails:
        assert not result["success"] and result["error"] == "Local transcription failed: " + PRIVATE
        assert CLIP not in caplog.text and PRIVATE not in caplog.text
        assert "RuntimeError" in caplog.text
    else:
        assert result == {"success": True, "transcript": "recognized speech", "provider": "local"}
        assert CLIP in caplog.text and "Transcribed" in caplog.text


@pytest.mark.parametrize("provider", ["groq", "openai", "deepinfra"])
def test_sdk_success_log_failure_keeps_error_envelope(tmp_path, monkeypatch, caplog, provider):
    clip = tmp_path / (CLIP + ".wav")
    clip.write_bytes(b"audio")
    client = Mock()
    client.audio.transcriptions.create.return_value = "recognized speech"
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_load_stt_config", dict)
    monkeypatch.setattr(transcriber, "_resolve_provider_key", lambda *_: "unused")
    monkeypatch.setattr(transcriber, "_resolve_stt_language", lambda *_: None)

    def reject_success(record):
        if record.levelno == logging.INFO and record.getMessage().startswith("Transcribed"):
            raise RuntimeError(PRIVATE)
        return True

    cloud.logger.addFilter(reject_success)
    try:
        with caplog.at_level(logging.INFO):
            if provider == "groq":
                result = cloud._transcribe_groq(str(clip), "whisper-large-v3")
            else:
                result = cloud._transcribe_openai(
                    str(clip), "whisper-1", api_key="unused", provider_label=provider)
    finally:
        cloud.logger.removeFilter(reject_success)
    assert not result["success"] and result["error"] == "Transcription failed: " + PRIVATE
    client.close.assert_called_once_with()
    assert client.audio.transcriptions.create.call_args.kwargs["file"].closed
    assert CLIP not in caplog.text and PRIVATE not in caplog.text


@pytest.mark.parametrize("split", [False, True])
def test_oversized_recording_name_stays_private_after_failed_close(tmp_path, monkeypatch, caplog, split):
    clip = tmp_path / (CLIP + ".wav")
    with clip.open("wb") as stream:
        stream.truncate(26 * 1024**2)
    before = clip.stat()
    client = Mock()
    client.audio.transcriptions.create.return_value = "recognized speech"
    client.close.side_effect = ([None] if split else []) + [RuntimeError(PRIVATE)]
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    monkeypatch.setattr(transcriber, "_HAS_OPENAI", True)
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: {"cloud_trim_silence": False})
    monkeypatch.setattr(transcriber, "_action_provider", lambda *_: "groq")
    monkeypatch.setattr(transcriber, "_resolve_provider_key", lambda *_: "unused")
    monkeypatch.setattr(transcriber, "_resolve_stt_language", lambda *_: "en")
    monkeypatch.setattr("hermes_cli.plugins.has_hook", lambda *_: False)
    monkeypatch.setattr(audio, "_find_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(chunking, "_find_ffmpeg_binary", lambda: "ffmpeg")
    monkeypatch.setattr(chunking, "_probe_audio_duration", lambda *_: 600.0)
    monkeypatch.setattr(chunking, "_silence_midpoints", lambda *_: [])

    def encode(_ffmpeg, _source, output, **kwargs):
        with open(output, "wb") as stream:
            stream.truncate((26 if split else 2) * 1024**2)

    def parts(_ffmpeg, _source, directory, cuts):
        result = [Path(directory) / f"part{index:03}.m4a" for index in range(len(cuts) + 1)]
        for path in result:
            path.write_bytes(b"part")
        return [str(path) for path in result]

    monkeypatch.setattr(audio, "_run_ffmpeg_stt_encode", encode)
    monkeypatch.setattr(chunking, "_split", parts)
    with caplog.at_level(logging.INFO):
        result = transcriber.transcribe_audio(str(clip))
    assert not result["success"]
    prefix = "Segment 2/2 failed: " if split else ""
    assert result["error"] == prefix + "Transcription failed: " + PRIVATE
    assert client.close.call_count == client.audio.transcriptions.create.call_count == 1 + int(split)
    for call in client.audio.transcriptions.create.call_args_list:
        upload = call.kwargs["file"]
        assert upload.closed and not Path(upload.name).parent.exists()
    after = clip.stat()
    assert (after.st_ino, after.st_mode, after.st_size, after.st_mtime_ns) == (
        before.st_ino, before.st_mode, before.st_size, before.st_mtime_ns)
    assert CLIP not in caplog.text and str(clip) not in caplog.text and PRIVATE not in caplog.text


def test_local_metadata_failure_does_not_update_idle_policy(monkeypatch, caplog):
    class Info:
        duration = 1.0

        @property
        def language(self):
            raise RuntimeError(PRIVATE)

    model = Mock()
    model.transcribe.return_value = ([SimpleNamespace(text="recognized speech")], Info())
    touch, watcher = Mock(), Mock()
    monkeypatch.setattr(transcriber, "_HAS_FASTER_WHISPER", True)
    monkeypatch.setattr(transcriber, "_load_stt_config", lambda: {"local": {"unload_after_idle_seconds": 10}})
    monkeypatch.setattr(transcriber, "_get_or_load_local_model", lambda *_: model)
    monkeypatch.setattr(transcriber, "_touch_transcription_time", touch)
    monkeypatch.setattr(transcriber, "_start_idle_unload_watcher", watcher)
    with caplog.at_level(logging.INFO):
        result = transcriber._transcribe_local(CLIP, "base", language="en")
    assert not result["success"] and result["error"] == "Local transcription failed: " + PRIVATE
    touch.assert_called_once_with()
    watcher.assert_not_called()
    assert CLIP not in caplog.text and PRIVATE not in caplog.text
