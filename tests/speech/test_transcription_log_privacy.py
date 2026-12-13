"""STT callers retain error details while normal logs keep only diagnostics."""

import logging
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from speech.transcription import audio, cloud, command, local, streaming, transcriber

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
