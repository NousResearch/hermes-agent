"""Call-local provider selection through the validated transcription pipeline."""

import subprocess
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

pytest_plugins = ["tests.speech.test_transcription_tools"]
pytestmark = pytest.mark.usefixtures("disable_lazy_stt_install")


class TestProviderOverride:
    def test_explicit_provider_cannot_replace_a_checked_preview_route(self, sample_wav):
        from speech.transcription import transcriber as stt

        with patch.object(stt, "_load_stt_config") as load, \
             patch.object(stt, "_dispatch_stt_provider") as dispatch:
            result = stt.transcribe_audio(sample_wav, source="live_preview",
                                          route=("local", {"enabled": True}), provider="openai")
        assert result["success"] is False
        load.assert_not_called()
        dispatch.assert_not_called()

    def test_explicit_provider_exception_log_excludes_provider_text(self, sample_wav, caplog, monkeypatch):
        import logging
        from speech.transcription import transcriber as stt

        def fail(*_args, **_kwargs):
            raise RuntimeError("provider-private-override-payload")

        monkeypatch.setattr(stt, "_transcribe_prepared_audio", fail)
        with caplog.at_level(logging.WARNING, logger=stt.logger.name):
            result = stt.transcribe_audio(sample_wav, provider="openai")
        assert result["success"] is False
        assert result["provider"] == "openai"
        assert "provider-private-override-payload" not in caplog.text
        assert all(record.exc_info is None for record in caplog.records)

    def test_provider_override_is_keyword_only_and_not_a_model_tool(self):
        import inspect
        from speech.transcription.transcriber import transcribe_audio
        from tools.registry import registry

        parameters = inspect.signature(transcribe_audio).parameters
        assert parameters["provider"].kind is inspect.Parameter.KEYWORD_ONLY
        assert parameters["provider"].default is None
        assert registry.get_entry("transcribe_audio") is None

    @pytest.mark.parametrize("selection", [None, "nous"])
    def test_contextual_override_never_bills_a_direct_key_for_managed_audio(
        self, selection, sample_wav, tmp_path, monkeypatch,
    ):
        import json
        from speech.transcription import transcriber as stt

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        config = {"openai": {"api_key": "unused-direct-key"}, "cloud_trim_silence": False}
        if selection is not None:
            config["provider"] = selection
        (tmp_path / "config.yaml").write_text(json.dumps({"stt": config}), encoding="utf-8")
        with patch("tools.managed_tool_gateway.resolve_managed_tool_gateway", return_value=None) as managed, \
             patch("tools.tool_backend_helpers.managed_nous_tools_enabled", return_value=False), \
             patch.object(stt, "_HAS_OPENAI", True), patch("openai.OpenAI") as client:
            result = stt.transcribe_audio(sample_wav, model="gpt-transcribe", source="discord", provider="openai")
        assert result["success"] is False
        managed.assert_called_once_with("openai-audio")
        client.assert_not_called()

    @pytest.mark.parametrize("failure", [False, True])
    def test_override_is_exact_with_configured_backups(self, sample_wav, failure):
        from copy import deepcopy
        from speech.transcription.transcriber import transcribe_audio

        config = {"provider": "local", "fallback_providers": ["groq", "local"],
                  "cloud_trim_silence": False, "openai": {"model": "whisper-1", "api_key": "test-key"}}
        original = deepcopy(config)
        client = MagicMock()
        if failure:
            client.audio.transcriptions.create.side_effect = RuntimeError("selected route failed")
        else:
            client.audio.transcriptions.create.return_value = "selected route"
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("hermes_cli.config.read_raw_config_readonly", return_value={"stt": config}), \
             patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=client), \
             patch("speech.transcription.transcriber._transcribe_groq") as groq, \
             patch("speech.transcription.transcriber._transcribe_local") as local, \
             patch("speech.transcription.transcriber._get_provider") as configured:
            result = transcribe_audio(sample_wav, provider="openai")
        assert result["success"] is not failure
        client.audio.transcriptions.create.assert_called_once()
        groq.assert_not_called()
        local.assert_not_called()
        configured.assert_not_called()
        assert config == original

    @pytest.mark.parametrize("stage", ["trim", "dispatch"])
    @pytest.mark.parametrize("explicit", [True, False])
    def test_explicit_route_contains_local_errors(self, sample_wav, stage, explicit):
        from copy import deepcopy
        from speech.transcription import transcriber as stt

        config = {"provider": "openai", "fallback_providers": ["groq", "local"],
                  "cloud_trim_silence": True}
        original = deepcopy(config)
        failure = RuntimeError("selected route preparation failed")
        with patch.object(stt, "_load_stt_config", return_value=config), \
             patch.object(stt, "_get_provider", return_value="openai") as configured, \
             patch.object(stt, "_trim_silence_for_cloud_stt", return_value=None,
                          side_effect=failure if stage == "trim" else None), \
             patch.object(stt, "_transcribe_openai", side_effect=failure) as selected, \
             patch.object(stt, "_transcribe_groq") as groq, \
             patch.object(stt, "_transcribe_local") as local:
            if explicit:
                result = stt.transcribe_audio(sample_wav, provider="openai")
                assert result["success"] is False
                assert result["provider"] == "openai"
                assert "selected route preparation failed" in result["error"]
                configured.assert_not_called()
            else:
                with pytest.raises(RuntimeError, match="selected route preparation failed"):
                    stt.transcribe_audio(sample_wav)
            assert selected.call_count == int(stage == "dispatch")
            groq.assert_not_called()
            local.assert_not_called()
        assert config == original

    def test_override_and_default_calls_remain_isolated_while_interleaved(self, sample_wav):
        from concurrent.futures import ThreadPoolExecutor
        from copy import deepcopy
        from threading import Event
        from speech.transcription import transcriber as stt

        config = {"provider": "local", "local": {"model": "small"},
                  "fallback_providers": ["groq"], "cloud_trim_silence": False,
                  "openai": {"api_key": "test-key"}}
        original = deepcopy(config)
        entered, release = Event(), Event()
        client = MagicMock()

        def transcribe(**kwargs):
            entered.set()
            assert release.wait(5), "override was not released"
            return "override"

        client.audio.transcriptions.create.side_effect = transcribe
        with patch.object(stt, "_load_stt_config", return_value=config), \
             patch("hermes_cli.config.read_raw_config_readonly", return_value={"stt": config}), \
             patch.object(stt, "_HAS_FASTER_WHISPER", True), \
             patch.object(stt, "_HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=client), \
             patch.object(stt, "_transcribe_local", return_value={"success": True, "transcript": "default"}) as local, \
             ThreadPoolExecutor(max_workers=1) as executor:
            assert stt.transcribe_audio(sample_wav)["transcript"] == "default"
            future = executor.submit(stt.transcribe_audio, sample_wav, provider="openai")
            try:
                assert entered.wait(5), "override never reached the selected API"
                assert config == original
                assert stt.transcribe_audio(sample_wav)["transcript"] == "default"
            finally:
                release.set()
            assert future.result(timeout=5)["transcript"] == "override"
            assert stt.transcribe_audio(sample_wav)["transcript"] == "default"
        assert local.call_args_list == [call(sample_wav, "small", language=None, prompt=None)] * 3
        client.audio.transcriptions.create.assert_called_once()
        assert config == original

    @pytest.mark.parametrize("guard, message", [
        ("disabled", "STT is disabled"), ("secret", ""),
        ("missing", "not found"), ("directory", "not a file"),
        ("symlink", "symbolic link"), ("unsupported", "Unsupported format"),
        ("oversized", "File too large"), ("silk_oversized", "File too large"),
    ])
    def test_override_cannot_bypass_native_guards(
        self, guard, message, sample_wav, oversized_wav, tmp_path,
    ):
        from speech.transcription.transcriber import transcribe_audio
        from agent.file_safety import get_read_block_error

        secret = tmp_path / ".env"
        secret.write_text("synthetic test data")
        unsupported = tmp_path / "audio.txt"
        unsupported.write_text("not audio")
        directory = tmp_path / "directory.wav"
        directory.mkdir()
        link = tmp_path / "linked.silk"
        link.symlink_to(sample_wav)
        silk = tmp_path / "oversized.silk"
        with silk.open("wb") as file:
            file.truncate(Path(oversized_wav).stat().st_size)
        paths = {"secret": secret, "missing": tmp_path / "absent.wav",
                 "directory": directory, "symlink": link, "unsupported": unsupported,
                 "oversized": oversized_wav, "silk_oversized": silk}
        path = str(paths.get(guard, sample_wav))
        config = {"provider": "local", "enabled": guard != "disabled",
                  "fallback_providers": ["groq"]}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("speech.transcription.transcriber._dispatch_stt_provider") as dispatch, \
             patch("speech.transcription.transcriber._get_provider") as configured, \
             patch("speech.transcription.audio._lazy_ensure_quietly") as install:
            result = transcribe_audio(path, provider="openai")
        assert result["success"] is False
        if guard == "secret":
            assert result["error"] == get_read_block_error(path)
        else:
            assert message in result["error"]
        dispatch.assert_not_called()
        configured.assert_not_called()
        install.assert_not_called()

    @pytest.mark.parametrize("prepared_name", ["invalid.txt", ".env"])
    def test_override_revalidates_prepared_input_and_cleans_it(self, sample_wav, tmp_path, prepared_name):
        from speech.transcription.transcriber import transcribe_audio

        work = tmp_path / "prepared"
        work.mkdir()
        prepared = work / prepared_name
        prepared.write_text("synthetic test data")
        with patch("speech.transcription.transcriber._prepare_audio_for_transcription",
                   return_value=(str(prepared), str(work), None)), \
             patch("speech.transcription.transcriber._dispatch_stt_provider") as dispatch:
            result = transcribe_audio(sample_wav, provider="openai")
        assert result["success"] is False
        dispatch.assert_not_called()
        assert not work.exists()
        assert Path(sample_wav).exists()

    @pytest.mark.parametrize("provider", [None, "openai"])
    def test_override_composes_with_native_caf_trim_cleanup(
        self, tmp_path, monkeypatch, provider,
    ):
        from copy import deepcopy
        from speech.transcription import transcriber as stt

        caf = tmp_path / "voice.caf"
        caf.write_bytes(b"caff" * 20)
        neighbor = caf.with_suffix(".wav")
        neighbor.write_bytes(b"existing recording")
        config = {"provider": "openai", "fallback_providers": ["local", "local"],
                  "local": {"model": "small"}, "openai": {"api_key": "test-key"}}
        original = deepcopy(config)
        outputs = []

        def run_audio_command(command, **kwargs):
            if "ebur128=framelog=info" in command:
                return subprocess.CompletedProcess(command, 0, stdout="", stderr="I: -18.0 LUFS")
            if command[0] == "test-ffprobe":
                duration = "20" if command[-1] == str(outputs[0]) else "5"
                return subprocess.CompletedProcess(command, 0, stdout=duration)
            output = Path(command[-1])
            output.write_bytes(b"RIFF" * 20)
            outputs.append(output)
            return subprocess.CompletedProcess(command, 0, stdout="")

        monkeypatch.setattr("speech.transcription.audio._find_ffmpeg_binary", lambda: "test-ffmpeg")
        monkeypatch.setattr("speech.transcription.audio._find_ffprobe_binary", lambda: "test-ffprobe")
        monkeypatch.setattr("speech.transcription.audio._run_quiet", run_audio_command)
        client = MagicMock()
        client.audio.transcriptions.create.side_effect = RuntimeError("selected route failed")
        with patch.object(stt, "_load_stt_config", return_value=config), \
             patch("hermes_cli.config.read_raw_config_readonly", return_value={"stt": config}), \
             patch.object(stt, "_HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=client), \
             patch.object(stt, "_transcribe_local", return_value={"success": True, "transcript": "fallback"}) as local:
            result = stt.transcribe_audio(str(caf), model="whisper-1", source="gateway", provider=provider)
        assert result["success"] is False
        assert len(outputs) == 2
        assert client.audio.transcriptions.create.call_args.kwargs["file"].name == str(outputs[1])
        assert all(not output.parent.exists() for output in outputs)
        assert caf.exists()
        assert neighbor.read_bytes() == b"existing recording"
        local.assert_not_called()
        assert config == original

    def test_native_default_does_not_activate_configured_fallbacks(self, oversized_wav):
        from speech.transcription.transcriber import transcribe_audio

        config = {"provider": "local", "local": {"model": "small"}, "fallback_providers": ["openai"]}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("hermes_cli.config.read_raw_config_readonly", return_value={"stt": config}), \
             patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("speech.transcription.transcriber._transcribe_local", return_value={"success": False}) as local, \
             patch("speech.transcription.transcriber._transcribe_openai") as cloud:
            result = transcribe_audio(oversized_wav)
        assert result["success"] is False
        assert result == {"success": False}
        local.assert_called_once()
        cloud.assert_not_called()
