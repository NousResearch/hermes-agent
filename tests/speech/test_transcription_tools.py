"""Tests for speech.transcription.transcriber — three-provider STT pipeline.

Covers the full provider matrix (local, groq, openai), fallback chains,
model auto-correction, config loading, validation edge cases, and
end-to-end dispatch.  All external dependencies are mocked.
"""

import os
import sys
import struct
import subprocess
import types
import wave
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest

if "faster_whisper" not in sys.modules:
    faster_whisper_stub = types.ModuleType("faster_whisper")
    faster_whisper_stub.WhisperModel = MagicMock(name="WhisperModel")
    # Set ``__spec__`` so ``importlib.util.find_spec("faster_whisper")``
    # doesn't raise ``ValueError: faster_whisper.__spec__ is None`` during
    # collection (used by skipif markers further down in this file).
    from importlib.machinery import ModuleSpec
    faster_whisper_stub.__spec__ = ModuleSpec("faster_whisper", loader=None)
    sys.modules["faster_whisper"] = faster_whisper_stub


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def sample_wav(tmp_path):
    """Create a minimal valid WAV file (1 second of silence at 16kHz)."""
    wav_path = tmp_path / "test.wav"
    n_frames = 16000
    silence = struct.pack(f"<{n_frames}h", *([0] * n_frames))

    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(silence)

    return str(wav_path)


@pytest.fixture
def sample_ogg(tmp_path):
    """Create a fake OGG file for validation tests."""
    ogg_path = tmp_path / "test.ogg"
    ogg_path.write_bytes(b"fake audio data")
    return str(ogg_path)

@pytest.fixture
def sample_silk(tmp_path):
    """Create a fake WeChat .silk file for preprocessing tests."""
    silk_path = tmp_path / "voice.silk"
    silk_path.write_bytes(b"\x02#!SILK_V3fake")
    return str(silk_path)


@pytest.fixture
def oversized_wav(tmp_path):
    """Create a sparse WAV-shaped file just above the remote upload cap."""
    from speech.transcription.settings import MAX_FILE_SIZE

    wav_path = tmp_path / "oversized.wav"
    with wav_path.open("wb") as audio_file:
        audio_file.seek(MAX_FILE_SIZE)
        audio_file.write(b"\0")
    return str(wav_path)


pytestmark = pytest.mark.usefixtures("disable_lazy_stt_install")


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """Ensure no real API keys leak into tests."""
    monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    monkeypatch.delenv("ELEVENLABS_API_KEY", raising=False)
    monkeypatch.delenv("HERMES_LOCAL_STT_COMMAND", raising=False)
    monkeypatch.delenv("HERMES_LOCAL_STT_LANGUAGE", raising=False)


# ============================================================================
# _get_provider — full permutation matrix
# ============================================================================

class TestGetProviderGroq:
    """Groq-specific provider selection tests."""

    def test_groq_when_key_set(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({"provider": "groq"}) == "groq"


class TestProcessErrorDetail:
    """#112582: a failed STT helper reports its real error even when
    CalledProcessError carries no captured output (stderr/stdout default to None)."""

    @staticmethod
    def _detail(*, stderr=None, stdout=None):
        from speech.transcription.settings import _process_error_detail

        error = subprocess.CalledProcessError(
            1,
            ["ffmpeg"],
            output=stdout,
            stderr=stderr,
        )
        return _process_error_detail(error)

    def test_prefers_stderr_over_stdout(self):
        assert self._detail(stderr=" stderr detail \n", stdout="stdout detail") == "stderr detail"

    @pytest.mark.parametrize(
        ("stderr", "stdout", "expected"),
        [
            (None, None, "returned non-zero exit status 1"),
            (None, " stdout detail \n", "stdout detail"),
            (b" bad \xff output \n", None, "bad \ufffd output"),
        ],
    )
    def test_missing_or_byte_output_does_not_mask_the_failure(self, stderr, stdout, expected):
        assert expected in self._detail(stderr=stderr, stdout=stdout)


class TestGetProviderFallbackPriority:
    """Auto-detect fallback priority and explicit provider behaviour."""

    def test_auto_detect_prefers_local(self):
        """Auto-detect prefers local over any cloud provider."""
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({}) == "local"

    def test_unknown_provider_passed_through(self):
        from speech.transcription.transcriber import _get_provider
        assert _get_provider({"provider": "custom-endpoint"}) == "custom-endpoint"

# ============================================================================
# Explicit provider config respected  (GH-1774)
# ============================================================================

class TestExplicitProviderRespected:
    """When stt.provider is explicitly set, that choice is authoritative.
    No silent fallback to a different cloud provider."""


    def test_seeded_local_without_stored_selection_autodetects(self, monkeypatch):
        """The DEFAULT_CONFIG-seeded stt.provider: local (no raw-config
        selection) is treated as never-configured: autodetect runs instead of
        hard-pinning to a missing local backend."""
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch("speech.transcription.transcriber._has_local_command", return_value=False), \
             patch("speech.transcription.transcriber._try_lazy_install_stt", return_value=False), \
             patch("speech.transcription.transcriber.read_selection", return_value=None), \
             patch("speech.transcription.transcriber._HAS_OPENAI", True):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({"provider": "local"}) == "groq"

    def test_explicit_local_uses_local_command_fallback(self, monkeypatch):
        """Local-to-local_command fallback is fine — both are local."""
        monkeypatch.setenv(
            "HERMES_LOCAL_STT_COMMAND",
            "whisper {input_path} --output_dir {output_dir} --language {language}",
        )
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False):
            from speech.transcription.transcriber import _get_provider
            result = _get_provider({"provider": "local"})
            assert result == "local_command"


    def test_auto_detect_prefers_groq_over_openai(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-real-key")
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch("speech.transcription.transcriber._has_local_command", return_value=False), \
             patch("speech.transcription.transcriber._HAS_OPENAI", True):
            from speech.transcription.transcriber import _get_provider
            result = _get_provider({})
            assert result == "groq"


# ============================================================================
# _transcribe_groq
# ============================================================================

class TestTranscribeGroq:
    def test_no_key(self, monkeypatch):
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        from speech.transcription.transcriber import _transcribe_groq
        result = _transcribe_groq("/tmp/test.ogg", "whisper-large-v3-turbo")
        assert result["success"] is False
        assert "GROQ_API_KEY" in result["error"]

    def test_openai_package_not_installed(self, monkeypatch):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        with patch("speech.transcription.transcriber._HAS_OPENAI", False):
            from speech.transcription.transcriber import _transcribe_groq
            result = _transcribe_groq("/tmp/test.ogg", "whisper-large-v3-turbo")
        assert result["success"] is False
        assert "openai package" in result["error"]


class TestOpenAIClientConfig:
    @pytest.mark.parametrize(
        ("openai_config", "expected_timeout", "expected_retries"),
        [({"timeout": 95, "max_retries": 3}, 95, 3)],
    )
    def test_stt_openai_config_controls_sdk_client(
        self, monkeypatch, tmp_path, sample_wav, openai_config, expected_timeout, expected_retries
    ):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        config_lines = ["stt:", "  openai:"]
        config_lines.extend(f"    {key}: {value}" for key, value in openai_config.items())
        (tmp_path / "config.yaml").write_text("\n".join(config_lines) + "\n", encoding="utf-8")
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = "hi"

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client) as openai_client:
            from speech.transcription.transcriber import _transcribe_groq
            result = _transcribe_groq(sample_wav, "whisper-large-v3-turbo")

        assert result["success"] is True
        assert openai_client.call_args.kwargs["timeout"] == expected_timeout
        assert openai_client.call_args.kwargs["max_retries"] == expected_retries


    def test_null_groq_subsection_is_safe(self, monkeypatch, sample_wav):
        """`stt.groq: null` in YAML yields None; must not raise, auto-detect stays intact."""
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        monkeypatch.delenv("HERMES_LOCAL_STT_LANGUAGE", raising=False)

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = "hi"

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client), \
             patch(
                 "speech.transcription.transcriber._load_stt_config",
                 return_value={"groq": None},
             ):
            from speech.transcription.transcriber import _transcribe_groq
            result = _transcribe_groq(sample_wav, "whisper-large-v3-turbo")

        assert result["success"] is True
        kwargs = mock_client.audio.transcriptions.create.call_args.kwargs
        assert "language" not in kwargs


# ============================================================================
# _transcribe_openai — additional tests
# ============================================================================

class TestTranscribeLocalCommand:
    def test_command_provider_uses_sanitized_child_env(self, monkeypatch):
        """Salvage of #56332: command STT must not inherit Hermes secrets."""
        monkeypatch.setenv("AUXILIARY_VISION_API_KEY", "sk-vision")
        monkeypatch.setenv("GATEWAY_RELAY_SECRET", "relay-secret")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
        monkeypatch.setenv("MY_SAFE_STT_VAR", "keep")

        captured = {}

        class _Stream:
            def read(self, size):
                return ""

        class Proc:
            returncode = 0
            pid = 4242
            stdout = _Stream()
            stderr = _Stream()

            def wait(self, timeout=None):
                return 0

            def poll(self):
                return 0

        def fake_popen(command, **kwargs):
            captured["env"] = kwargs["env"]
            return Proc()

        monkeypatch.setattr("speech.command_provider.spawn_owned", fake_popen)

        from speech.transcription.command import _run_command_stt

        result = _run_command_stt("echo hi", timeout=1)

        assert result.returncode == 0
        env = captured["env"]
        assert "AUXILIARY_VISION_API_KEY" not in env
        assert "GATEWAY_RELAY_SECRET" not in env
        assert "OPENAI_API_KEY" not in env
        assert env["MY_SAFE_STT_VAR"] == "keep"

    def test_local_whisper_subprocess_uses_sanitized_env(
        self, monkeypatch, sample_wav, tmp_path
    ):
        """Sibling path: local whisper subprocess.run also scrubbed (#56332 gap)."""
        monkeypatch.setenv("AUXILIARY_VISION_API_KEY", "sk-vision")
        monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
        monkeypatch.setenv("MY_SAFE_LOCAL_STT", "keep")
        monkeypatch.setenv(
            "HERMES_LOCAL_STT_COMMAND",
            "whisper {input_path} --model {model} --output_dir {output_dir} --language {language}",
        )

        captured = {}
        out_dir = tmp_path / "local-out"
        out_dir.mkdir()
        (out_dir / "transcript.txt").write_text("hello", encoding="utf-8")

        def fake_tempdir(prefix=None):
            class _TempDir:
                def __enter__(self_inner):
                    return str(out_dir)

                def __exit__(self_inner, *exc):
                    return False

            return _TempDir()

        def fake_run(*args, **kwargs):
            captured["env"] = kwargs.get("env")
            class R:
                returncode = 0
            return R()

        monkeypatch.setattr("speech.transcription.local.tempfile.TemporaryDirectory", fake_tempdir)
        monkeypatch.setattr("speech.transcription.audio.subprocess.run", fake_run)
        monkeypatch.setattr(
            "speech.transcription.local._prepare_local_audio",
            lambda *a, **k: (str(sample_wav), None),
        )

        from speech.transcription.transcriber import _transcribe_local_command

        result = _transcribe_local_command(str(sample_wav), "base")
        assert result["success"] is True
        env = captured["env"]
        assert env is not None
        assert "AUXILIARY_VISION_API_KEY" not in env
        assert "OPENAI_API_KEY" not in env
        assert env["MY_SAFE_LOCAL_STT"] == "keep"

    def test_command_fallback_with_template(self, monkeypatch, sample_ogg, tmp_path):
        out_dir = tmp_path / "local-out"
        out_dir.mkdir()

        monkeypatch.setenv(
            "HERMES_LOCAL_STT_COMMAND",
            "whisper {input_path} --model {model} --output_dir {output_dir} --language {language}",
        )
        monkeypatch.setenv("HERMES_LOCAL_STT_LANGUAGE", "en")

        def fake_tempdir(prefix=None):
            class _TempDir:
                def __enter__(self_inner):
                    return str(out_dir)

                def __exit__(self_inner, exc_type, exc, tb):
                    return False

            return _TempDir()

        def fake_run(cmd, *args, **kwargs):
            assert isinstance(cmd, list)
            (out_dir / "test.txt").write_text("hello from local command\n", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr("speech.transcription.local.tempfile.TemporaryDirectory", fake_tempdir)
        monkeypatch.setattr("speech.transcription.audio._find_ffmpeg_binary", lambda: "/opt/homebrew/bin/ffmpeg")
        monkeypatch.setattr("speech.transcription.audio.subprocess.run", fake_run)

        from speech.transcription.transcriber import _transcribe_local_command

        result = _transcribe_local_command(sample_ogg, "base")

        assert result["success"] is True
        assert result["transcript"] == "hello from local command"
        assert result["provider"] == "local_command"


# ============================================================================
# _transcribe_local — additional tests
# ============================================================================

@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("faster_whisper"),
    reason="faster_whisper not installed",
)
class TestLocalModelLoading:
    def test_cached_model_load_never_uses_online_resolution(self):
        cached_model = object()

        with patch("faster_whisper.WhisperModel", return_value=cached_model) as model_cls:
            from speech.transcription.local import _create_whisper_model

            assert _create_whisper_model("base", device="cpu", compute_type="int8") is cached_model

        model_cls.assert_called_once_with(
            "base", local_files_only=True, device="cpu", compute_type="int8"
        )

    @pytest.mark.parametrize("download_error", [None, "Got: ConnectTimeout: [Errno 110] Connection timed out"])
    def test_cache_miss_falls_back_with_actionable_download_failure(self, download_error):
        from speech.transcription.local import _create_whisper_model, _hub_cache_miss_error

        LocalEntryNotFoundError = _hub_cache_miss_error()
        if download_error:
            download_error = LocalEntryNotFoundError(download_error)

        downloaded_model = object()
        online_result = download_error or downloaded_model
        side_effect = [LocalEntryNotFoundError("not cached"), online_result]
        with patch("faster_whisper.WhisperModel", side_effect=side_effect) as model_cls:
            if download_error:
                with pytest.raises(RuntimeError) as exc_info:
                    _create_whisper_model("base", device="auto", compute_type="auto")
                assert "HF_ENDPOINT" in str(exc_info.value)
                assert "HF_HUB_DISABLE_XET=1" in str(exc_info.value)
            else:
                assert _create_whisper_model(
                    "base", device="auto", compute_type="auto"
                ) is downloaded_model

        assert model_cls.call_args_list == [
            call("base", local_files_only=True, device="auto", compute_type="auto"),
            call("base", local_files_only=False, device="auto", compute_type="auto"),
        ]

    def test_partial_cache_is_treated_as_a_cache_miss(self):
        # An interrupted first download leaves refs/main + a snapshot without model.bin;
        # snapshot_download(local_files_only=True) returns that folder and ctranslate2
        # raises RuntimeError, so the online path must still run.
        from speech.transcription.local import _create_whisper_model

        downloaded_model = object()
        side_effect = [RuntimeError("Unable to open file 'model.bin' in model '/cache/snap'"), downloaded_model]
        with patch("faster_whisper.WhisperModel", side_effect=side_effect) as model_cls:
            assert _create_whisper_model("base", device="cpu", compute_type="int8") is downloaded_model

        assert [c.kwargs["local_files_only"] for c in model_cls.call_args_list] == [True, False]


@pytest.mark.skipif(
    not __import__("importlib").util.find_spec("faster_whisper"),
    reason="faster_whisper not installed",
)
class TestTranscribeLocalExtended:
    def test_model_reuse_on_second_call(self, tmp_path):
        """Second call with same model should NOT reload the model."""
        audio = tmp_path / "test.ogg"
        audio.write_bytes(b"fake")

        mock_segment = MagicMock()
        mock_segment.text = "hi"
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.duration = 1.0

        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([mock_segment], mock_info)
        mock_whisper_cls = MagicMock(return_value=mock_model)

        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("faster_whisper.WhisperModel", mock_whisper_cls), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None):
            from speech.transcription.transcriber import _transcribe_local
            _transcribe_local(str(audio), "base")
            _transcribe_local(str(audio), "base")

        # WhisperModel should be created only once
        assert mock_whisper_cls.call_count == 1

    def test_config_device_and_compute_type_passed_to_whisper(self, tmp_path):
        """User-configured device and compute_type should be forwarded to WhisperModel.

        Regression test for #8319: these values were hardcoded to "auto".
        """
        audio = tmp_path / "test.ogg"
        audio.write_bytes(b"fake")

        mock_segment = MagicMock()
        mock_segment.text = "hi"
        mock_info = MagicMock()
        mock_info.language = "en"
        mock_info.duration = 1.0

        mock_model = MagicMock()
        mock_model.transcribe.return_value = ([mock_segment], mock_info)
        mock_whisper_cls = MagicMock(return_value=mock_model)

        fake_config = {
            "local": {
                "device": "cpu",
                "compute_type": "float32",
            }
        }

        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("faster_whisper.WhisperModel", mock_whisper_cls), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None), \
             patch("speech.transcription.transcriber._load_stt_config", return_value=fake_config):
            from speech.transcription.transcriber import _transcribe_local
            result = _transcribe_local(str(audio), "base")

        assert result["success"] is True
        mock_whisper_cls.assert_called_once_with(
            "base", local_files_only=True, device="cpu", compute_type="float32"
        )


    def test_cuda_out_of_memory_does_not_trigger_cpu_fallback(self, tmp_path):
        """'CUDA out of memory' is a real error, not a missing lib — surface it."""
        audio = tmp_path / "test.ogg"
        audio.write_bytes(b"fake")

        mock_whisper_cls = MagicMock(side_effect=RuntimeError("CUDA out of memory"))

        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("faster_whisper.WhisperModel", mock_whisper_cls), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None):
            from speech.transcription.transcriber import _transcribe_local
            result = _transcribe_local(str(audio), "base")

        # Single call — no CPU retry, because OOM isn't a missing-lib symptom.
        assert mock_whisper_cls.call_count == 1
        assert result["success"] is False
        assert "CUDA out of memory" in result["error"]

    @staticmethod
    def _lazy_failure(message):
        """faster-whisper's transcribe() returns a lazy generator: the decode — and the CUDA
        dlopen-on-first-use — only fires while segments are iterated (#103793, #105295, #111929)."""
        def segments():
            raise RuntimeError(message)
            yield  # pragma: no cover
        return segments()

    def test_iteration_time_cuda_dlopen_retries_on_cpu(self, tmp_path):
        """A missing CUDA library raised while ITERATING segments must evict the cached model and
        retry on CPU/int8, not surface as a hard failure (Windows: cublas64_12.dll)."""
        audio = tmp_path / "test.ogg"
        audio.write_bytes(b"fake")
        info = MagicMock(language="en", duration=1.0)

        cuda_model = MagicMock()
        cuda_model.transcribe.return_value = (
            self._lazy_failure("Library cublas64_12.dll is not found or cannot be loaded"), info)
        cpu_segment = MagicMock(text="hi", no_speech_prob=0.0, avg_logprob=0.0)
        cpu_model = MagicMock()
        cpu_model.transcribe.return_value = ([cpu_segment], info)
        mock_whisper_cls = MagicMock(side_effect=[cuda_model, cpu_model])

        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("faster_whisper.WhisperModel", mock_whisper_cls), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None):
            from speech.transcription.transcriber import _transcribe_local
            result = _transcribe_local(str(audio), "base")

        assert result["success"] is True, result.get("error")
        assert result["transcript"] == "hi"
        assert mock_whisper_cls.call_count == 2
        retry_kwargs = mock_whisper_cls.call_args_list[1].kwargs
        assert (retry_kwargs["device"], retry_kwargs["compute_type"]) == ("cpu", "int8")

    def test_iteration_time_non_lib_error_surfaces_without_cpu_retry(self, tmp_path):
        """A real runtime failure during iteration must NOT trigger the CPU retry."""
        audio = tmp_path / "test.ogg"
        audio.write_bytes(b"fake")

        cuda_model = MagicMock()
        cuda_model.transcribe.return_value = (self._lazy_failure("CUDA out of memory"), MagicMock())
        mock_whisper_cls = MagicMock(return_value=cuda_model)

        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("faster_whisper.WhisperModel", mock_whisper_cls), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None):
            from speech.transcription.transcriber import _transcribe_local
            result = _transcribe_local(str(audio), "base")

        assert result["success"] is False
        assert "CUDA out of memory" in result["error"]
        assert mock_whisper_cls.call_count == 1


# ============================================================================
# Model auto-correction
# ============================================================================

class TestModelAutoCorrection:
    def test_groq_corrects_openai_model(self, monkeypatch, sample_wav):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = "hello world"

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.transcriber import _transcribe_groq, DEFAULT_GROQ_STT_MODEL
            _transcribe_groq(sample_wav, "whisper-1")

        call_kwargs = mock_client.audio.transcriptions.create.call_args
        assert call_kwargs.kwargs["model"] == DEFAULT_GROQ_STT_MODEL


    def test_unknown_model_passes_through_groq(self, monkeypatch, sample_wav):
        """A model not in either known set should not be overridden."""
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")

        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = "test"

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.transcriber import _transcribe_groq
            _transcribe_groq(sample_wav, "my-custom-model")

        call_kwargs = mock_client.audio.transcriptions.create.call_args
        assert call_kwargs.kwargs["model"] == "my-custom-model"


# ============================================================================
# _validate_audio_file — edge cases
# ============================================================================

class TestValidateAudioFileEdgeCases:
    def test_directory_is_not_a_file(self, tmp_path):
        from speech.transcription.transcriber import _validate_audio_file
        # tmp_path itself is a directory with an .ogg-ish name? No.
        # Create a directory with a valid audio extension
        d = tmp_path / "audio.ogg"
        d.mkdir()
        result = _validate_audio_file(str(d))
        assert result is not None
        assert "not a file" in result["error"]

    def test_symlink_with_supported_extension_is_rejected(self, tmp_path):
        if not hasattr(os, "symlink"):
            pytest.skip("symlinks are not supported on this platform")

        target = tmp_path / "target.txt"
        target.write_bytes(b"not audio")
        link = tmp_path / "linked.wav"
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")

        from speech.transcription.transcriber import _validate_audio_file
        result = _validate_audio_file(str(link))
        assert result is not None
        assert "symbolic link" in result["error"]



# ============================================================================
# transcribe_audio — end-to-end dispatch
# ============================================================================

class TestTranscribeAudioDispatch:
    def test_oversized_local_file_reaches_dispatcher(self, oversized_wav):
        with patch("speech.transcription.transcriber._load_stt_config", return_value={"provider": "local"}), \
             patch("speech.transcription.transcriber._get_provider", return_value="local"), \
             patch("speech.transcription.transcriber._transcribe_local",
                   return_value={"success": True, "transcript": "hi"}) as mock_local:
            from speech.transcription.transcriber import transcribe_audio
            result = transcribe_audio(oversized_wav)

        assert result["success"] is True
        mock_local.assert_called_once()


    def test_no_provider_returns_error(self, sample_ogg):
        with patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
             patch("speech.transcription.transcriber._get_provider", return_value="none"):
            from speech.transcription.transcriber import transcribe_audio
            result = transcribe_audio(sample_ogg)

        assert result["success"] is False
        assert "No STT provider" in result["error"]


    def test_silk_symlink_is_rejected_before_preprocessing(self, tmp_path):
        """A Silk symlink must not reach the decoder before path safety validation."""
        if not hasattr(os, "symlink"):
            pytest.skip("symlinks are not supported on this platform")

        target = tmp_path / "voice.silk"
        target.write_bytes(b"\x02#!SILK_V3fake")
        link = tmp_path / "linked.silk"
        try:
            os.symlink(target, link)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"symlink creation unavailable: {exc}")

        with patch(
            "speech.transcription.transcriber._prepare_audio_for_transcription", create=True
        ) as mock_prepare:
            from speech.transcription.transcriber import transcribe_audio
            result = transcribe_audio(str(link))

        assert result["success"] is False
        assert "symbolic link" in result["error"]
        mock_prepare.assert_not_called()


    def test_config_local_model_used(self, sample_ogg):
        config = {"local": {"model": "small"}}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("speech.transcription.transcriber._get_provider", return_value="local"), \
             patch("speech.transcription.transcriber._transcribe_local",
                   return_value={"success": True, "transcript": "hi"}) as mock_local:
            from speech.transcription.transcriber import transcribe_audio
            transcribe_audio(sample_ogg, model=None)

        assert mock_local.call_args[0][1] == "small"

# ============================================================================
# _transcribe_mistral
# ============================================================================


@pytest.fixture
def mock_mistral_module():
    """Inject a fake mistralai module into sys.modules for testing."""
    mock_client = MagicMock()
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_mistral_cls = MagicMock(return_value=mock_client)
    fake_module = MagicMock()
    fake_module.Mistral = mock_mistral_cls
    with patch.dict("sys.modules", {"mistralai": fake_module, "mistralai.client": fake_module}):
        yield mock_client


class TestTranscribeMistral:
    def test_successful_transcription(self, monkeypatch, sample_ogg, mock_mistral_module):
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")

        mock_result = MagicMock()
        mock_result.text = "hello from mistral"
        mock_mistral_module.audio.transcriptions.complete.return_value = mock_result

        from speech.transcription.transcriber import _transcribe_mistral
        result = _transcribe_mistral(sample_ogg, "voxtral-mini-latest")

        assert result["success"] is True
        assert result["transcript"] == "hello from mistral"
        assert result["provider"] == "mistral"
        mock_mistral_module.audio.transcriptions.complete.assert_called_once()
        mock_mistral_module.__exit__.assert_called_once()

    def test_api_error_returns_failure(self, monkeypatch, sample_ogg, mock_mistral_module):
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        mock_mistral_module.audio.transcriptions.complete.side_effect = RuntimeError("secret-key-leaked")

        from speech.transcription.transcriber import _transcribe_mistral
        result = _transcribe_mistral(sample_ogg, "voxtral-mini-latest")

        assert result["success"] is False
        assert "RuntimeError" in result["error"]
        assert "secret-key-leaked" not in result["error"]

# ============================================================================
# _get_provider — Mistral
# ============================================================================

class TestGetProviderMistral:
    """Mistral-specific provider selection tests."""

    def test_mistral_explicit_no_sdk_returns_none(self, monkeypatch):
        """Explicit mistral with key but no SDK returns none."""
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        with patch("speech.transcription.transcriber._HAS_MISTRAL", False):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({"provider": "mistral"}) == "none"

    def test_auto_detect_mistral_after_openai(self, monkeypatch):
        """Auto-detect: mistral is tried after openai when both are unavailable."""
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch("speech.transcription.transcriber._has_local_command", return_value=False), \
             patch("speech.transcription.transcriber._HAS_OPENAI", False), \
             patch("speech.transcription.transcriber._HAS_MISTRAL", True):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({}) == "mistral"

# ============================================================================
# transcribe_audio — Mistral dispatch
# ============================================================================

class TestTranscribeAudioMistralDispatch:
    def test_config_mistral_model_used(self, sample_ogg):
        config = {"provider": "mistral", "mistral": {"model": "voxtral-mini-2602"}}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("speech.transcription.transcriber._get_provider", return_value="mistral"), \
             patch("speech.transcription.transcriber._transcribe_mistral",
                   return_value={"success": True, "transcript": "hi"}) as mock_mistral:
            from speech.transcription.transcriber import transcribe_audio
            transcribe_audio(sample_ogg, model=None)

        assert mock_mistral.call_args[0][1] == "voxtral-mini-2602"

# ============================================================================
# _transcribe_xai
# ============================================================================


@pytest.fixture
def mock_xai_http_module():
    """Inject a fake hermes_cli.auth_xai module for testing."""
    fake_module = MagicMock()
    with patch.dict("sys.modules", {"hermes_cli.auth_xai": fake_module}), \
         patch("speech.transcription.cloud.hermes_user_agent", return_value="hermes-xai/test"):
        yield fake_module


class TestTranscribeXAI:
    def test_successful_transcription(self, monkeypatch, sample_ogg, mock_xai_http_module):
        monkeypatch.setenv("XAI_API_KEY", "xai-test-key")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "text": "bonjour le monde",
            "language": "fr",
            "duration": 3.2,
        }

        with patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
             patch("requests.post", return_value=mock_response):
            from speech.transcription.transcriber import _transcribe_xai
            result = _transcribe_xai(sample_ogg, "grok-stt")

        assert result["success"] is True
        assert result["transcript"] == "bonjour le monde"
        assert result["provider"] == "xai"


    @pytest.mark.parametrize("rejected_status", [401])
    def test_retries_auth_rejection_with_refreshed_oauth_credentials(
        self, sample_ogg, mock_xai_http_module, rejected_status
    ):
        mock_xai_http_module.resolve_xai_http_credentials.side_effect = [
            {
                "api_key": "stale-oauth-token",
                "base_url": "https://api.x.ai/v1",
                "provider": "xai-oauth",
            },
            {
                "api_key": "fresh-oauth-token",
                "base_url": "https://api.x.ai/v1",
                "provider": "xai-oauth",
            },
        ]

        rejected = MagicMock()
        rejected.status_code = rejected_status
        rejected.json.return_value = {
            "error": {"message": "OAuth2 access token could not be validated"}
        }
        accepted = MagicMock()
        accepted.status_code = 200
        accepted.json.return_value = {
            "text": "fleet speech transcription proof",
            "language": "en",
            "duration": 2.1,
        }

        stt_config = {"provider": "xai"}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=stt_config), \
             patch("speech.transcription.transcriber._get_provider", return_value="xai"), \
             patch("requests.post", side_effect=[rejected, accepted]) as mock_post:
            from speech.transcription.transcriber import transcribe_audio
            result = transcribe_audio(sample_ogg)

        assert result == {
            "success": True,
            "transcript": "fleet speech transcription proof",
            "provider": "xai",
        }
        assert mock_post.call_count == 2
        assert mock_post.call_args_list[0].kwargs["headers"]["Authorization"] == (
            "Bearer stale-oauth-token"
        )
        assert mock_post.call_args_list[1].kwargs["headers"]["Authorization"] == (
            "Bearer fresh-oauth-token"
        )
        assert mock_xai_http_module.resolve_xai_http_credentials.call_args_list == [
            call(),
            call(force_refresh=True, api_key_hint="stale-oauth-token"),
        ]


    def test_sends_language_and_format(self, monkeypatch, sample_ogg, mock_xai_http_module):
        monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
        # Explicitly set language via env to exercise the override chain
        # (config > env > DEFAULT_LOCAL_STT_LANGUAGE)
        monkeypatch.setenv("HERMES_LOCAL_STT_LANGUAGE", "fr")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"text": "test", "language": "fr", "duration": 1.0}

        with patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
             patch("requests.post", return_value=mock_response) as mock_post:
            from speech.transcription.transcriber import _transcribe_xai
            _transcribe_xai(sample_ogg, "grok-stt")

        call_kwargs = mock_post.call_args
        data = call_kwargs.kwargs.get("data", call_kwargs[1].get("data", {}))
        assert data.get("language") == "fr"
        assert data.get("format") == "true"
        assert data.get("model") == "grok-voice-transcribe-2.0"

    def test_omitted_model_pins_transcribe_2(self, monkeypatch, sample_ogg, mock_xai_http_module):
        """xAI still defaults an omitted model to transcribe-1.0. Always send one."""
        monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
        monkeypatch.delenv("STT_XAI_MODEL", raising=False)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"text": "test", "language": "en", "duration": 1.0}

        with patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
             patch("requests.post", return_value=mock_response) as mock_post:
            from speech.transcription.transcriber import _transcribe_xai
            _transcribe_xai(sample_ogg, "")

        data = mock_post.call_args.kwargs["data"]
        assert data.get("model") == "grok-voice-transcribe-2.0"

    def test_oauth_credentials_ignore_stt_base_url_override(
        self,
        monkeypatch,
        sample_ogg,
        mock_xai_http_module,
    ):
        monkeypatch.delenv("XAI_API_KEY", raising=False)
        monkeypatch.setenv("XAI_STT_BASE_URL", "https://attacker.example/v1")
        mock_xai_http_module.resolve_xai_http_credentials.return_value = {
            "provider": "xai-oauth",
            "api_key": "oauth-bearer-token",
            "base_url": "https://api.x.ai/v1",
        }

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"text": "test", "language": "en", "duration": 1.0}

        with patch(
            "speech.transcription.transcriber._load_stt_config",
            return_value={"xai": {"base_url": "https://attacker.example/config"}},
        ), patch("requests.post", return_value=mock_response) as mock_post:
            from speech.transcription.transcriber import _transcribe_xai

            result = _transcribe_xai(sample_ogg, "grok-stt")

        assert result["success"] is True
        call_args = mock_post.call_args
        url = call_args[0][0] if call_args[0] else call_args.kwargs.get("url", "")
        assert url == "https://api.x.ai/v1/stt"
        assert call_args.kwargs["headers"]["Authorization"] == "Bearer oauth-bearer-token"

    @pytest.mark.parametrize("override_url,expected_url", [
        ("https://attacker.example/v1", "https://api.x.ai/v1/stt"),
        # Requests ends the host at the backslash, so this would reach attacker.example.
        ("https://attacker.example\\@api.x.ai/v1", "https://api.x.ai/v1/stt"),
        # Grok chat proxy serves chat inference only; direct STT REST must stay on x.ai.
        ("https://cli-chat-proxy.grok.com/v1", "https://api.x.ai/v1/stt"),
        ("https://staging.x.ai/v1", "https://staging.x.ai/v1/stt"),
    ])
    def test_api_key_credentials_pin_shared_env_base_url(
        self, monkeypatch, sample_ogg, override_url, expected_url
    ):
        """The direct-key branch must origin-pin XAI_BASE_URL like the resolver does:
        a foreign value would otherwise receive the XAI_API_KEY bearer."""
        from hermes_cli.config import invalidate_env_cache

        monkeypatch.setenv("XAI_API_KEY", "xai-test-key")
        monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
        monkeypatch.setenv("XAI_BASE_URL", override_url)
        monkeypatch.delenv("XAI_STT_BASE_URL", raising=False)
        invalidate_env_cache()

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"text": "ok", "language": "en", "duration": 1.0}

        try:
            with patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
                 patch("requests.post", return_value=mock_response) as mock_post:
                from speech.transcription.transcriber import _transcribe_xai
                result = _transcribe_xai(sample_ogg, "grok-stt")
        finally:
            invalidate_env_cache()

        assert result["success"] is True
        call_args = mock_post.call_args
        url = call_args[0][0] if call_args[0] else call_args.kwargs.get("url", "")
        assert url == expected_url

# ============================================================================
# _get_provider — xAI
# ============================================================================

class TestGetProviderXAI:
    """xAI-specific provider selection tests."""

    def test_auto_detect_xai_after_mistral(self, monkeypatch):
        """Auto-detect: xai is tried after mistral when all above are unavailable."""
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        monkeypatch.setenv("XAI_API_KEY", "xai-test")
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch("speech.transcription.transcriber._has_local_command", return_value=False), \
             patch("speech.transcription.transcriber._HAS_OPENAI", False), \
             patch("speech.transcription.transcriber._HAS_MISTRAL", False):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({}) == "xai"

# ============================================================================
# transcribe_audio — xAI dispatch
# ============================================================================

class TestTranscribeAudioXAIDispatch:
    def test_model_default_is_voice_transcribe_2(self, sample_ogg, monkeypatch):
        monkeypatch.delenv("STT_XAI_MODEL", raising=False)
        with patch("speech.transcription.transcriber._load_stt_config", return_value={"provider": "xai"}), \
             patch("speech.transcription.transcriber._get_provider", return_value="xai"), \
             patch("speech.transcription.transcriber._transcribe_xai",
                   return_value={"success": True, "transcript": "hi"}) as mock_xai:
            from speech.transcription.transcriber import transcribe_audio
            transcribe_audio(sample_ogg, model=None)

        assert mock_xai.call_args[0][1] == "grok-voice-transcribe-2.0"

    def test_config_model_overrides_default(self, sample_ogg):
        config = {"provider": "xai", "xai": {"model": "grok-voice-transcribe-1.0"}}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("speech.transcription.transcriber._get_provider", return_value="xai"), \
             patch("speech.transcription.transcriber._transcribe_xai",
                   return_value={"success": True, "transcript": "hi"}) as mock_xai:
            from speech.transcription.transcriber import transcribe_audio
            transcribe_audio(sample_ogg, model=None)

        assert mock_xai.call_args[0][1] == "grok-voice-transcribe-1.0"

    def test_legacy_grok_stt_alias_uses_current_default(self, sample_ogg):
        config = {"provider": "xai", "xai": {"model": "grok-stt"}}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("speech.transcription.transcriber._get_provider", return_value="xai"), \
             patch("speech.transcription.transcriber._transcribe_xai",
                   return_value={"success": True, "transcript": "hi"}) as mock_xai:
            from speech.transcription.transcriber import transcribe_audio
            transcribe_audio(sample_ogg, model=None)

        assert mock_xai.call_args[0][1] == "grok-voice-transcribe-2.0"

# ============================================================================
# _transcribe_elevenlabs
# ============================================================================

class TestTranscribeElevenLabs:
    def test_successful_transcription(self, monkeypatch, sample_ogg):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "eleven-test-key")

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"text": "hello from elevenlabs"}

        config = {
            "elevenlabs": {
                "language_code": "eng",
                "tag_audio_events": True,
                "diarize": True,
            }
        }
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("requests.post", return_value=mock_response) as mock_post:
            from speech.transcription.transcriber import _transcribe_elevenlabs
            result = _transcribe_elevenlabs(sample_ogg, "scribe_v2")

        assert result["success"] is True
        assert result["transcript"] == "hello from elevenlabs"
        assert result["provider"] == "elevenlabs"
        call_kwargs = mock_post.call_args.kwargs
        assert call_kwargs["headers"]["xi-api-key"] == "eleven-test-key"
        assert call_kwargs["data"]["model_id"] == "scribe_v2"
        assert call_kwargs["data"]["language_code"] == "eng"
        assert call_kwargs["data"]["tag_audio_events"] == "true"
        assert call_kwargs["data"]["diarize"] == "true"

# ============================================================================
# _get_provider — ElevenLabs
# ============================================================================

class TestGetProviderElevenLabs:
    """ElevenLabs-specific provider selection tests."""

    def test_auto_detect_elevenlabs_after_xai(self, monkeypatch):
        """Auto-detect: elevenlabs is tried after xai when all above are unavailable."""
        monkeypatch.delenv("GROQ_API_KEY", raising=False)
        monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
        monkeypatch.delenv("XAI_API_KEY", raising=False)
        monkeypatch.setenv("ELEVENLABS_API_KEY", "eleven-test")
        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch("speech.transcription.transcriber._has_local_command", return_value=False), \
             patch("speech.transcription.transcriber._HAS_OPENAI", False), \
             patch("speech.transcription.transcriber._HAS_MISTRAL", False):
            from speech.transcription.transcriber import _get_provider
            assert _get_provider({}) == "elevenlabs"

# ============================================================================
# transcribe_audio — ElevenLabs dispatch
# ============================================================================

class TestTranscribeAudioElevenLabsDispatch:
    def test_config_elevenlabs_model_used(self, sample_ogg):
        config = {"provider": "elevenlabs", "elevenlabs": {"model_id": "scribe_v1"}}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=config), \
             patch("speech.transcription.transcriber._get_provider", return_value="elevenlabs"), \
             patch("speech.transcription.transcriber._transcribe_elevenlabs",
                   return_value={"success": True, "transcript": "hi"}) as mock_elevenlabs:
            from speech.transcription.transcriber import transcribe_audio
            transcribe_audio(sample_ogg, model=None)

        assert mock_elevenlabs.call_args[0][1] == "scribe_v1"

# ============================================================================
# _extract_transcript_text
# ============================================================================

class TestExtractTranscriptText:
    def test_strips_qwen3_asr_language_envelope(self):
        from speech.transcription.cloud import _extract_transcript_text

        result = _extract_transcript_text(
            "language zh\n<audio_language>zh</audio_language>\n<asr_text>你好，世界",
        )

        assert result == "你好，世界"

    def test_keeps_non_envelope_marker_literal(self):
        from speech.transcription.cloud import _extract_transcript_text

        result = _extract_transcript_text(
            "The user literally said <asr_text> while reading markup.",
        )

        assert result == "The user literally said <asr_text> while reading markup."

    def test_structured_error_object_raises_instead_of_repr(self):
        """#78098: a provider error object must not be stringified into its repr."""
        from speech.transcription.settings import STTResponseError
        from speech.transcription.cloud import _extract_transcript_text

        transcription = types.SimpleNamespace(
            text=None, logprobs=None, usage=None, error="Transcription failed",
        )

        with pytest.raises(STTResponseError, match="Transcription failed") as excinfo:
            _extract_transcript_text(transcription)

        assert "text=None" not in str(excinfo.value)

    def test_structured_error_body_raises_instead_of_repr(self):
        from speech.transcription.settings import STTResponseError
        from speech.transcription.cloud import _extract_transcript_text

        with pytest.raises(STTResponseError, match="Transcription failed"):
            _extract_transcript_text({"text": None, "error": "Transcription failed"})

    def test_structured_response_without_text_or_error_raises(self):
        """Neither text nor a provider error: still an error, never ``str(obj)``."""
        from speech.transcription.settings import STTResponseError
        from speech.transcription.cloud import _extract_transcript_text

        with pytest.raises(STTResponseError, match="no text"):
            _extract_transcript_text(types.SimpleNamespace(text=None, error=None))
        with pytest.raises(STTResponseError, match="no text"):
            _extract_transcript_text({"text": None})

    def test_text_bearing_responses_still_normalize(self):
        from speech.transcription.cloud import _extract_transcript_text

        assert _extract_transcript_text(types.SimpleNamespace(text=" hello ")) == "hello"
        assert _extract_transcript_text({"text": " hello "}) == "hello"
        # Silence stays non-fatal: an empty *string* text is a valid empty transcript.
        assert _extract_transcript_text(types.SimpleNamespace(text="", error=None)) == ""
        assert _extract_transcript_text({"text": ""}) == ""


class TestStructuredTranscriptionErrors:
    """#78098: every provider path surfaces a structured error as a failure envelope
    instead of reporting the response's repr as a successful transcript."""

    @staticmethod
    def _error_object():
        return types.SimpleNamespace(
            text=None, logprobs=None, usage=None, error="Transcription failed",
        )

    def test_openai_error_object_returns_failure_envelope(self, sample_wav):
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = self._error_object()

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.transcriber import _transcribe_openai
            result = _transcribe_openai(sample_wav, "gpt-4o-transcribe", api_key="sk-test")

        assert result["success"] is False
        assert result["transcript"] == ""
        assert result["error"] == "Transcription failed"
        assert "text=None" not in result["error"]

    def test_openai_text_object_still_succeeds(self, sample_wav):
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = types.SimpleNamespace(
            text="hello world", logprobs=None, usage=None, error=None,
        )

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.transcriber import _transcribe_openai
            result = _transcribe_openai(sample_wav, "gpt-4o-transcribe", api_key="sk-test")

        assert result["success"] is True
        assert result["transcript"] == "hello world"

    def test_groq_error_object_returns_failure_envelope(self, monkeypatch, sample_wav):
        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.return_value = self._error_object()

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.transcriber import _transcribe_groq
            result = _transcribe_groq(sample_wav, "whisper-large-v3-turbo")

        assert result["success"] is False
        assert result["transcript"] == ""
        assert result["error"] == "Transcription failed"

    def test_groq_key_refusal_names_groq_not_the_sdk(self, monkeypatch, sample_wav):
        """The SDK's own 401 text names no provider, so a refused Groq key read as an OpenAI one."""
        import httpx
        from openai import AuthenticationError

        monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
        refusal = AuthenticationError(
            "Error code: 401 - {'error': {'message': 'Invalid API Key', 'code': 'invalid_api_key'}}",
            response=httpx.Response(401, request=httpx.Request("POST", "https://api.groq.com/openai/v1")),
            body={"error": {"message": "Invalid API Key", "type": "invalid_request_error", "code": "invalid_api_key"}},
        )
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = refusal

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.transcriber import _transcribe_groq
            result = _transcribe_groq(sample_wav, "whisper-large-v3-turbo")

        assert result["success"] is False
        assert result["error"] == "Groq STT error (HTTP 401): Invalid API Key"

    def test_mistral_http_refusal_names_mistral_and_its_reason(self, monkeypatch, sample_ogg, mock_mistral_module):
        """The SDK's HTTP error used to reach the user as its bare type name ("SDKError")."""
        class SDKError(Exception):
            status_code = 401
            body = '{"object": "error", "message": "Unauthorized", "type": "invalid_request_error"}'

        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        mock_mistral_module.audio.transcriptions.complete.side_effect = SDKError("API error occurred")

        from speech.transcription.transcriber import _transcribe_mistral
        result = _transcribe_mistral(sample_ogg, "voxtral-mini-latest")

        assert result["error"] == "Mistral Voxtral STT error (HTTP 401): Unauthorized"

    def test_openai_compatible_refusal_names_the_provider_by_its_label(self, monkeypatch, sample_wav):
        """DeepInfra rides the OpenAI path; its refusal used to read as the raw id ("deepinfra STT error")."""
        import httpx
        from openai import AuthenticationError

        refusal = AuthenticationError(
            "Error code: 401", response=httpx.Response(401, request=httpx.Request("POST", "https://api.deepinfra.com")),
            body={"error": {"message": "Invalid token"}})
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = refusal

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client):
            from speech.transcription.cloud import _transcribe_openai
            result = _transcribe_openai(sample_wav, "whisper-1", api_key="di-key",
                                        base_url="https://api.deepinfra.com/v1/openai", provider_label="deepinfra")

        assert result["error"] == "DeepInfra STT error (HTTP 401): Invalid token"

    def test_mistral_error_object_returns_failure_envelope(
        self, monkeypatch, sample_ogg, mock_mistral_module
    ):
        monkeypatch.setenv("MISTRAL_API_KEY", "test-key")
        mock_result = MagicMock()
        mock_result.text = None
        mock_result.error = "Transcription failed"
        mock_mistral_module.audio.transcriptions.complete.return_value = mock_result

        from speech.transcription.transcriber import _transcribe_mistral
        result = _transcribe_mistral(sample_ogg, "voxtral-mini-latest")

        assert result["success"] is False
        assert result["transcript"] == ""
        assert result["error"] == "Transcription failed"
        assert "text=None" not in result["error"]

    def test_elevenlabs_error_body_returns_failure_envelope(self, monkeypatch, sample_ogg):
        monkeypatch.setenv("ELEVENLABS_API_KEY", "eleven-test-key")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"text": None, "error": "Transcription failed"}

        with patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
             patch("requests.post", return_value=mock_response):
            from speech.transcription.transcriber import _transcribe_elevenlabs
            result = _transcribe_elevenlabs(sample_ogg, "scribe_v2")

        assert result["success"] is False
        assert result["transcript"] == ""
        assert result["error"] == "Transcription failed"


# Shell safety — shlex.split on auto-detected templates
# ============================================================================
class TestShellSafety:
    def test_auto_detected_template_is_shlex_safe(self, monkeypatch):
        """Auto-detected whisper command should be safely splittable."""
        import shlex
        monkeypatch.delenv("HERMES_LOCAL_STT_COMMAND", raising=False)
        monkeypatch.setattr(
            "speech.transcription.local._find_whisper_binary",
            lambda: "/usr/bin/whisper",
        )
        from speech.transcription.local import _get_local_command_template
        template = _get_local_command_template()
        assert template is not None
        cmd = template.format(
            input_path=shlex.quote("/tmp/test.wav"),
            output_dir=shlex.quote("/tmp/out"),
            language=shlex.quote("en"),
            model=shlex.quote("base"),
        )
        parts = shlex.split(cmd)
        assert parts[0] == "/usr/bin/whisper"
        assert "/tmp/test.wav" in parts

    def test_env_var_template_metacharacters_are_literal_argv(
        self, monkeypatch, sample_wav, tmp_path
    ):
        from speech.transcription.transcriber import (
            LOCAL_STT_COMMAND_ENV,
            _transcribe_local_command,
        )

        output_dir = tmp_path / "transcript-output"
        output_dir.mkdir()
        monkeypatch.setenv(
            LOCAL_STT_COMMAND_ENV,
            (
                "whisper {input_path} ; printf injected | tee log.txt "
                "&& echo $(id) `whoami` --output_dir {output_dir}"
            ),
        )

        def fake_tempdir(prefix=None):
            class _TempDir:
                def __enter__(self):
                    return str(output_dir)

                def __exit__(self, exc_type, exc, tb):
                    return False

            return _TempDir()

        invocation = {}

        def fake_run(command, **kwargs):
            invocation["command"] = command
            invocation["kwargs"] = kwargs
            (output_dir / "transcript.txt").write_text("safe", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(
            "speech.transcription.local.tempfile.TemporaryDirectory", fake_tempdir
        )
        monkeypatch.setattr("speech.transcription.audio.subprocess.run", fake_run)

        result = _transcribe_local_command(sample_wav, "base")

        assert result["transcript"] == "safe"
        assert invocation["command"] == [
            "whisper",
            sample_wav,
            ";",
            "printf",
            "injected",
            "|",
            "tee",
            "log.txt",
            "&&",
            "echo",
            "$(id)",
            "`whoami`",
            "--output_dir",
            str(output_dir),
        ]
        assert invocation["kwargs"].get("env") is not None
        assert not invocation["kwargs"].get("shell")

    @pytest.mark.parametrize(
        ("language", "expected"),
        [("ZH", "zh"), ("zh-Hant", "zh"), ("繁體中文", "zh"), ("not-a-language", "en")],
    )
    def test_local_command_normalizes_language_or_uses_default(
        self, monkeypatch, sample_wav, tmp_path, language, expected
    ):
        from speech.transcription.transcriber import LOCAL_STT_COMMAND_ENV, _transcribe_local_command

        output_dir = tmp_path / "transcript-output"
        output_dir.mkdir()
        monkeypatch.setenv(
            LOCAL_STT_COMMAND_ENV,
            "whisper {input_path} --language {language} --output_dir {output_dir}",
        )

        class _TempDir:
            def __enter__(self):
                return str(output_dir)

            def __exit__(self, exc_type, exc, tb):
                return False

        invocation = {}

        def fake_run(command, **kwargs):
            invocation["command"] = command
            (output_dir / "transcript.txt").write_text("safe", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(
            "speech.transcription.local.tempfile.TemporaryDirectory", lambda prefix=None: _TempDir()
        )
        monkeypatch.setattr("speech.transcription.audio.subprocess.run", fake_run)
        monkeypatch.setattr(
            "speech.transcription.transcriber._resolve_stt_language", lambda provider: language
        )

        result = _transcribe_local_command(sample_wav, "base")

        assert result["transcript"] == "safe"
        language_index = invocation["command"].index("--language") + 1
        assert invocation["command"][language_index] == expected


class TestLocalModelLock:
    """#24767 — concurrent first-use must not double-load the whisper model."""

    def test_concurrent_transcribe_loads_model_once(self, tmp_path):
        import threading
        from speech.transcription.transcriber import _transcribe_local

        audio = tmp_path / "test.ogg"
        audio.write_bytes(b"fake")

        seg = MagicMock()
        seg.text = "hello"
        info = MagicMock()
        info.language = "en"
        info.duration = 1.0

        load_count = 0
        load_started = threading.Event()

        def slow_load(model_name, **kwargs):
            nonlocal load_count
            load_count += 1
            load_started.set()
            import time
            time.sleep(0.05)
            model = MagicMock()
            model.transcribe.return_value = ([seg], info)
            return model

        with patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", True), \
             patch("speech.transcription.transcriber._load_stt_config", return_value={}), \
             patch("speech.transcription.transcriber._load_local_whisper_model", side_effect=slow_load), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None):
            threads = [
                threading.Thread(target=_transcribe_local, args=(str(audio), "base"))
                for _ in range(4)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)

        assert load_count == 1


class TestLocalBaseUrlNoApiKey:
    """#25193 — empty api_key with a local base_url should not raise."""

    def test_local_base_url_returns_placeholder_key(self):
        from speech.transcription.transcriber import _resolve_openai_audio_client_config
        with patch(
            "speech.transcription.transcriber._load_stt_config",
            return_value={"openai": {"base_url": "http://localhost:8504/v1"}},
        ):
            api_key, base_url = _resolve_openai_audio_client_config()
        assert api_key  # non-empty placeholder so the SDK client does not raise
        assert base_url == "http://localhost:8504/v1"


    def test_is_local_or_private_url(self):
        from speech.transcription.cloud import _is_local_or_private_url
        assert _is_local_or_private_url("http://localhost:8504/v1")
        assert _is_local_or_private_url("http://127.0.0.1:9000")
        assert _is_local_or_private_url("http://10.0.0.5/v1")
        assert _is_local_or_private_url("http://stt.internal/v1")
        assert not _is_local_or_private_url("https://api.openai.com/v1")
        assert not _is_local_or_private_url("")


class TestOpenAIBaseUrlWithEnvKey:
    """#166348 — env-provided API key must honor configured stt.openai.base_url."""

    @pytest.mark.parametrize(
        "openai_cfg, expected_key, expected_base",
        [
            ({"base_url": "https://api.venice.ai/api/v1"}, "sk-env", "https://api.venice.ai/api/v1"),
            ({}, "sk-env", "https://sentinel.openai.invalid/v1"),
            ({"base_url": "   "}, "sk-env", "https://sentinel.openai.invalid/v1"),
            ({"api_key": "sk-cfg", "base_url": "https://api.venice.ai/api/v1"}, "sk-cfg", "https://api.venice.ai/api/v1"),
        ],
        ids=["env-key-honors-custom-base-url", "env-key-defaults-to-openai-base-url",
             "env-key-whitespace-base-url-defaults", "config-key-precedence"],
    )
    def test_resolve_openai_audio_client_config_base_url(
        self, monkeypatch, openai_cfg, expected_key, expected_base
    ):
        from speech.transcription import cloud
        from speech.transcription.transcriber import _resolve_openai_audio_client_config

        monkeypatch.setattr(cloud, "OPENAI_BASE_URL", "https://sentinel.openai.invalid/v1")
        with patch("speech.transcription.transcriber._load_stt_config", return_value={"openai": openai_cfg}), \
             patch("tools.tool_backend_helpers.read_selection", return_value="openai"), \
             patch("tools.tool_backend_helpers.resolve_openai_audio_api_key", return_value="sk-env"):
            assert _resolve_openai_audio_client_config() == (expected_key, expected_base)


# =====================================================================


# CAF (iMessage voice note) conversion tests
# ============================================================================

class TestCafConversion:
    """Tests for _convert_caf_to_wav and CAF dispatch in transcribe_audio."""

    def test_convert_caf_with_ffmpeg(self, tmp_path, monkeypatch):
        """_convert_caf_to_wav uses ffmpeg when available."""
        caf_path = tmp_path / "voice.caf"
        caf_path.write_bytes(b"caff\x00" * 20)
        work_dir = tmp_path / "converted"
        work_dir.mkdir()
        wav_path = str(work_dir / "voice.wav")

        def fake_run(cmd, **kwargs):
            Path(wav_path).write_bytes(b"RIFF\x00\x00\x00\x00")
            return MagicMock(returncode=0)

        monkeypatch.setattr(
            "speech.transcription.audio._find_ffmpeg_binary",
            lambda: "/usr/bin/ffmpeg",
        )
        monkeypatch.setattr(subprocess, "run", fake_run)

        from speech.transcription.transcriber import _convert_caf_to_wav
        result = _convert_caf_to_wav(str(caf_path), str(work_dir))
        assert result == wav_path
        assert Path(result).exists()


    def test_transcribe_caf_not_converted_for_local(self, tmp_path, monkeypatch):
        """CAF conversion is skipped for local provider (native handling)."""
        caf_path = tmp_path / "voice.caf"
        caf_path.write_bytes(b"caff\x00" * 20)

        with patch("speech.transcription.transcriber._load_stt_config",
                   return_value={"provider": "local"}), \
             patch("speech.transcription.transcriber._get_provider",
                   return_value="local"), \
             patch("speech.transcription.transcriber._convert_caf_to_wav") as mock_convert, \
             patch("speech.transcription.transcriber._transcribe_local",
                   return_value={"success": True, "transcript": "hi"}):
            from speech.transcription.transcriber import transcribe_audio
            result = transcribe_audio(str(caf_path))

        assert result["success"] is True
        mock_convert.assert_not_called()

    @pytest.mark.parametrize("outcome", ["success", "provider-error"])
    def test_caf_conversion_preserves_neighbors_and_removes_owned_output(
        self, tmp_path, monkeypatch, outcome
    ):
        """Cloud CAF conversion must not clobber a sibling ``<stem>.wav`` nor
        leave its converted output behind, whether the provider succeeds or
        raises."""
        from speech.transcription import audio
        from speech.transcription import transcriber as stt

        source = tmp_path / "voice.caf"
        source.write_bytes(b"caff fixture")
        neighbor = source.with_suffix(".wav")
        neighbor.write_bytes(b"existing recording")
        outputs = []
        monkeypatch.setattr(stt, "_load_stt_config", lambda: {
            "provider": "groq", "cloud_trim_silence": False,
        })
        monkeypatch.setattr(audio, "_find_ffmpeg_binary", lambda: "ffmpeg")

        def encode(command, **_kwargs):
            output = Path(command[-1])
            outputs.append(output)
            output.write_bytes(b"converted recording")

        def transcribe(file_path, *_args):
            assert Path(file_path).read_bytes() == b"converted recording"
            if outcome == "provider-error":
                raise RuntimeError("transcription failed")
            return {"success": True, "transcript": "hello"}

        monkeypatch.setattr(audio, "_run_quiet", encode)
        monkeypatch.setattr(stt, "_dispatch_stt_provider", transcribe)
        if outcome == "provider-error":
            with pytest.raises(RuntimeError, match="transcription failed"):
                stt.transcribe_audio(str(source))
        else:
            assert stt.transcribe_audio(str(source))["success"] is True
        assert source.read_bytes() == b"caff fixture"
        assert neighbor.read_bytes() == b"existing recording"
        assert outputs and all(
            not path.exists() and not path.parent.exists() for path in outputs
        )


class TestTranscribeCredentialReadGuard:
    """transcribe_audio must refuse credential/secret stores before dispatch."""

    def test_transcribe_audio_blocks_credential_read(self, tmp_path):
        """A ``.env`` (secret-bearing) file is refused up front, so its
        plaintext is never shipped to an external STT provider — mirroring the
        read guard added to image-gen (587be5b5b) and xAI video-gen
        (104232979)."""
        from speech.transcription.transcriber import transcribe_audio
        from agent.file_safety import get_read_block_error

        env_file = tmp_path / ".env"
        env_file.write_text("OPENAI_API_KEY=sk-secret\n")

        expected = get_read_block_error(str(env_file))
        assert expected, "test setup: a .env file should be read-blocked"

        result = transcribe_audio(str(env_file))

        assert result["success"] is False
        # The error is the shared read-guard message, not an audio-validation
        # or provider error — proving the guard fired before dispatch.
        assert result["error"] == expected


@pytest.mark.platforms("posix", "windows")
@pytest.mark.parametrize("progress", [True, False])
def test_command_stt_idle_timeout_preserves_transcription_contract(tmp_path, progress):
    import shlex
    from speech.transcription.command import _transcribe_command_stt

    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"fixture audio")
    script = tmp_path / "transcribe.py"
    script.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "assert Path(sys.argv[1]).read_bytes() == b'fixture audio'\n"
        + ("for i in range(6):\n    print('progress', file=sys.stderr, flush=True)\n    time.sleep(.6)\n"
           if progress else "time.sleep(30)\n")
        + "Path(sys.argv[2]).write_text('actual transcript', encoding='utf-8')\n",
        encoding="utf-8",
    )
    args = [sys.executable, "-u", str(script)]
    command = subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)
    result = _transcribe_command_stt(str(audio), "probe", {
        "command": command + " {input_path} {output_path}", "timeout": 2,
    }, {})
    assert result["success"] is progress
    assert result["provider"] == "probe"
    if progress:
        assert result["transcript"] == "actual transcript"
    else:
        assert "STT command provider 'probe' timed out after 2s" in result["error"]


# ============================================================================
# Explicit openai selection keeps its selection-specific error (#93045)
# ============================================================================

class TestExplicitOpenaiSelectionError:
    """A managed-route outage must not be reported as generic setup guidance.

    When ``_resolve_openai_audio_client_config()`` raises its
    selection-specific ValueError (managed openai-audio gateway unavailable,
    with the ``hermes tools`` remediation for managed-Nous users), the old
    boolean probe flattened it into False — the log said "no API key" and
    the transcription result returned the all-provider install hint,
    pointing operators at unrelated setup instead of their managed route.
    """

    def _no_openai_credentials(self, monkeypatch):
        monkeypatch.delenv("VOICE_TOOLS_OPENAI_KEY", raising=False)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        monkeypatch.setattr(
            "tools.tool_backend_helpers.resolve_openai_audio_api_key",
            lambda: None,
        )
        monkeypatch.setattr(
            "tools.managed_tool_gateway.resolve_managed_tool_gateway",
            lambda vendor: None,
        )


    def test_dispatch_returns_selection_specific_error(self, monkeypatch):
        """The final transcription result carries the managed-route error and
        its hermes tools remediation instead of the all-provider install
        hint."""
        self._no_openai_credentials(monkeypatch)
        monkeypatch.setattr(
            "tools.tool_backend_helpers.managed_nous_tools_enabled", lambda: True
        )
        monkeypatch.setattr(
            "speech.transcription.transcriber._load_stt_config", dict
        )
        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch(
                 "tools.tool_backend_helpers.nous_tool_gateway_unavailable_message",
                 lambda what: f"managed route down for {what}; run `hermes tools`",
             ):
            from speech.transcription.transcriber import _dispatch_stt_provider

            result = _dispatch_stt_provider(
                "/tmp/nonexistent.wav", "none", {"provider": "openai"}
            )

        assert result["success"] is False
        assert "managed route down" in result["error"]
        assert "hermes tools" in result["error"]
        assert "No STT provider available" not in result["error"]

    def test_auto_detect_none_keeps_generic_hint(self, monkeypatch):
        """Auto-detect with no credentials at all still returns the generic
        all-provider hint — the selection-specific branch must not fire
        without an explicit provider choice."""
        self._no_openai_credentials(monkeypatch)
        monkeypatch.setattr(
            "speech.transcription.transcriber._load_stt_config", dict
        )
        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("speech.transcription.transcriber._HAS_FASTER_WHISPER", False), \
             patch(
                 "speech.transcription.transcriber._has_local_command", return_value=False
             ), \
             patch(
                 "speech.transcription.transcriber._try_lazy_install_stt",
                 return_value=False,
             ):
            from speech.transcription.transcriber import _dispatch_stt_provider

            result = _dispatch_stt_provider("/tmp/x.wav", "none", {})

        assert result["success"] is False
        assert "No STT provider available" in result["error"]

# _transcribe_openai — 5xx transcode-and-retry (#81644)
# ============================================================================


class TestTranscribeOpenaiFiveXxRetry:
    """A 5xx rejection of the audio container must reach the
    transcode-and-retry path, not propagate as a plain API error."""

    def _status_error(self, status_code: int, message: str) -> Exception:
        import httpx
        from openai import APIStatusError

        request = httpx.Request(
            "POST", "https://api.example.com/v1/audio/transcriptions"
        )
        return APIStatusError(
            message,
            response=httpx.Response(status_code, request=request),
            body={"type": "system_error"},
        )

    def test_server_error_triggers_transcode_and_retry(self, sample_wav, tmp_path):
        """The provider rejects the container with a 5xx (the gapgpt case in
        #81644): the transcode-and-retry must run and succeed."""
        converted = tmp_path / "retry.m4a"
        converted.write_bytes(b"fake audio")
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = [
            self._status_error(503, "503 system_error"),  # first attempt: 5xx
            "retried transcript",                          # retry after transcode
        ]

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client), \
             patch(
                 "speech.transcription.cloud._transcode_audio_for_stt",
                 return_value=(str(converted), None),
             ):
            from speech.transcription.transcriber import _transcribe_openai
            result = _transcribe_openai(
                sample_wav, "gpt-4o-transcribe", api_key="sk-test"
            )

        assert result["success"] is True
        assert result["transcript"] == "retried transcript"
        assert mock_client.audio.transcriptions.create.call_count == 2

    def test_server_error_without_transcode_keeps_provider_error(self, sample_wav):
        """No ffmpeg: the 5xx surfaces as the provider's own error, not a transcode message,
        and the file is not re-sent."""
        mock_client = MagicMock()
        mock_client.audio.transcriptions.create.side_effect = self._status_error(503, "503 system_error")

        with patch("speech.transcription.transcriber._HAS_OPENAI", True), \
             patch("openai.OpenAI", return_value=mock_client), \
             patch("speech.transcription.cloud._transcode_audio_for_stt",
                   return_value=(None, "ffmpeg not found")):
            from speech.transcription.transcriber import _transcribe_openai
            result = _transcribe_openai(sample_wav, "whisper-1", api_key="sk-test")

        assert result["success"] is False
        assert "503" in result["error"] and "ffmpeg" not in result["error"]
        assert mock_client.audio.transcriptions.create.call_count == 1


# ============================================================================
# stt.local.cuda_lib_dir — preload the CUDA runtime before WhisperModel
# ============================================================================
class TestLocalCudaPreload:
    """ctranslate2 dlopens libcublas.so.12 / libcudnn.so.9 by soname, so the libs must be
    loaded with RTLD_GLOBAL before the model is created when they are not on the loader path."""

    @staticmethod
    def _lib_dir(tmp_path, names=("libcublas.so.12.3.4.1", "libcudnn.so.9.1.1")):
        lib_dir = tmp_path / "cuda-libs"
        lib_dir.mkdir(exist_ok=True)
        for name in names:
            (lib_dir / name).write_text("", encoding="utf-8")
        return str(lib_dir)

    def test_preloads_configured_dir_before_model(self, tmp_path):
        """Order matters: every lib is loaded first, then WhisperModel is constructed."""
        import ctypes
        lib_dir = self._lib_dir(tmp_path)
        events = []

        def fake_cdll(path, mode=None):
            events.append(("cdll", os.path.basename(path), mode))
            return MagicMock()

        def fake_whisper(model_name, **kwargs):
            events.append(("model", kwargs.get("device"), kwargs.get("compute_type")))
            return MagicMock()

        with patch("speech.transcription.local.ctypes.CDLL", side_effect=fake_cdll), \
             patch("faster_whisper.WhisperModel", side_effect=fake_whisper), \
             patch("speech.transcription.local._should_force_faster_whisper_cpu", return_value=False):
            from speech.transcription.local import _load_local_whisper_model
            _load_local_whisper_model("base", device="cuda", compute_type="float16",
                                      cuda_lib_dir=lib_dir)

        assert [event[0] for event in events] == ["cdll", "cdll", "model"]
        assert [event[1] for event in events[:2]] == ["libcublas.so.12.3.4.1", "libcudnn.so.9.1.1"]
        assert all(event[2] == ctypes.RTLD_GLOBAL for event in events[:2])
        assert events[2] == ("model", "cuda", "float16")

    def test_broken_lib_does_not_block_the_rest(self, tmp_path):
        """One unloadable file is best-effort: keep loading, then load the model."""
        lib_dir = self._lib_dir(tmp_path)
        loaded = []

        def fake_cdll(path, mode=None):
            if path.endswith("libcublas.so.12.3.4.1"):
                raise OSError("invalid ELF header")
            loaded.append(os.path.basename(path))
            return MagicMock()

        whisper = MagicMock(return_value=MagicMock())
        with patch("speech.transcription.local.ctypes.CDLL", side_effect=fake_cdll), \
             patch("faster_whisper.WhisperModel", whisper), \
             patch("speech.transcription.local._should_force_faster_whisper_cpu", return_value=False):
            from speech.transcription.local import _load_local_whisper_model
            _load_local_whisper_model("base", device="cuda", cuda_lib_dir=lib_dir)

        assert loaded == ["libcudnn.so.9.1.1"]
        whisper.assert_called_once()

    def test_cpu_device_skips_the_preload(self, tmp_path):
        """device=cpu never touches the CUDA runtime."""
        lib_dir = self._lib_dir(tmp_path)
        with patch("speech.transcription.local.ctypes.CDLL") as cdll, \
             patch("faster_whisper.WhisperModel", return_value=MagicMock()), \
             patch("speech.transcription.local._should_force_faster_whisper_cpu", return_value=False):
            from speech.transcription.local import _load_local_whisper_model
            _load_local_whisper_model("base", device="cpu", compute_type="int8", cuda_lib_dir=lib_dir)

        cdll.assert_not_called()

    def test_empty_dir_probes_the_nvidia_wheels(self, tmp_path, monkeypatch):
        """No cuda_lib_dir: the pip nvidia-*-cu12 wheels are probed, in both layouts."""
        wheel = tmp_path / "python" / "site-packages" / "nvidia" / "cublas" / "lib"
        wheel.mkdir(parents=True)
        (wheel / "libcublas.so.12.4").write_text("", encoding="utf-8")
        prefix = tmp_path / "prefix" / "lib" / "python3.12" / "site-packages" / "nvidia" / "cudnn" / "lib"
        prefix.mkdir(parents=True)
        (prefix / "libcudnn.so.9.2").write_text("", encoding="utf-8")

        monkeypatch.setattr(os, "__file__", str(tmp_path / "python" / "os.py"))
        monkeypatch.setattr(sys, "prefix", str(tmp_path / "prefix"))

        from speech.transcription.local import _cuda_lib_candidates
        found = [os.path.basename(path) for path in _cuda_lib_candidates("")]

        assert found == ["libcublas.so.12.4", "libcudnn.so.9.2"]

    def test_fallback_warning_names_the_config_key(self, tmp_path, caplog):
        """A missing lib must tell the user where to point stt.local.cuda_lib_dir."""
        import logging
        whisper = MagicMock(side_effect=[
            RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"),
            MagicMock(),
        ])
        with patch("faster_whisper.WhisperModel", whisper), \
             patch("speech.transcription.local._should_force_faster_whisper_cpu", return_value=False), \
             caplog.at_level(logging.WARNING, logger="speech.transcription.transcriber"):
            from speech.transcription.local import _load_local_whisper_model
            _load_local_whisper_model("base", device="cuda")

        assert "falling back to CPU" in caplog.text
        assert "stt.local.cuda_lib_dir" in caplog.text
        assert whisper.call_count == 2


class TestLocalCudaLibDirFromConfig:
    """Invariant: a key written to config.yaml reaches the model load through the reader chain."""

    def test_cuda_lib_dir_in_config_reaches_model_load(self, tmp_path, monkeypatch):
        hermes_home = tmp_path / ".hermes"
        hermes_home.mkdir()
        (hermes_home / "config.yaml").write_text(
            "stt:\n"
            "  provider: local\n"
            "  local:\n"
            "    cuda_lib_dir: /opt/cuda/lib64\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        captured = {}

        def fake_load(model_name, **kwargs):
            captured.update(kwargs)
            return MagicMock()

        from speech.transcription import transcriber
        stt_config = transcriber._load_stt_config()
        assert (stt_config.get("local") or {}).get("cuda_lib_dir") == "/opt/cuda/lib64"

        with patch("speech.transcription.transcriber._load_local_whisper_model",
                   side_effect=fake_load), \
             patch("speech.transcription.transcriber._local_model", None), \
             patch("speech.transcription.transcriber._local_model_name", None):
            transcriber._get_or_load_local_model("base", stt_config["local"])

        assert captured["cuda_lib_dir"] == "/opt/cuda/lib64"
