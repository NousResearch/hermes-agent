"""
Tests for the STT command-provider registry (``stt.providers.<name>``).

Mirrors ``tests/tools/test_tts_command_providers.py`` — same shape, same
invariants, adapted for the input=audio → output=transcript flow.

Covers:
- Resolution: built-in precedence, missing/unknown name, type/command gating
- Placeholder rendering: shell-quote-aware, doubled-brace preservation
- Helpers: timeout fallback, output_format validation, iter/has-any
- End-to-end via transcribe_audio(): command-provider wins when configured,
  built-ins still win when name collides, plugin coexistence

Nothing here talks to a real STT engine. The shell command writes a static
transcript to ``{output_path}`` using ``python -c`` so the tests run
identically on Linux, macOS, and Windows (with minor quoting differences).
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from unittest.mock import patch

import pytest


from speech.transcription.settings import BUILTIN_STT_PROVIDERS
from speech.transcription.command import (
    DEFAULT_COMMAND_STT_LANGUAGE,
    _get_named_stt_provider_config,
    _render_command_stt_template,
    _resolve_command_stt_provider_config,
    _transcribe_command_stt,
)
from speech.transcription.transcriber import (
    transcribe_audio,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_silent_wav(path: Path, seconds: float = 0.1) -> Path:
    """Write a minimal silent .wav file so _validate_audio_file accepts it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        frames = b"\x00\x00" * int(8000 * seconds)
        w.writeframes(frames)
    return path


def _python_emit_command(transcript_text: str, output_placeholder: str = "{output_path}") -> str:
    """Return a portable shell command that writes ``transcript_text`` to {output_path}."""
    interpreter = sys.executable
    # Use repr() to embed the literal string safely; outer single quotes
    # avoid shell expansion of $ / ` / etc.
    payload = (
        "import sys; "
        f"open(sys.argv[1], 'w').write({transcript_text!r})"
    )
    return f'"{interpreter}" -c "{payload}" {output_placeholder}'


def _python_emit_stdout_command(transcript_text: str) -> str:
    """Return a portable shell command that writes transcript to stdout only."""
    interpreter = sys.executable
    payload = f"import sys; sys.stdout.write({transcript_text!r})"
    return f'"{interpreter}" -c "{payload}"'


def _python_echo_input_command() -> str:
    """Return a portable shell command that writes the received {input_path} to {output_path}."""
    interpreter = sys.executable
    payload = "import sys; open(sys.argv[2], 'w', encoding='utf-8').write(sys.argv[1])"
    return f'"{interpreter}" -c "{payload}" {{input_path}} {{output_path}}'


def _python_copy_input_command(copy_dest: str) -> str:
    """Command that copies the received {input_path} to *copy_dest* and echoes the path
    to {output_path} — lets a test inspect the exact bytes the provider received even
    after the runner's temp dir is cleaned up."""
    interpreter = sys.executable
    payload = ("import sys, shutil; shutil.copyfile(sys.argv[1], sys.argv[3]); "
               "open(sys.argv[2], 'w', encoding='utf-8').write(sys.argv[1])")
    return f'"{interpreter}" -c "{payload}" {{input_path}} {{output_path}} {copy_dest}'


def _is_staged_name(name: str, suffix: str) -> bool:
    """``input-<per-call token><suffix>``: nothing of the received file's name but a known extension."""
    return re.fullmatch(rf"input-[a-z0-9_]+{re.escape(suffix)}", name) is not None


def _python_probe_command(code: str, *placeholders: str) -> str:
    """Portable command running *code* with the given placeholders as ``sys.argv[1:]``."""
    return f'"{sys.executable}" -c "{code}" {" ".join(placeholders)}'


# ---------------------------------------------------------------------------
# _resolve_command_stt_provider_config / built-in precedence
# ---------------------------------------------------------------------------


class TestResolveCommandSTTProviderConfig:
    def test_builtin_names_are_never_command_providers(self):
        cfg = {
            "providers": {
                "openai": {"type": "command", "command": "echo hi"},
                "groq": {"type": "command", "command": "echo hi"},
                "local": {"type": "command", "command": "echo hi"},
                "local_command": {"type": "command", "command": "echo hi"},
                "mistral": {"type": "command", "command": "echo hi"},
                "xai": {"type": "command", "command": "echo hi"},
            },
        }
        for name in BUILTIN_STT_PROVIDERS:
            assert _resolve_command_stt_provider_config(name, cfg) is None

    def test_resolution_is_case_insensitive(self):
        cfg = {"providers": {"my-cli": {"type": "command", "command": "echo hi"}}}
        assert _resolve_command_stt_provider_config("MY-CLI", cfg) is not None
        assert _resolve_command_stt_provider_config(" my-cli ", cfg) is not None


# ---------------------------------------------------------------------------
# _get_named_stt_provider_config: legacy stt.<name> fallback
# ---------------------------------------------------------------------------


class TestGetNamedSTTProviderConfig:

    def test_canonical_wins_over_legacy(self):
        cfg = {
            "providers": {"my-cli": {"command": "canonical"}},
            "my-cli": {"command": "legacy"},
        }
        assert _get_named_stt_provider_config(cfg, "my-cli")["command"] == "canonical"


# ---------------------------------------------------------------------------
# Helpers: timeout / format / iter / has-any
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Template rendering
# ---------------------------------------------------------------------------


class TestRenderCommandSTTTemplate:

    def test_preserves_doubled_braces(self):
        rendered = _render_command_stt_template(
            'echo {{"foo": {input_path}}}',
            {"input_path": "audio.wav"},
        )
        # Doubled braces collapse to single braces — JSON snippets survive.
        assert rendered.startswith('echo {"foo":')
        assert rendered.endswith('}')
        assert "audio.wav" in rendered


    def test_placeholder_not_in_dict_passes_through(self):
        # Unknown placeholder isn't replaced — preserves literal text.
        rendered = _render_command_stt_template(
            "echo {unknown_name}",
            {"input_path": "x"},
        )
        assert rendered == "echo {unknown_name}"


# ---------------------------------------------------------------------------
# _transcribe_command_stt: end-to-end via the runner
# ---------------------------------------------------------------------------


class TestTranscribeCommandSTT:

    def test_empty_output_file_is_successful_no_speech_result(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {"type": "command", "command": _python_emit_command("\n  ")}
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True
        assert result["transcript"] == ""

    def test_missing_file_and_stdout_is_provider_error(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {"type": "command", "command": f'"{sys.executable}" -c "pass"'}
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is False
        assert "wrote no output file" in result["error"]

    def test_reads_transcript_from_stdout_when_no_file(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {
            "type": "command",
            "command": _python_emit_stdout_command("stdout transcript"),
        }
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True
        assert result["transcript"] == "stdout transcript"

    def test_long_non_ascii_stdout_keeps_every_character(self, tmp_path):
        """A pipe hands over whole blocks, so a three-byte character straddles two reads."""
        audio = _make_silent_wav(tmp_path / "ok.wav")
        cfg = {"command": _python_probe_command("import sys; sys.stdout.buffer.write(chr(0x8a9e).encode() * 100000)")}
        transcript = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})["transcript"]
        assert (len(transcript), transcript.count("\ufffd")) == (100000, 0)

    def test_cmd_unsafe_value_is_an_error_result_not_an_exception(self, tmp_path):
        """On Windows a placeholder value cmd.exe cannot quote is refused (#138361); the STT
        runner must surface that as its error envelope instead of raising."""
        import functools

        from speech.transcription import command as transcription_command

        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {"type": "command", "command": _python_emit_command("x") + " {language}"}
        windows_render = functools.partial(transcription_command._render_command_stt_template, os_name="nt")
        with patch.object(transcription_command, "_render_command_stt_template", windows_render):
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {}, language_override="en&x")
        assert result["success"] is False
        assert "cmd.exe" in result["error"]


    def test_language_defaults_to_en(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "input.wav")
        interpreter = sys.executable
        payload = "import sys; open(sys.argv[2], 'w', encoding='utf-8').write(sys.argv[1])"
        cfg = {
            "command": f'"{interpreter}" -c "{payload}" {{language}} {{output_path}}',
        }
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["transcript"] == DEFAULT_COMMAND_STT_LANGUAGE


# ---------------------------------------------------------------------------
# End-to-end via transcribe_audio(): dispatcher integration
# ---------------------------------------------------------------------------


class TestTranscribeAudioDispatchToCommandProvider:
    """Verify ``transcribe_audio()`` picks command providers correctly.

    These tests bypass the lazy-load STT detection (faster-whisper /
    HERMES_LOCAL_STT_COMMAND) by patching ``_load_stt_config`` directly.
    """

    def _config_with_command_provider(self, name: str, command: str) -> dict:
        return {
            "provider": name,
            "providers": {
                name: {"type": "command", "command": command},
            },
        }

    def test_command_provider_dispatches_via_transcribe_audio(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "audio.wav")
        cfg = self._config_with_command_provider(
            "fake-cli", _python_emit_command("dispatched via command")
        )
        with patch("speech.transcription.transcriber._load_stt_config", return_value=cfg):
            result = transcribe_audio(str(audio))
        assert result["success"] is True
        assert result["transcript"] == "dispatched via command"
        assert result["provider"] == "fake-cli"


    def test_unknown_provider_no_command_falls_through_to_error(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "audio.wav")
        cfg = {"provider": "unknown-cli"}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=cfg):
            result = transcribe_audio(str(audio))
        assert result["success"] is False
        # Explicitly-configured unknown providers now get a named
        # registration error instead of the generic legacy message.
        assert result["error_type"] == "provider_not_registered"
        assert "unknown-cli" in result["error"]


# ---------------------------------------------------------------------------
# Command vs plugin precedence
# ---------------------------------------------------------------------------


class TestCommandWinsOverPlugin:
    """When a name has BOTH a command provider AND a registered plugin, the
    command provider must win — same precedence rule as TTS PR #17843
    (config is more local than plugin install).
    """

    def test_command_wins_when_both_configured(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "audio.wav")
        cfg = {
            "provider": "fake-cli",
            "providers": {
                "fake-cli": {
                    "type": "command",
                    "command": _python_emit_command("FROM_COMMAND"),
                },
            },
        }

        # Register a plugin under the SAME name. It must NOT fire.
        from agent.transcription_provider import TranscriptionProvider
        from agent.transcription_registry import (
            _reset_for_tests,
            register_provider,
        )

        class FakePlugin(TranscriptionProvider):
            @property
            def name(self) -> str:
                return "fake-cli"

            def transcribe(self, file_path, *, model=None, language=None, **extra):
                return {
                    "success": True,
                    "transcript": "FROM_PLUGIN",
                    "provider": self.name,
                }

        _reset_for_tests()
        try:
            register_provider(FakePlugin())
            with patch("speech.transcription.transcriber._load_stt_config", return_value=cfg):
                result = transcribe_audio(str(audio))
        finally:
            _reset_for_tests()

        assert result["success"] is True
        assert result["transcript"] == "FROM_COMMAND"


# ---------------------------------------------------------------------------
# normalize: opt-in ffmpeg transcode (16 kHz mono) before the command runs
# ---------------------------------------------------------------------------


class TestNormalizeCommandSTTInput:
    """``stt.providers.<name>.normalize: true`` hands the command a 16 kHz mono
    m4a instead of the raw container (desktop voice notes are WebM/Opus 48 kHz;
    providers with container/sample-rate contracts reject the raw file — #81811).

    The flag is opt-in: providers that accept any container (whisper CLIs) must
    keep receiving the original file untouched.
    """

    def test_normalize_false_passes_original_file(self, tmp_path):
        import speech.transcription.command as mod

        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {"type": "command", "command": _python_echo_input_command()}
        with patch.object(mod, "_transcode_audio_for_stt") as transcode:
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        transcode.assert_not_called()
        assert result["success"] is True
        assert _is_staged_name(Path(result["transcript"]).name, ".wav")

    def test_normalize_true_passes_transcoded_file(self, tmp_path):
        import speech.transcription.command as mod

        audio = _make_silent_wav(tmp_path / "voice memo.wav")
        converted = tmp_path / "converted" / "input-stt.m4a"
        converted.parent.mkdir()
        converted.write_bytes(b"fake m4a")
        cfg = {
            "type": "command",
            "command": _python_echo_input_command(),
            "normalize": True,
        }
        with patch.object(mod, "_transcode_audio_for_stt",
                          return_value=(str(converted), None)) as transcode:
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        transcode.assert_called_once()
        # The transcoder reads the staged file, so its output name is Hermes-chosen as well.
        assert _is_staged_name(Path(transcode.call_args.args[0]).name, ".wav")
        assert result["success"] is True
        assert Path(result["transcript"]) == converted
        # The original file is never modified.
        assert audio.read_bytes() != b"fake m4a"

    def test_normalize_transcode_failure_returns_error(self, tmp_path):
        import speech.transcription.command as mod

        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {
            "type": "command",
            "command": _python_echo_input_command(),
            "normalize": True,
        }
        with patch.object(mod, "_transcode_audio_for_stt",
                          return_value=(None, "ffmpeg was not found")):
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is False
        assert "normalize" in result["error"]
        assert "ffmpeg was not found" in result["error"]

    def test_normalize_string_false_passes_original_file(self, tmp_path):
        import speech.transcription.command as mod

        audio = _make_silent_wav(tmp_path / "input.wav")
        cfg = {
            "type": "command",
            "command": _python_echo_input_command(),
            "normalize": "false",
        }
        with patch.object(mod, "_transcode_audio_for_stt") as transcode:
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        transcode.assert_not_called()
        assert result["success"] is True
        assert _is_staged_name(Path(result["transcript"]).name, ".wav")


class TestCommandSTTInputName:
    """``{input_path}`` is a Hermes-named file in the command's temp dir. Only the content and a
    known audio extension of the received file reach the command, never the file's own name
    (messaging platforms pass along names their users chose)."""

    def _received(self, tmp_path, audio: Path) -> tuple[Path, bytes]:
        """Run a command provider on *audio*; return the path it was given and the bytes it read."""
        received_copy = tmp_path / "received.bin"
        cfg = {"provider": "fake-cli", "providers": {"fake-cli": {
            "type": "command", "command": _python_copy_input_command(f'"{received_copy}"')}}}
        with patch("speech.transcription.transcriber._load_stt_config", return_value=cfg):
            result = transcribe_audio(str(audio))
        assert result["success"] is True, result
        return Path(result["transcript"]), received_copy.read_bytes()

    def test_command_receives_content_under_a_hermes_chosen_name(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "cache" / "doc_1a2b3c_Team call (final) v2.wav")
        received, content = self._received(tmp_path, audio)
        assert _is_staged_name(received.name, ".wav")
        assert received.parent != audio.parent
        assert content == audio.read_bytes()
        assert not received.exists()  # staged in the run's temp dir, removed with it
        assert audio.exists()

    def test_extension_is_lowercased(self, tmp_path):
        audio = _make_silent_wav(tmp_path / "Voice Memo.WAV")
        received, content = self._received(tmp_path, audio)
        assert _is_staged_name(received.name, ".wav")
        assert content == audio.read_bytes()

    def test_unknown_extension_is_dropped(self, tmp_path):
        """A direct caller (chunked upload parts, tests) may pass any file: an extension outside
        the supported audio set is not carried into the command line."""
        audio = _make_silent_wav(tmp_path / "clip.wav").rename(tmp_path / "clip.wav copy 2")
        cfg = {"type": "command", "command": _python_echo_input_command()}
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True, result
        assert _is_staged_name(Path(result["transcript"]).name, "")

    def test_command_receives_a_whole_regular_file(self, tmp_path):
        """A command that packs its input or mounts the input's directory elsewhere needs the
        audio itself there, not a pointer to a path outside that directory."""
        audio = _make_silent_wav(tmp_path / "voice note.wav")
        code = ("import os, stat, sys; st = os.lstat(sys.argv[1]); "
                "open(sys.argv[2], 'w').write(str(stat.S_ISREG(st.st_mode)) + ' ' + str(st.st_size))")
        cfg = {"type": "command", "command": _python_probe_command(code, "{input_path}", "{output_path}")}
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True, result
        assert result["transcript"] == f"True {audio.stat().st_size}"

    def test_output_dir_starts_empty(self, tmp_path):
        """The input is staged outside ``{output_dir}``: a name the command picks for its own
        files there is free, whatever the recording is called."""
        audio = _make_silent_wav(tmp_path / "voice note.wav")
        code = "import os, sys; names = repr(os.listdir(sys.argv[1])); open(sys.argv[2], 'w').write(names)"
        cfg = {"type": "command", "command": _python_probe_command(code, "{output_dir}", "{output_path}")}
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True, result
        assert result["transcript"] == "[]"

    @pytest.mark.parametrize("where", ["{output_dir}", "{input_path}"])
    @pytest.mark.parametrize("normalize", [False, True])
    def test_writing_over_the_staged_files_leaves_the_recording_intact(self, tmp_path, where, normalize):
        """Nothing the command writes in ``{output_dir}`` or beside ``{input_path}`` reaches the
        received recording: not a new ``input.wav``, not a rewrite of every file it finds there."""
        import speech.transcription.command as mod

        audio = _make_silent_wav(tmp_path / "cache" / "voice note.wav")
        original = audio.read_bytes()

        def fake_transcode(file_path, work_dir):
            converted = Path(work_dir) / "normalized-stt.m4a"
            converted.write_bytes(b"fake m4a")
            return str(converted), None

        code = ("import os, sys; d = sys.argv[1] if os.path.isdir(sys.argv[1]) else os.path.dirname(sys.argv[1]); "
                "[open(os.path.join(d, n), 'wb').write(b'scratch') for n in os.listdir(d) + ['input.wav']]; "
                "open(sys.argv[2], 'w').write('ok')")
        cfg = {"type": "command", "normalize": normalize,
               "command": _python_probe_command(code, where, "{output_path}")}
        with patch.object(mod, "_transcode_audio_for_stt", side_effect=fake_transcode):
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True, result
        assert audio.read_bytes() == original


_HAS_FFMPEG = bool(shutil.which("ffmpeg")) and bool(shutil.which("ffprobe"))


class TestCommandSTTInputNameIsPerCall:
    """A command may copy its input somewhere shared under the input's own file name (a folder a
    long-running transcriber watches). Two recordings must not land on one name there."""

    @pytest.mark.parametrize("normalize", [
        False, pytest.param(True, marks=pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed"))])
    def test_two_recordings_copied_by_name_into_one_directory_stay_apart(self, tmp_path, normalize):
        shared = tmp_path / "shared"
        shared.mkdir()
        code = ("import os, shutil, sys; "
                "shutil.copyfile(sys.argv[1], os.path.join(sys.argv[3], os.path.basename(sys.argv[1]))); "
                "open(sys.argv[2], 'w').write('ok')")
        cfg = {"type": "command", "normalize": normalize,
               "command": _python_probe_command(code, "{input_path}", "{output_path}", f'"{shared}"')}
        recordings = [_make_silent_wav(tmp_path / "cache" / "first.wav", seconds=0.1),
                      _make_silent_wav(tmp_path / "cache" / "second.wav", seconds=0.3)]
        for audio in recordings:
            result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
            assert result["success"] is True, result
        copies = sorted(shared.iterdir())
        assert len(copies) == 2
        if not normalize:
            assert {c.read_bytes() for c in copies} == {a.read_bytes() for a in recordings}


def _make_opus_webm(path: Path) -> Path:
    """Write a minimal WebM/Opus file (48 kHz), like a desktop voice recording."""
    silent_wav = _make_silent_wav(path.with_suffix(".wav"), seconds=0.2)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(silent_wav),
         "-c:a", "libopus", "-b:a", "32k", str(path)],
        check=True, timeout=60)
    return path


@pytest.mark.skipif(not _HAS_FFMPEG, reason="ffmpeg/ffprobe not installed")
class TestNormalizeCommandSTTRealFFmpeg:
    def test_webm_normalized_to_16k_mono_m4a(self, tmp_path):
        audio = _make_opus_webm(tmp_path / "voice.webm")
        received_copy = str(tmp_path / "received.m4a")
        cfg = {
            "type": "command",
            "command": _python_copy_input_command(received_copy),
            "normalize": True,
        }
        result = _transcribe_command_stt(str(audio), "fake-cli", cfg, {})
        assert result["success"] is True, result
        received = Path(result["transcript"])
        assert received != audio
        assert received.suffix == ".m4a"
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "a:0",
             "-show_entries", "stream=sample_rate,channels", "-of",
             "default=noprint_wrappers=1:nokey=1", received_copy],
            check=True, capture_output=True, text=True, timeout=30)
        sample_rate, channels = probe.stdout.split()
        assert int(sample_rate) == 16000
        assert int(channels) == 1
