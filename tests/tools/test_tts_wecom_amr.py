"""Tests for AMR voice-bubble delivery on AMR-only platforms (WeCom).

Root cause (labs-plugins#146, hermes-agent#78595): WeCom renders voice bubbles
only for ``audio/amr``, but auto-TTS emits MP3 (Edge et al.) and the Opus
routing in ``_finalize_voice_delivery`` only converts when the platform wants
Ogg/Opus -- so WeCom voice always degraded to a file attachment. Platforms now
declare an ``amr_voice`` trait; auto-TTS converts to AMR-NB for them and
passes real AMR (``#!AMR`` magic) through untouched; a renamed MP3/WAV in an ``.amr``
name is transcoded in place.
"""

import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from tools import tts_tool


@pytest.fixture()
def mp3_file(tmp_path):
    p = tmp_path / "speech.mp3"
    p.write_bytes(b"mp3")
    return str(p)


def _fake_amr_convert(target: Path):
    def convert(path: str) -> str:
        target.write_bytes(b"amr")
        return str(target)
    return convert


def test_builtin_converts_mp3_for_amr_platform(mp3_file, tmp_path, monkeypatch):
    amr = tmp_path / "speech.amr"
    convert = Mock(side_effect=_fake_amr_convert(amr))
    monkeypatch.setattr(tts_tool, "_convert_to_amr", convert)

    path, voice = tts_tool._finalize_voice_delivery(
        mp3_file, "edge", None, want_opus=False, want_amr=True)

    assert path == str(amr)
    assert voice is True
    convert.assert_called_once_with(mp3_file)


def test_builtin_amr_conversion_failure_degrades_to_document(mp3_file, monkeypatch):
    monkeypatch.setattr(tts_tool, "_convert_to_amr", lambda p: None)

    path, voice = tts_tool._finalize_voice_delivery(
        mp3_file, "edge", None, want_opus=False, want_amr=True)

    assert path == mp3_file
    assert voice is False


def test_existing_amr_passes_through_without_conversion(tmp_path, monkeypatch):
    amr = tmp_path / "speech.amr"
    amr.write_bytes(b"#!AMR\n...real amr payload...")
    convert = Mock()
    monkeypatch.setattr(tts_tool, "_convert_to_amr", convert)
    config = {"voice_compatible": True}

    path, voice = tts_tool._finalize_voice_delivery(
        str(amr), "edge-amr", config, want_opus=False, want_amr=True)

    assert path == str(amr)
    assert voice is True
    convert.assert_not_called()


def test_command_provider_opt_in_required_for_amr(mp3_file, monkeypatch):
    fd, name = tempfile.mkstemp(suffix=".amr")
    os.close(fd)
    convert = Mock(side_effect=_fake_amr_convert(Path(name)))
    monkeypatch.setattr(tts_tool, "_convert_to_amr", convert)
    config = {"voice_compatible": False}

    path, voice = tts_tool._finalize_voice_delivery(
        mp3_file, "edge-amr", config, want_opus=False, want_amr=True)

    assert path == mp3_file
    assert voice is False
    convert.assert_not_called()


def test_no_amr_branch_without_trait(mp3_file, monkeypatch):
    convert = Mock()
    monkeypatch.setattr(tts_tool, "_convert_to_amr", convert)

    path, voice = tts_tool._finalize_voice_delivery(
        mp3_file, "edge", None, want_opus=False, want_amr=False)

    assert path == mp3_file
    assert voice is False
    convert.assert_not_called()


def test_wants_amr_voice_reads_registry_trait(monkeypatch):
    import gateway.platform_registry as registry
    monkeypatch.setattr(registry, "registered_trait",
                        lambda platform, name, default=None:
                            (platform == "wecom") if name == "amr_voice" else default)
    assert tts_tool.wants_amr_voice("wecom") is True
    assert tts_tool.wants_amr_voice("telegram") is False


def test_concat_amr_chunks_reencodes_to_amr(tmp_path):
    """Live ffmpeg: two AMR-NB chunks combine into one decodable AMR file (not Opus-in-.amr).

    Regression guard: the voice_compatible concat branch used to force libopus, producing an
    invalid payload in the .amr container for multi-chunk (long) speech."""
    import shutil as _shutil
    import subprocess as _sp
    ffmpeg = _shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not available")
    encoders = _sp.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True,
                       check=False).stdout.decode()
    if "libopencore_amrnb" not in encoders:
        pytest.skip("ffmpeg lacks libopencore_amrnb")
    from speech.synthesis.delivery import _concat_audio_files
    paths = []
    for i, freq in enumerate((300, 400), 1):
        p = tmp_path / f"chunk{i}.amr"
        _sp.run([ffmpeg, "-y", "-loglevel", "error", "-f", "lavfi", "-i",
                 f"sine=frequency={freq}:duration=1", "-ar", "8000", "-ac", "1",
                 "-acodec", "libopencore_amrnb", "-b:a", "12.2k", str(p)], check=True)
        paths.append(str(p))
    out = tmp_path / "combined.amr"
    combined = _concat_audio_files(paths, str(out), voice_compatible=True)
    assert combined == str(out)
    verify = _sp.run([ffmpeg, "-v", "error", "-i", str(out), "-f", "null", "-"],
                     capture_output=True, check=False)
    assert verify.returncode == 0, verify.stderr.decode()[:300]


def test_renamed_mp3_in_amr_name_gets_repaired(tmp_path, monkeypatch):
    """A provider writing MP3 bytes under an ``.amr`` name is NOT passed through: passthrough
    requires the ``#!AMR`` magic, so the file goes through the transcode (in-place repair)."""
    amr = tmp_path / "speech.amr"
    amr.write_bytes(b"ID3 mp3 bytes under an amr name")
    convert = Mock(side_effect=_fake_amr_convert(amr))
    monkeypatch.setattr(tts_tool, "_convert_to_amr", convert)
    config = {"voice_compatible": True}

    path, voice = tts_tool._finalize_voice_delivery(
        str(amr), "edge-amr", config, want_opus=False, want_amr=True)

    assert path == str(amr)
    assert voice is True
    convert.assert_called_once_with(str(amr))


def test_auto_tts_synthesize_rebinds_only_platform(monkeypatch, tmp_path):
    """base_auto_tts._synthesize runs after _clear_session_env: it must re-bind the platform
    var (#78595 Bug C) WITHOUT wiping the profile scope's other session bindings (#145151)."""
    from gateway.session_context import clear_session_vars, get_session_env, set_session_vars

    out = tmp_path / "out.amr"
    out.write_bytes(b"#!AMR\n")
    seen = {}

    def fake_tts(*, text, output_path):
        seen["platform"] = get_session_env("HERMES_SESSION_PLATFORM")
        return json.dumps({"success": True, "file_path": output_path, "file_paths": [output_path]})

    monkeypatch.setattr("tools.tts_tool.text_to_speech_tool", fake_tts)
    set_session_vars(platform="", chat_id="chat123")
    try:
        from gateway.platforms import base_auto_tts
        adapter = SimpleNamespace(platform=SimpleNamespace(value="wecom"), name="wecom-test")
        paths, error = base_auto_tts._synthesize(adapter, "hi", str(out))
        assert error is None
        assert paths == [str(out)]
        assert seen["platform"] == "wecom"
        assert get_session_env("HERMES_SESSION_CHAT_ID") == "chat123"
    finally:
        clear_session_vars([])
