"""ffmpeg and ffprobe, as the audio and video paths really start them, get no Hermes credentials.

Each row runs one production entry point against stand-in ``ffmpeg``/``ffprobe`` programs first on
PATH; the stand-ins write down the environment they were started with.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

from tests.gateway.conftest import _ensure_discord_mock
from tests.tools._child_env_fixtures import child_env as child_env  # noqa: PLC0414 -- pytest fixture import

_ensure_discord_mock()

pytestmark = pytest.mark.platforms("posix")  # the stand-in tools are shebang scripts

_WITHHELD = ("TELEGRAM_BOT_TOKEN", "GATEWAY_RELAY_SECRET", "OPENAI_API_KEY")
_KEPT = ("PATH", "MEDIA_TOOL_SETTING")

_STAND_IN = """#!{python}
import json, os, sys
with open({seen!r}, "a", encoding="utf-8") as fh:
    fh.write(json.dumps({{n: os.environ.get(n) for n in {names!r}}}) + "\\n")
if os.path.basename(sys.argv[0]) == "ffprobe":
    print("{{}}" if "json" in sys.argv else "3.0")
elif sys.argv[-1] in ("-", "pipe:1"):
    sys.stdout.buffer.write(b"\\x00\\x01" * 64)
else:
    with open(sys.argv[-1], "wb") as out:
        out.write(b"stand-in audio")
"""


@pytest.fixture
def media_tools(child_env, monkeypatch):
    """Stand-in ffmpeg/ffprobe first on PATH; returns the file that lists each start's environment."""
    seen = child_env / "seen.jsonl"
    bin_dir = child_env / "bin"
    bin_dir.mkdir()
    for tool in ("ffmpeg", "ffprobe"):
        script = bin_dir / tool
        script.write_text(_STAND_IN.format(python=sys.executable, seen=str(seen), names=[*_WITHHELD, *_KEPT]),
                          encoding="utf-8")
        script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("MEDIA_TOOL_SETTING", "kept")
    for name in _WITHHELD:
        monkeypatch.setenv(name, f"fake-{name.lower()}")
    # The shared lookup prefers Homebrew/local prefixes over PATH; a real ffmpeg there would run instead.
    from speech.transcription import audio
    monkeypatch.setattr(audio, "COMMON_LOCAL_BIN_DIRS", ())
    return seen


def _clip(root: Path, name: str = "clip.mp3") -> str:
    path = root / name
    path.write_bytes(b"not really audio")
    return str(path)


def _gateway_voice_transcode(root):
    from gateway.platforms.base import transcode_to_ogg_opus
    assert transcode_to_ogg_opus(_clip(root), output_path=str(root / "voice.ogg"))


def _gateway_duration_probe(root):
    from gateway.run import _probe_audio_duration
    assert asyncio.run(_probe_audio_duration(_clip(root)))


def _tts_container_convert(root):
    from speech.synthesis.delivery import _write_wav_bytes_as
    _write_wav_bytes_as(b"RIFF0000WAVE", str(root / "reply.mp3"))


def _stt_transcode(root):
    from speech.transcription.audio import _transcode_audio_for_stt
    assert _transcode_audio_for_stt(_clip(root, "note.oga"), str(root))[0]


def _voice_output_device_decode(root):
    from unittest.mock import patch

    from speech.voice import mode
    with patch.object(mode, "_play_wav_via_sounddevice", return_value=True):
        assert mode._play_decoded_on_output_device(_clip(root))


def _telegram_duration(root):
    from plugins.platforms.telegram.telegram_audio_meta import _probe_voice_duration_seconds
    assert _probe_voice_duration_seconds(_clip(root)) == 3


def _telegram_player_fields(root):
    from plugins.platforms.telegram.telegram_audio_meta import audio_player_fields
    audio_player_fields(_clip(root))


def _telegram_thumbnail(root):
    from plugins.platforms.telegram.telegram_audio_meta import fit_thumbnail_jpeg
    assert fit_thumbnail_jpeg(_clip(root, "clip.mp4"))


def _telegram_video_geometry(root):
    from plugins.platforms.telegram.telegram_audio_meta import _probe_video_geometry
    _probe_video_geometry(_clip(root, "clip.mp4"))


def _discord_duration(root):
    from plugins.platforms.discord.adapter import DiscordAdapter
    assert DiscordAdapter.__new__(DiscordAdapter)._probe_audio_duration_seconds(_clip(root)) == 3.0


def _discord_utterance_to_wav(root):
    from plugins.platforms.discord.voice.receiver import VoiceReceiver
    VoiceReceiver.pcm_to_wav(b"\x00\x00" * 480, str(root / "utterance.wav"))


def _discord_mixer_decode(root):
    from plugins.platforms.discord.voice_mixer import decode_to_pcm
    assert decode_to_pcm(_clip(root))


def _matrix_voice_metadata(root):
    from plugins.platforms.matrix.adapter import _matrix_voice_metadata_for_file
    assert _matrix_voice_metadata_for_file(Path(_clip(root, "voice.ogg")))["duration"] == 3000


def _signal_voice_note_remux(root):
    from plugins.platforms.signal.adapter import _remux_aac_to_m4a
    assert _remux_aac_to_m4a(b"\xff\xf1 raw aac")


_SITES = (
    _gateway_voice_transcode, _gateway_duration_probe, _tts_container_convert, _stt_transcode,
    _voice_output_device_decode, _telegram_duration, _telegram_player_fields, _telegram_thumbnail,
    _telegram_video_geometry, _discord_duration, _discord_utterance_to_wav, _discord_mixer_decode,
    _matrix_voice_metadata, _signal_voice_note_remux,
)


@pytest.mark.parametrize("site", _SITES, ids=lambda site: site.__name__.lstrip("_"))
def test_media_tool_starts_without_hermes_credentials(media_tools, child_env, site):
    site(child_env)

    starts = [json.loads(line) for line in media_tools.read_text(encoding="utf-8").splitlines()]
    assert starts, "the media tool was never started"
    for env in starts:
        assert {name: env[name] for name in _WITHHELD} == dict.fromkeys(_WITHHELD)
        assert env["MEDIA_TOOL_SETTING"] == "kept" and env["PATH"]


@pytest.mark.parametrize("failure", [RuntimeError("broken plugin manifest"), SystemExit("config backend down")],
                         ids=["error", "exit"])
def test_media_tool_is_not_started_when_its_environment_cannot_be_built(media_tools, child_env, monkeypatch, failure):
    """No environment means no tool, as if it were not installed; never the full environment instead."""
    from terminal_backends import local

    def refuse(**_kwargs):
        raise failure

    monkeypatch.setattr(local, "hermes_subprocess_env", refuse)
    from gateway.platforms.base import transcode_to_ogg_opus
    from plugins.platforms.discord.voice_mixer import decode_to_pcm
    from plugins.platforms.telegram.telegram_audio_meta import fit_thumbnail_jpeg
    from speech.transcription.audio import _transcode_audio_for_stt
    from speech.voice import mode

    assert transcode_to_ogg_opus(_clip(child_env), output_path=str(child_env / "voice.ogg")) is None
    assert decode_to_pcm(_clip(child_env)) is None
    assert fit_thumbnail_jpeg(_clip(child_env, "clip.mp4")) is None
    assert _transcode_audio_for_stt(_clip(child_env, "note.oga"), str(child_env))[0] is None
    assert mode._play_decoded_on_output_device(_clip(child_env)) is False
    assert not media_tools.exists()
