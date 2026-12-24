"""Voice notes end cleanly: trailing hiss trimmed, last 80 ms faded, 0.5 s of silence appended.

TTS engines often stop mid-waveform at full level (a click and a clipped last syllable), and some
players drop the final few hundred ms of an Opus stream. ``transcode_to_ogg_opus`` adds the ending
by default; intermediate encodes opt out with ``pad_tail=False``.
"""
import shutil
import subprocess
from array import array
from unittest.mock import patch

import pytest

from gateway.platforms.base import transcode_to_ogg_opus
from speech.synthesis.delivery import VOICE_TAIL_FILTER

_RATE = 16000


def _ffmpeg_or_skip() -> str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        pytest.skip("ffmpeg not installed")
    probe = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], capture_output=True, check=False)
    if probe.returncode != 0 or b"libopus" not in probe.stdout:
        pytest.skip("ffmpeg on PATH has no libopus encoder")
    return ffmpeg


def _synth(ffmpeg: str, out, lavfi: str) -> str:
    subprocess.run([ffmpeg, "-v", "error", "-y", "-f", "lavfi", "-i", lavfi, "-ac", "1", str(out)],
                   check=True, capture_output=True)
    return str(out)


def _pcm(ffmpeg: str, path: str) -> array:
    raw = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-f", "s16le", "-ac", "1", "-ar", str(_RATE), "-"],
                         check=True, capture_output=True).stdout
    samples = array("h")
    samples.frombytes(raw[: len(raw) // 2 * 2])
    return samples


def _seconds(samples: array) -> float:
    return len(samples) / _RATE


def _peak_db(samples) -> float:
    import math
    peak = max((abs(s) for s in samples), default=0)
    return -120.0 if peak == 0 else 20 * math.log10(peak / 32768)


def test_default_transcode_fades_and_pads_the_ending(tmp_path):
    """A tone that stops at full level gets ~0.5 s of real silence after it."""
    ffmpeg = _ffmpeg_or_skip()
    src = _synth(ffmpeg, tmp_path / "tone.wav", "sine=frequency=440:duration=1:sample_rate=48000")

    out = transcode_to_ogg_opus(src, output_path=str(tmp_path / "voice.ogg"))

    samples = _pcm(ffmpeg, out)
    assert _seconds(samples) >= 1.45
    assert _peak_db(samples[-int(0.3 * _RATE):]) < -50


def test_pad_tail_false_keeps_the_original_length(tmp_path):
    ffmpeg = _ffmpeg_or_skip()
    src = _synth(ffmpeg, tmp_path / "tone.wav", "sine=frequency=440:duration=1:sample_rate=48000")

    out = transcode_to_ogg_opus(src, output_path=str(tmp_path / "voice.ogg"), pad_tail=False)

    assert abs(_seconds(_pcm(ffmpeg, out)) - 1.0) < 0.1


def test_trailing_hiss_is_trimmed_before_padding(tmp_path):
    """Room hiss after the last word (well below -50 dB) is replaced, not extended."""
    ffmpeg = _ffmpeg_or_skip()
    src = _synth(ffmpeg, tmp_path / "speech_then_hiss.wav",
                 "sine=frequency=440:duration=1:sample_rate=48000[a];"
                 "anoisesrc=amplitude=0.0005:duration=1:sample_rate=48000[b];[a][b]concat=n=2:v=0:a=1")

    out = transcode_to_ogg_opus(src, output_path=str(tmp_path / "voice.ogg"))

    assert _seconds(_pcm(ffmpeg, out)) < 1.8


def test_a_second_pass_does_not_stack_silence(tmp_path):
    """In-place re-encode of an already padded note keeps its length (trim runs before pad)."""
    ffmpeg = _ffmpeg_or_skip()
    src = _synth(ffmpeg, tmp_path / "tone.wav", "sine=frequency=440:duration=1:sample_rate=48000")
    once = transcode_to_ogg_opus(src, output_path=str(tmp_path / "voice.ogg"))
    first = _seconds(_pcm(ffmpeg, once))

    twice = transcode_to_ogg_opus(once, output_path=once)

    assert twice == once
    assert abs(_seconds(_pcm(ffmpeg, twice)) - first) < 0.1


@pytest.mark.parametrize(("pad_tail", "expected"), [(True, True), (False, False)])
def test_tail_filter_is_on_the_command_line_only_when_requested(pad_tail, expected, tmp_path):
    seen = {}

    def fake_run(cmd, **_kwargs):
        seen["cmd"] = cmd
        (tmp_path / "out.ogg").write_bytes(b"OggS")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    with patch("shutil.which", return_value="ffmpeg"), patch("subprocess.run", side_effect=fake_run):
        transcode_to_ogg_opus("in.mp3", output_path=str(tmp_path / "out.ogg"), pad_tail=pad_tail)

    assert (VOICE_TAIL_FILTER in seen["cmd"]) is expected
