"""Tests for speech/synthesis/neutts_synth.py, the standalone NeuTTS child script.

numpy, soundfile and neutts ship only with optional extras, so each test provides the ones it
needs. The numpy stand-in does the array work itself: the WAV frames asserted below are the
result of the writer's own flatten, clip and scale steps.
"""

import struct
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from speech.synthesis import neutts_synth


class _Array:
    """The slice of ``numpy.ndarray`` the WAV writer uses."""

    def __init__(self, values, dtype=None):
        self.values = list(values)

    def __len__(self):
        return len(self.values)

    def __mul__(self, factor):
        return _Array(value * factor for value in self.values)

    def flatten(self):
        return _Array(item for value in self.values for item in (value if isinstance(value, list) else [value]))

    def astype(self, _dtype):
        return _Array(int(value) for value in self.values)

    def tobytes(self):
        return struct.pack(f"<{len(self.values)}h", *self.values)


@pytest.fixture
def fake_numpy(monkeypatch):
    monkeypatch.setitem(sys.modules, "numpy", SimpleNamespace(
        ndarray=_Array, array=_Array, float32="float32", int16="int16",
        clip=lambda array, low, high: _Array(min(max(value, low), high) for value in array.values)))


@pytest.fixture
def engine(monkeypatch):
    """A NeuTTS engine double; ``engine.cls`` is the class the script instantiates."""
    tts = MagicMock()
    tts.encode_reference.return_value = "codes"
    tts.infer.return_value = [0.5, -0.5]
    tts.cls = MagicMock(return_value=tts)
    monkeypatch.setitem(sys.modules, "neutts", SimpleNamespace(NeuTTS=tts.cls))
    return tts


@pytest.fixture
def run(tmp_path, monkeypatch):
    """Run the CLI with valid reference files; returns the output path."""
    (tmp_path / "ref.wav").write_bytes(b"reference audio")
    # A transcript saved by a Windows editor: byte order mark and trailing newline.
    (tmp_path / "ref.txt").write_text("hello world\n", encoding="utf-8-sig")

    def _run(*extra, ref_audio="ref.wav", ref_text="ref.txt"):
        out = tmp_path / "new-dir" / "out.wav"
        monkeypatch.setattr(sys, "argv", [
            "neutts_synth", "--text", "hi", "--out", str(out),
            "--ref-audio", str(tmp_path / ref_audio), "--ref-text", str(tmp_path / ref_text), *extra])
        neutts_synth.main()
        return out

    return _run


def _read_wav(path):
    with wave.open(str(path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth()) == (1, 2)
        count = wav.getnframes()
        return wav.getframerate(), list(struct.unpack(f"<{count}h", wav.readframes(count)))


@pytest.mark.parametrize("samples,frames", [
    ([2.0, -3.0, 1.0, -1.0], [32767, -32767, 32767, -32767]),
    ([[0.5, -0.5], [0.25, -0.25]], [16383, -16383, 8191, -8191]),
    ([], []),
], ids=["clamps-out-of-range", "flattens-nested", "empty"])
def test_write_wav_produces_the_expected_frames(tmp_path, fake_numpy, samples, frames):
    out = tmp_path / "out.wav"
    neutts_synth._write_wav(str(out), samples, sample_rate=16000)
    assert _read_wav(out) == (16000, frames)


@pytest.mark.parametrize("missing,message", [
    ({"ref_audio": "absent.wav"}, "reference audio not found"),
    ({"ref_text": "absent.txt"}, "reference text not found"),
])
def test_a_missing_reference_file_is_named(run, engine, capsys, missing, message):
    with pytest.raises(SystemExit) as exc_info:
        run(**missing)
    assert exc_info.value.code == 1
    assert message in capsys.readouterr().err
    engine.cls.assert_not_called()


def test_a_missing_engine_points_to_setup(run, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "neutts", None)
    with pytest.raises(SystemExit) as exc_info:
        run()
    assert exc_info.value.code == 1
    assert "neutts not installed" in capsys.readouterr().err


def test_soundfile_writes_the_synthesized_audio(run, engine, monkeypatch, tmp_path):
    soundfile = MagicMock()
    monkeypatch.setitem(sys.modules, "soundfile", soundfile)

    out = run()

    engine.encode_reference.assert_called_once_with(str(tmp_path / "ref.wav"))
    engine.infer.assert_called_once_with("hi", "codes", "hello world")
    soundfile.write.assert_called_once_with(str(out), [0.5, -0.5], 24000)
    assert out.parent.is_dir()


def test_without_soundfile_the_script_writes_the_wav_itself(run, engine, fake_numpy, monkeypatch):
    monkeypatch.setitem(sys.modules, "soundfile", None)
    assert _read_wav(run()) == (24000, [16383, -16383])


@pytest.mark.parametrize("device,backbone", [("cuda", "gpu"), ("mps", "mps"), ("cpu", "cpu")])
def test_device_reaches_backbone_and_codec_in_their_own_spelling(run, engine, monkeypatch, device, backbone):
    """llama_cpp offloads only for the literal "gpu", torch only accepts "cuda"."""
    monkeypatch.setitem(sys.modules, "soundfile", MagicMock())
    run("--model", "custom/model", "--device", device)
    options = engine.cls.call_args.kwargs
    assert options["backbone_repo"] == "custom/model"
    assert (options["backbone_device"], options["codec_device"]) == (backbone, device)
