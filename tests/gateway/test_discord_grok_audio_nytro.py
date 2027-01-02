"""Focused unit tests for Discord Grok audio fused downsample and Nytro loader validation.

Does not require discord.py or any Nytro native binary; validates numpy fallback,
fused downsample parity against the two-stage reference, and strict
``HERMES_NYTRO_PCM_DIR`` manifest/path/digest rejection behavior.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from plugins.platforms.discord.voice import grok_audio


def _reference_downsample_48k_stereo_to_16k_mono(pcm: bytes) -> tuple[bytes, bytes]:
    usable = len(pcm) - (len(pcm) % 12)
    if usable <= 0:
        return b"", pcm
    remainder = pcm[usable:]
    stereo = np.frombuffer(pcm[:usable], dtype=np.int16).astype(np.float32)
    mono_48k = stereo.reshape(-1, 2).mean(axis=1)
    out = mono_48k.reshape(-1, 3).mean(axis=1)
    return out.astype(np.int16).tobytes(), remainder


@pytest.fixture(autouse=True)
def _isolate_nytro_env_and_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HERMES_NYTRO_PCM_DIR", raising=False)
    monkeypatch.setattr(grok_audio, "_NYTRO_KERNEL_CACHE", {})


def _write_valid_manifest_dir(
    base: Path,
    module_name: str = "pcm",
    *,
    schema: str = "nytro.native_lib.v1",
    manifest_module: str | None = None,
    shared_lib: str = "libpcm.so",
    pyvir_bytes: bytes = b"pyvir-data",
    pyrcert_bytes: bytes = b"pyrcert-data",
    lib_bytes: bytes = b"not-a-real-lib",
    override_sha256: dict[str, str] | None = None,
) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    pyvir_path = base / f"{module_name}.pyvir"
    pyrcert_path = base / f"{module_name}.pyrcert"
    lib_path = base / shared_lib

    pyvir_path.write_bytes(pyvir_bytes)
    pyrcert_path.write_bytes(pyrcert_bytes)
    if shared_lib and Path(shared_lib).name == shared_lib and "/" not in shared_lib and "\\" not in shared_lib:
        lib_path.write_bytes(lib_bytes)

    manifest = {
        "schema": schema,
        "module": module_name if manifest_module is None else manifest_module,
        "shared_lib": shared_lib,
        "pyvir_sha256": hashlib.sha256(pyvir_bytes).hexdigest(),
        "pyrcert_sha256": hashlib.sha256(pyrcert_bytes).hexdigest(),
        "shared_lib_sha256": hashlib.sha256(lib_bytes).hexdigest(),
    }
    if override_sha256:
        manifest.update(override_sha256)

    (base / f"{module_name}.native-manifest.json").write_text(
        json.dumps(manifest),
        encoding="utf-8",
    )
    return base


class TestFusedDownsampleParity:
    def test_exact_multiple_of_groups_matches_reference(self):
        rng = np.random.default_rng(42)
        samples = rng.integers(-32768, 32767, size=160 * 6 * 3, dtype=np.int16)
        pcm = samples.tobytes()

        got_out, got_rem = grok_audio.downsample_48k_stereo_to_16k_mono(pcm)
        ref_out, ref_rem = _reference_downsample_48k_stereo_to_16k_mono(pcm)

        assert got_rem == ref_rem == b""
        assert got_out == ref_out

    def test_partial_remainder_preserved_and_matches_reference(self):
        rng = np.random.default_rng(7)
        samples = rng.integers(-20000, 20000, size=25 * 6, dtype=np.int16)
        pcm = samples.tobytes() + b"\x01\x02\x03\x04\x05"

        got_out, got_rem = grok_audio.downsample_48k_stereo_to_16k_mono(pcm)
        ref_out, ref_rem = _reference_downsample_48k_stereo_to_16k_mono(pcm)

        assert got_rem == ref_rem == b"\x01\x02\x03\x04\x05"
        assert got_out == ref_out

    def test_short_input_returns_empty_and_original_bytes(self):
        for pcm in (b"", b"\x00", b"\x01" * 11):
            out, rem = grok_audio.downsample_48k_stereo_to_16k_mono(pcm)
            assert out == b""
            assert rem == pcm

    def test_bytearray_input_uses_numpy_fallback(self):
        rng = np.random.default_rng(99)
        pcm = bytearray(rng.integers(-10000, 10000, size=160 * 6, dtype=np.int16).tobytes())
        got_out, got_rem = grok_audio.downsample_48k_stereo_to_16k_mono(pcm)
        ref_out, ref_rem = _reference_downsample_48k_stereo_to_16k_mono(bytes(pcm))
        assert got_rem == ref_rem
        assert got_out == ref_out


class TestNytroLoaderValidationAndFallback:
    def test_unset_or_blank_env_returns_none(self, monkeypatch: pytest.MonkeyPatch):
        assert grok_audio._load_nytro_pcm() is None
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", "   ")
        assert grok_audio._load_nytro_pcm() is None

    def test_missing_directory_returns_none_and_falls_back(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        missing = tmp_path / "does-not-exist"
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(missing))

        assert grok_audio._load_nytro_pcm() is None
        pcm = np.arange(6 * 10, dtype=np.int16).tobytes()
        got_out, got_rem = grok_audio.downsample_48k_stereo_to_16k_mono(pcm)
        ref_out, ref_rem = _reference_downsample_48k_stereo_to_16k_mono(pcm)
        assert got_out == ref_out
        assert got_rem == ref_rem

    def test_rejects_bad_schema(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        d = _write_valid_manifest_dir(tmp_path / "bad-schema", schema="nytro.native_lib.v99")
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(d))
        assert grok_audio._load_nytro_pcm() is None

    def test_rejects_module_mismatch(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        d = _write_valid_manifest_dir(tmp_path / "bad-module", manifest_module="other")
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(d))
        assert grok_audio._load_nytro_pcm() is None

    @pytest.mark.parametrize("bad_lib", ["", "../libpcm.so", "sub/libpcm.so", "sub\\libpcm.so"])
    def test_rejects_invalid_shared_lib_name(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        bad_lib: str,
    ):
        d = _write_valid_manifest_dir(tmp_path / "bad-lib", shared_lib=bad_lib)
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(d))
        assert grok_audio._load_nytro_pcm() is None

    def test_rejects_malformed_sha256(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        d = _write_valid_manifest_dir(
            tmp_path / "bad-sha-format",
            override_sha256={"pyvir_sha256": "not-a-sha256"},
        )
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(d))
        assert grok_audio._load_nytro_pcm() is None

    def test_rejects_sha256_mismatch(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        d = _write_valid_manifest_dir(
            tmp_path / "bad-sha-value",
            override_sha256={"shared_lib_sha256": "0" * 64},
        )
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(d))
        assert grok_audio._load_nytro_pcm() is None

    def test_validate_nytro_file_rejects_symlink_and_escape(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        base = tmp_path / "base"
        base.mkdir()
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"secret")

        with pytest.raises(ValueError, match="escapes base directory"):
            grok_audio._validate_nytro_file(outside, base, "shared_lib")

        inside = base / "inside.bin"
        inside.write_bytes(b"ok")
        monkeypatch.setattr(Path, "is_symlink", lambda self: self == inside)
        with pytest.raises(ValueError, match="Symlink not allowed"):
            grok_audio._validate_nytro_file(inside, base, "shared_lib")

    def test_invalid_manifest_dir_falls_back_for_mix_and_upsample(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ):
        d = _write_valid_manifest_dir(
            tmp_path / "fallback-all",
            override_sha256={"pyrcert_sha256": "f" * 64},
        )
        monkeypatch.setenv("HERMES_NYTRO_PCM_DIR", str(d))

        a = np.full(1920, 10000, dtype=np.int16).tobytes()
        b = np.full(1920, 25000, dtype=np.int16).tobytes()
        mixed = np.frombuffer(grok_audio.mix_pcm16([a, b]), dtype=np.int16)
        assert mixed.shape == (1920,)
        assert int(mixed[0]) == 32767  # saturated int16

        mono = np.array([0, 1000, 2000, 3000], dtype=np.int16).tobytes()
        upsampled = np.frombuffer(grok_audio.upsample_24k_mono_to_48k_stereo(mono), dtype=np.int16)
        assert upsampled.shape == (4 * 4,)
        assert int(upsampled[0]) == 0
        assert int(upsampled[2]) == 500
        assert int(upsampled[4]) == 1000
