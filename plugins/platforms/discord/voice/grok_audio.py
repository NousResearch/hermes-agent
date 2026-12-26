"""Audio bridges between Discord voice channels and the Grok Voice session.

The session (:mod:`speech.voice.grok_live_client`) is transport-agnostic: it
takes a ``mic_factory`` (frames in) and a ``playout_sink_factory`` (speech
out). This module supplies the Discord implementations:

* :class:`DiscordMicBridge` — fed continuously by the adapter's voice-receive
  drain (48 kHz stereo, Discord-native), sums simultaneous speakers into one
  signal and downsamples to the session's 16 kHz mono input format.
* :class:`MixerPlayoutSink` — receives the supervisor's 24 kHz mono speech,
  upsamples to 48 kHz stereo, and streams it through the guild's continuous
  :class:`~voice_mixer.VoiceMixer` so it ducks the ambient bed and mixes over
  it like any other speech.

Sample-rate notes: 48 kHz / 16 kHz is an exact 3:1 decimation (mix L/R
to 48 kHz mono, then average each 3 samples to 16 kHz). Playback is a
linear 24 kHz → 48 kHz upsample (insert the midpoint between samples)
then dual-mono stereo. Both stay integer-ratio numpy resamples — no
scipy/ffmpeg per frame.
"""

from __future__ import annotations

import ctypes
import hashlib
import hmac
import json
import logging
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from plugins.platforms.discord.voice_mixer import StreamSpeechChild, _require_numpy

# 3 stereo int16 frames (L,R × 3) collapse into one mono output sample.
_DOWNSAMPLE_GROUP_BYTES = 12
_DOWNSAMPLE_BLOCK_GROUPS = 160
_DOWNSAMPLE_BLOCK_BYTES = _DOWNSAMPLE_BLOCK_GROUPS * _DOWNSAMPLE_GROUP_BYTES
_DOWNSAMPLE_BLOCK_OUT_BYTES = _DOWNSAMPLE_BLOCK_GROUPS * 2

# 20 ms at 48 kHz stereo = 1920 int16 samples (3840 bytes).
_MIX_BLOCK_SAMPLES = 1920
_MIX_BLOCK_BYTES = _MIX_BLOCK_SAMPLES * 2

# 20 ms at 24 kHz mono = 480 int16 samples (960 bytes + 2-byte lookahead).
_UPSAMPLE_BLOCK_SAMPLES = 480
_UPSAMPLE_BLOCK_IN_BYTES = _UPSAMPLE_BLOCK_SAMPLES * 2
_UPSAMPLE_BLOCK_LOOKAHEAD_BYTES = _UPSAMPLE_BLOCK_IN_BYTES + 2
_UPSAMPLE_BLOCK_OUT_BYTES = _UPSAMPLE_BLOCK_SAMPLES * 8

logger = logging.getLogger(__name__)

_NYTRO_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_NYTRO_KERNEL_LOCK = threading.Lock()
_NYTRO_KERNEL_CACHE: dict[tuple[str, str], Any] = {}

_NYTRO_PCM_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
]

_NYTRO_MIX_ARGTYPES = [
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
]


def _validate_nytro_file(path: Path, base_dir: Path, label: str) -> Path:
    """Ensure a Nytro artifact path is a regular non-symlink file inside base_dir."""
    if path.is_symlink():
        raise ValueError(f"Symlink not allowed for Nytro {label}: {path}")
    resolved = path.resolve()
    if not resolved.is_relative_to(base_dir):
        raise ValueError(f"Nytro {label} escapes base directory: {path}")
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing Nytro {label} file: {path}")
    return resolved


def _load_nytro_kernel(module_name: str, symbol: str, argtypes: list[Any]) -> Optional[Any]:
    """Optionally load a verified Nytro native PCM kernel library.

    Enabled only when ``HERMES_NYTRO_PCM_DIR`` points to a directory containing
    ``<module>.native-manifest.json``, ``<module>.pyvir``, ``<module>.pyrcert``,
    and the manifest-declared shared library whose SHA-256 digests match.
    """
    raw_dir = os.environ.get("HERMES_NYTRO_PCM_DIR", "").strip()
    if not raw_dir:
        return None
    try:
        d = Path(raw_dir).resolve()
    except OSError as exc:
        logger.warning("Failed to resolve HERMES_NYTRO_PCM_DIR=%r: %s", raw_dir, exc)
        return None
    cache_key = (str(d), module_name)
    with _NYTRO_KERNEL_LOCK:
        cached = _NYTRO_KERNEL_CACHE.get(cache_key)
        if cached is not None:
            return cached
        try:
            manifest_path = _validate_nytro_file(
                d / f"{module_name}.native-manifest.json", d, "manifest"
            )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError(f"Nytro manifest is not a JSON object: {manifest_path}")
            if manifest.get("schema") != "nytro.native_lib.v1":
                raise ValueError(f"Unsupported Nytro manifest schema: {manifest.get('schema')!r}")
            if manifest.get("module") != module_name:
                raise ValueError(
                    f"Nytro manifest module mismatch: expected {module_name!r}, got {manifest.get('module')!r}"
                )
            shared_lib = manifest.get("shared_lib")
            if (
                not isinstance(shared_lib, str)
                or not shared_lib
                or Path(shared_lib).name != shared_lib
                or "/" in shared_lib
                or "\\" in shared_lib
            ):
                raise ValueError(f"Invalid Nytro shared_lib filename: {shared_lib!r}")

            lib_path: Optional[Path] = None
            for field, filename in (
                ("pyvir", f"{module_name}.pyvir"),
                ("pyrcert", f"{module_name}.pyrcert"),
                ("shared_lib", shared_lib),
            ):
                expected = manifest.get(f"{field}_sha256")
                if not isinstance(expected, str) or not _NYTRO_SHA256_RE.fullmatch(expected):
                    raise ValueError(f"Invalid SHA-256 digest for Nytro {field}: {expected!r}")
                artifact_path = _validate_nytro_file(d / filename, d, field)
                actual = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
                if not hmac.compare_digest(actual.lower(), expected.lower()):
                    raise ValueError(f"SHA-256 mismatch for Nytro {field} file: {artifact_path}")
                if field == "shared_lib":
                    lib_path = artifact_path

            assert lib_path is not None
            lib = ctypes.CDLL(str(lib_path))
            candidate = getattr(lib, symbol)
            candidate.argtypes = argtypes
            candidate.restype = ctypes.c_int
            fn = candidate
        except Exception as exc:
            logger.warning("Failed to verify/load Nytro kernel %r from %s: %s", module_name, d, exc)
            return None
        _NYTRO_KERNEL_CACHE[cache_key] = fn
        return fn


def _load_nytro_pcm() -> Optional[Any]:
    """Optionally load the verified Nytro native PCM downsampler kernel."""
    return _load_nytro_kernel("pcm", "pcm_pcm_rt", _NYTRO_PCM_ARGTYPES)


def _load_nytro_mix() -> Optional[Any]:
    """Optionally load the verified Nytro native PCM16 saturating mix kernel."""
    return _load_nytro_kernel("mix_pcm16_kernel", "mix_pcm16_kernel_mix_pcm16_kernel_rt", _NYTRO_MIX_ARGTYPES)


def _load_nytro_upsample() -> Optional[Any]:
    """Optionally load the verified Nytro native 24k mono -> 48k stereo upsample kernel."""
    return _load_nytro_kernel("upsample_kernel", "upsample_kernel_upsample_kernel_rt", _NYTRO_PCM_ARGTYPES)


def mix_pcm16(chunks: Sequence[bytes]) -> bytes:
    """Sum int16 PCM chunks sample-wise into one signal (saturating).

    The chunks are one per speaker for the *same* drain window, so they are
    aligned on their end (all were drained at the same instant); a shorter
    chunk is a speaker who started or stopped mid-window. Summing — rather
    than concatenating — keeps the stream on the real-time clock, which is
    what a shared microphone in the room would capture.
    """
    usable = [c[: len(c) - (len(c) % 2)] for c in chunks if c]
    usable = [c for c in usable if c]
    if not usable:
        return b""
    if len(usable) == 1:
        return bytes(usable[0])
    if len(usable) == 2:
        a, b = usable[0], usable[1]
        if len(a) < len(b):
            a, b = b, a
        prefix_len = len(a) - len(b)
        overlap_bytes = len(b)
        nytro_mix = _load_nytro_mix() if isinstance(a, bytes) and isinstance(b, bytes) else None
        if nytro_mix is not None and overlap_bytes >= _MIX_BLOCK_BYTES:
            blocks = overlap_bytes // _MIX_BLOCK_BYTES
            out_buf = ctypes.create_string_buffer(blocks * _MIX_BLOCK_BYTES)
            a_ptr = ctypes.cast(ctypes.c_char_p(a), ctypes.c_void_p).value + prefix_len
            b_ptr = ctypes.cast(ctypes.c_char_p(b), ctypes.c_void_p).value
            dst_ptr = ctypes.addressof(out_buf)
            ret = ctypes.c_int64()
            ok = True
            for i in range(blocks):
                off = i * _MIX_BLOCK_BYTES
                rc = nytro_mix(
                    a_ptr + off,
                    _MIX_BLOCK_BYTES,
                    b_ptr + off,
                    _MIX_BLOCK_BYTES,
                    dst_ptr + off,
                    _MIX_BLOCK_BYTES,
                    _MIX_BLOCK_SAMPLES,
                    ctypes.byref(ret),
                )
                if rc != 0 or ret.value != _MIX_BLOCK_SAMPLES:
                    ok = False
                    break
            if ok:
                prefix = bytes(a[:prefix_len]) if prefix_len else b""
                tail_off = blocks * _MIX_BLOCK_BYTES
                tail_bytes = overlap_bytes - tail_off
                if tail_bytes == 0:
                    return prefix + out_buf.raw
                np = _require_numpy()
                tail_samples = tail_bytes // 2
                ta = np.frombuffer(a, dtype=np.int16, count=tail_samples, offset=prefix_len + tail_off)
                tb = np.frombuffer(b, dtype=np.int16, count=tail_samples, offset=tail_off)
                tail_acc = ta.astype(np.int32) + tb
                tail_out = np.clip(tail_acc, -32768, 32767).astype(np.int16).tobytes()
                return prefix + out_buf.raw + tail_out
    np = _require_numpy()
    longest = max(len(c) for c in usable) // 2
    acc = np.zeros(longest, dtype=np.int32)
    for chunk in usable:
        samples = np.frombuffer(chunk, dtype=np.int16)
        acc[longest - samples.size:] += samples
    return np.clip(acc, -32768, 32767).astype(np.int16).tobytes()


def downsample_48k_stereo_to_16k_mono(pcm: bytes) -> tuple[bytes, bytes]:
    """Return ``(mono_16k_pcm, remainder)`` for Discord-native input PCM.

    ``remainder`` is the trailing sub-group slice (< 12 bytes) the caller
    must prepend to the next chunk so decimation stays sample-aligned
    across drains.
    """
    usable = len(pcm) - (len(pcm) % _DOWNSAMPLE_GROUP_BYTES)
    if usable <= 0:
        return b"", pcm
    remainder = pcm[usable:]
    groups = usable // _DOWNSAMPLE_GROUP_BYTES
    nytro_fn = _load_nytro_pcm() if isinstance(pcm, bytes) else None
    if nytro_fn is not None and groups >= _DOWNSAMPLE_BLOCK_GROUPS:
        blocks = groups // _DOWNSAMPLE_BLOCK_GROUPS
        out_buf = ctypes.create_string_buffer(blocks * _DOWNSAMPLE_BLOCK_OUT_BYTES)
        src_ptr = ctypes.cast(ctypes.c_char_p(pcm), ctypes.c_void_p).value
        dst_ptr = ctypes.addressof(out_buf)
        ret = ctypes.c_int64()
        ok = True
        for i in range(blocks):
            rc = nytro_fn(
                src_ptr + i * _DOWNSAMPLE_BLOCK_BYTES,
                _DOWNSAMPLE_BLOCK_BYTES,
                dst_ptr + i * _DOWNSAMPLE_BLOCK_OUT_BYTES,
                _DOWNSAMPLE_BLOCK_OUT_BYTES,
                _DOWNSAMPLE_BLOCK_GROUPS,
                ctypes.byref(ret),
            )
            if rc != 0 or ret.value != _DOWNSAMPLE_BLOCK_GROUPS:
                ok = False
                break
        if ok:
            tail_groups = groups - blocks * _DOWNSAMPLE_BLOCK_GROUPS
            if tail_groups == 0:
                return out_buf.raw, remainder
            np = _require_numpy()
            tail = np.frombuffer(
                pcm,
                dtype=np.int16,
                count=tail_groups * 6,
                offset=blocks * _DOWNSAMPLE_BLOCK_BYTES,
            ).reshape(-1, 6)
            return out_buf.raw + tail.mean(axis=1, dtype=np.float32).astype(np.int16).tobytes(), remainder
    np = _require_numpy()
    # Fused 6-sample mean: mix L/R stereo and 3:1 decimate in one pass.
    packed = np.frombuffer(pcm, dtype=np.int16, count=groups * 6).reshape(-1, 6)
    return packed.mean(axis=1, dtype=np.float32).astype(np.int16).tobytes(), remainder


def upsample_24k_mono_to_48k_stereo(pcm: bytes) -> bytes:
    """Convert realtime speech PCM to Discord-native playback PCM.

    Linear-interpolate 24 kHz mono to 48 kHz (insert the midpoint between
    consecutive samples; hold the last), then copy each sample to L and R.
    Byte ratio stays 1:4 (one int16 in → four int16 out).
    """
    usable = len(pcm) - (len(pcm) % 2)
    if usable <= 0:
        return b""
    nytro_upsample = _load_nytro_upsample() if isinstance(pcm, bytes) else None
    if nytro_upsample is not None and usable >= _UPSAMPLE_BLOCK_LOOKAHEAD_BYTES:
        blocks = (usable - 2) // _UPSAMPLE_BLOCK_IN_BYTES
        out_buf = ctypes.create_string_buffer(blocks * _UPSAMPLE_BLOCK_OUT_BYTES)
        src_ptr = ctypes.cast(ctypes.c_char_p(pcm), ctypes.c_void_p).value
        dst_ptr = ctypes.addressof(out_buf)
        ret = ctypes.c_int64()
        ok = True
        for i in range(blocks):
            rc = nytro_upsample(
                src_ptr + i * _UPSAMPLE_BLOCK_IN_BYTES,
                _UPSAMPLE_BLOCK_LOOKAHEAD_BYTES,
                dst_ptr + i * _UPSAMPLE_BLOCK_OUT_BYTES,
                _UPSAMPLE_BLOCK_OUT_BYTES,
                _UPSAMPLE_BLOCK_SAMPLES,
                ctypes.byref(ret),
            )
            if rc != 0 or ret.value != _UPSAMPLE_BLOCK_SAMPLES:
                ok = False
                break
        if ok:
            tail_off = blocks * _UPSAMPLE_BLOCK_IN_BYTES
            tail_samples = (usable - tail_off) // 2
            np = _require_numpy()
            tail_24k = np.frombuffer(pcm, dtype=np.int16, count=tail_samples, offset=tail_off).astype(np.float32)
            tail_48k = np.empty(tail_samples * 2, dtype=np.float32)
            tail_48k[0::2] = tail_24k
            if tail_samples == 1:
                tail_48k[1] = tail_24k[0]
            else:
                tail_48k[1:-1:2] = (tail_24k[:-1] + tail_24k[1:]) * 0.5
                tail_48k[-1] = tail_24k[-1]
            return out_buf.raw + np.repeat(tail_48k, 2).astype(np.int16).tobytes()
    np = _require_numpy()
    mono_24k = np.frombuffer(pcm[:usable], dtype=np.int16).astype(np.float32)
    n = int(mono_24k.size)
    if n == 0:
        return b""
    mono_48k = np.empty(n * 2, dtype=np.float32)
    mono_48k[0::2] = mono_24k
    if n == 1:
        mono_48k[1] = mono_24k[0]
    else:
        mono_48k[1:-1:2] = (mono_24k[:-1] + mono_24k[1:]) * 0.5
        mono_48k[-1] = mono_24k[-1]
    return np.repeat(mono_48k, 2).astype(np.int16).tobytes()


class DiscordMicBridge:
    """The realtime session's "microphone", fed by the VC receive drain.

    The adapter calls :meth:`feed` once per drain with every speaker's
    freshly drained 48 kHz stereo PCM (already allowlist-filtered). The
    chunks are summed into one signal (:func:`mix_pcm16`) so the session
    hears simultaneous speakers the way a shared microphone would, and a
    carry keeps the 3:1 decimation aligned between drains.
    """

    def __init__(self, on_frame: Callable[[bytes], None]):
        self._on_frame = on_frame
        self._carry = b""
        self._closed = False

    def feed(self, chunks: Sequence[bytes]) -> None:
        if self._closed:
            return
        mixed = mix_pcm16(chunks)
        if not mixed:
            return
        frame, self._carry = downsample_48k_stereo_to_16k_mono(self._carry + mixed)
        if frame:
            self._on_frame(frame)

    def close(self) -> None:
        self._closed = True
        self._carry = b""


class MixerPlayoutSink:
    """Grok Voice playout sink that streams speech through the guild mixer.

    Implements the optional sink extensions the session honors:
    ``clear()`` drops buffered audio on barge-in and ``pending()`` reports
    whether previously written audio is still audibly draining (so the
    session's ``speaking`` state covers the mixer's buffer, not just its
    own queue).

    ``mixer_getter`` is resolved on every write — the mixer is installed
    per-connection and may be replaced across VC reconnects.
    """

    def __init__(self, mixer_getter: Callable[[], Any], *, gain: float = 1.0):
        self._mixer_getter = mixer_getter
        self._gain = float(gain)
        self._child: Optional[StreamSpeechChild] = None

    def write(self, chunk: bytes) -> None:
        mixer = self._mixer_getter()
        if mixer is None:
            return  # not connected — drop rather than buffer unboundedly
        child = self._child
        if child is None or child.finished:
            child = StreamSpeechChild("realtime-speech", gain=self._gain)
            self._child = child
        child.feed(upsample_24k_mono_to_48k_stereo(chunk))
        # Idempotent; also re-attaches after a stop_speech() detached it.
        mixer.attach_speech_stream(child)

    def clear(self) -> None:
        child = self._child
        if child is not None:
            child.clear()

    def pending(self) -> bool:
        child = self._child
        return bool(child is not None and child.buffered_bytes > 0)

    def set_active(self, active: bool) -> None:
        # Ducking is audibility-driven inside the mixer; nothing to mark.
        pass

    def close(self) -> None:
        child, self._child = self._child, None
        if child is not None:
            child.end()


__all__ = [
    "DiscordMicBridge",
    "MixerPlayoutSink",
    "downsample_48k_stereo_to_16k_mono",
    "mix_pcm16",
    "upsample_24k_mono_to_48k_stereo",
]
