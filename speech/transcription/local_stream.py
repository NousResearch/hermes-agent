"""Incremental local STT: decode faster-whisper while the user is still speaking.

faster-whisper decodes a whole clip, so its entire decode lands AFTER the user stops:
about 15 s of waiting for a two-minute take on an M-series laptop, longer on slower
hardware. This session moves that work into the recording without changing the model.
PCM is buffered as it arrives, a pause in the speech closes a chunk, and each finished
chunk is decoded on the worker thread while the user keeps talking. At end of speech
only the tail since the last pause is left, so the wait at "stop" is the tail, not the
take.

Live words while a chunk is still open: the worker re-transcribes the pending chunk at
most every ``PREVIEW_INTERVAL_S`` for display, the same way ``preview.py`` does for a
provider with no live wire. Unlike that display-only preview, the committed chunk text
is real: it becomes the final transcript, so nothing is decoded twice at the right time
and the preview never grows past one chunk.

Two deliberate trade-offs:

* **Total CPU rises.** Every chunk pays the model's fixed per-call cost (~1.4 s for
  `small` on CPU here), so a two-minute take costs roughly 25 s of decode spread over
  its 120 s instead of ~16 s in one go. The work moves earlier; it does not vanish.
  Cuts land on speech pauses, so a dictation is usually cut into 6-15 s chunks.
* **A chunk boundary is a decode boundary.** Whisper loses the previous chunk's
  context, so every cut is placed in a pause rather than mid-word. Carrying the last
  chunk's tail words as the next decode's ``initial_prompt`` was measured on a 61 s
  narration and moved word-level agreement by nothing (0.9809 with and without), so it
  is not done; ``stt.local.initial_prompt`` still applies to every chunk.

Live for local Whisper by default, the same gate as the re-transcribe preview it
replaces: ``voice.streaming_stt: off`` turns it off. Every surface falls back to the
blob path when this session cannot open (no faster-whisper, no model, a socket failure).
"""

from __future__ import annotations

import importlib.util
import io
import logging
import math
import re
import threading
import time
import wave
from array import array
from typing import Any, Callable, Optional, cast

from speech.transcription.streaming import PartialCallback, StreamingSession

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000  # the contract StreamingSession normalizes to
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320
FRAME_BYTES = FRAME_SAMPLES * 2  # s16le mono

# Chunk bounds. MIN keeps the model's per-call cost amortized and gives whisper enough
# context to spell names; MAX caps how much audio is left to decode at "stop", which is
# the number the user actually feels.
MIN_CHUNK_S = 4.0
MAX_CHUNK_S = 15.0
# A pause this long ends a chunk, but only once the chunk is already MIN_CHUNK_S long.
MIN_PAUSE_S = 0.30
# A frame counts as silence below the absolute floor, or well under the loudest frame
# heard in this take (mic gain varies wildly between devices).
QUIET_FLOOR_RMS = 140
QUIET_PEAK_RATIO = 0.06
# How far back to look for the least-loud frame when a chunk hits MAX mid-speech.
HARD_CUT_WINDOW_S = 3.0
# Live words for the chunk still being spoken: at most one re-decode each interval,
# measured from the end of the previous run so a slow machine never queues a backlog.
PREVIEW_INTERVAL_S = 0.7
PREVIEW_MIN_AUDIO_S = 0.6
_BYTES_PER_S = SAMPLE_RATE * 2
# Same rule as preview.py: a cut-off clip's trailing punctuation-only tokens are noise.
_TRAILING_NOISE = re.compile(r"(?:\s+[^\w\s]+)+\s*$")

# One model instance serves every session in this process, and ctranslate2 gives no
# thread-safety guarantee for concurrent ``transcribe`` calls on it. One lock, so a
# second take or a concurrent voice-conversation session queues instead of corrupting.
_DECODE_LOCK = threading.Lock()

Decoder = Callable[[bytes, Optional[str]], str]


def _frame_rms(frame: bytes | bytearray) -> int:
    """Root-mean-square level of one s16le frame. Every 4th sample is plenty."""
    samples = array("h")
    samples.frombytes(frame[: len(frame) - len(frame) % 2])
    if not samples:
        return 0
    picked = samples[::4]
    total = 0
    for sample in picked:
        total += sample * sample
    return int(math.sqrt(total / len(picked)))


def _wav_bytes(pcm16k: bytes) -> io.BytesIO:
    """Wrap raw s16le mono PCM as a seekable WAV for faster-whisper."""
    usable = pcm16k[: len(pcm16k) - len(pcm16k) % 2]
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(usable)
    buffer.seek(0)
    return buffer


def _shown_text(text: str) -> str:
    """A partial as shown: trailing punctuation-only tokens from a cut-off clip dropped."""
    return _TRAILING_NOISE.sub("", text.strip())


class PauseCutter:
    """Split a 16 kHz s16le stream at pauses, with a floor and a ceiling on chunk size."""

    def __init__(
        self,
        *,
        min_chunk_s: float = MIN_CHUNK_S,
        max_chunk_s: float = MAX_CHUNK_S,
        min_pause_s: float = MIN_PAUSE_S,
    ) -> None:
        self._min_bytes = int(min_chunk_s * SAMPLE_RATE) * 2
        self._max_bytes = int(max_chunk_s * SAMPLE_RATE) * 2
        self._pause_frames = max(1, int(min_pause_s * 1000 / FRAME_MS))
        self._chunk = bytearray()
        self._carry = b""  # a partial frame from the previous push
        self._quiet_run = 0
        self._peak = 0
        self._speech = False  # has the pending chunk heard any speech yet?

    @property
    def pending(self) -> bytes:
        """The audio of the chunk that has not been committed yet."""
        return bytes(self._chunk) + self._carry

    @property
    def pending_has_speech(self) -> bool:
        """Whether the pending chunk holds speech (not just room tone)."""
        return self._speech

    def feed(self, pcm: bytes) -> list[bytes]:
        """Chunks completed by this audio, oldest first (usually none)."""
        completed: list[bytes] = []
        data = self._carry + pcm if self._carry else pcm
        usable = len(data) - len(data) % FRAME_BYTES
        self._carry = data[usable:]
        for offset in range(0, usable, FRAME_BYTES):
            frame = data[offset : offset + FRAME_BYTES]
            self._chunk += frame
            if self._is_quiet(frame):
                self._quiet_run += 1
            else:
                self._speech = True
                self._quiet_run = 0

            # A confirmed pause closes the chunk, as long as enough speech came first.
            if (
                self._quiet_run >= self._pause_frames
                and len(self._chunk) - self._quiet_run * FRAME_BYTES >= self._min_bytes
            ):
                completed.append(bytes(self._chunk))
                self._chunk = bytearray()
                self._quiet_run = 0
                self._speech = False
                continue

            # Continuous speech: cut at the least-loud frame of the last few seconds
            # rather than wherever the ceiling happened to land.
            if len(self._chunk) >= self._max_bytes:
                cut = self._quietest_split()
                completed.append(bytes(self._chunk[:cut]))
                self._chunk = bytearray(self._chunk[cut:])
                self._quiet_run = 0
                self._speech = self._has_speech_frames(self._chunk)

        return completed

    def flush(self) -> bytes:
        """The audio still buffered when the recording ends."""
        return bytes(self._chunk) + self._carry

    def _is_quiet(self, frame: bytes) -> bool:
        level = _frame_rms(frame)
        self._peak = max(self._peak, level)
        return level <= max(QUIET_FLOOR_RMS, int(self._peak * QUIET_PEAK_RATIO))

    def _has_speech_frames(self, data: bytes | bytearray) -> bool:
        threshold = max(QUIET_FLOOR_RMS, int(self._peak * QUIET_PEAK_RATIO))
        for offset in range(0, len(data) - FRAME_BYTES + 1, FRAME_BYTES):
            if _frame_rms(data[offset : offset + FRAME_BYTES]) > threshold:
                return True
        return False

    def _quietest_split(self) -> int:
        # Only look at the tail of an over-long chunk: a cut near the front would throw
        # away context the model needs, so the search window never starts before 70% of
        # the ceiling even when the whole chunk is quiet.
        window = min(len(self._chunk), int(HARD_CUT_WINDOW_S * SAMPLE_RATE) * 2)
        start = max(len(self._chunk) - window, int(self._max_bytes * 0.7))
        best = len(self._chunk)
        best_level: Optional[int] = None

        for offset in range(start, len(self._chunk), FRAME_BYTES):
            level = _frame_rms(self._chunk[offset : offset + FRAME_BYTES])
            if best_level is None or level < best_level:
                best, best_level = offset, level

        return best if best > 0 else len(self._chunk)


class LocalChunkedSession(StreamingSession):
    """Live STT on the local faster-whisper model, decoded chunk by chunk."""

    provider = "local"

    def __init__(
        self,
        on_partial: Optional[PartialCallback] = None,
        *,
        decode: Optional[Decoder] = None,
        cutter: Optional[PauseCutter] = None,
        prompt: Optional[str] = None,
        hallucination_filter: Optional[Callable[[str], bool]] = None,
        preview_interval_s: Optional[float] = PREVIEW_INTERVAL_S,
    ) -> None:
        super().__init__(on_partial)
        self._decode = decode
        self._cutter = cutter or PauseCutter()
        self._prompt = prompt
        self._filter = hallucination_filter
        self._interval = preview_interval_s
        self._parts: list[str] = []
        self._pending_text = ""
        self._preview_sent = 0
        self._next_preview = 0.0

    # ── worker side ──
    def _session(self) -> dict[str, Any]:
        decode = self._decode or _open_local_decoder()

        while True:
            chunk = self._take_audio(block=True, timeout=0.05)
            if self._cancelled.is_set():
                return self._error("cancelled")
            if chunk is None:
                break
            if chunk:
                completed = self._cutter.feed(chunk)
                for piece in completed:
                    self._consume(piece, decode)
                if completed:
                    # Give the newly open chunk its own preview clock; a fresh decode
                    # of a stale buffer right after a commit is wasted work.
                    self._next_preview = time.monotonic() + (self._interval or 0.0)
            self._maybe_preview(decode)

        tail = self._cutter.flush()
        if tail and self._cutter.pending_has_speech:
            self._consume(tail, decode)

        return {"success": True, "transcript": self.transcript(), "provider": self.provider}

    def _consume(self, piece: bytes, decode: Decoder) -> None:
        try:
            text = (decode(piece, self._prompt) or "").strip()
        except Exception:
            # One bad chunk must not lose the take: log it and keep the rest.
            logger.warning("local chunk decode failed; dropping %d bytes of audio", len(piece), exc_info=True)
            self._pending_text = ""
            self._preview_sent = 0
            self._set_partial(self.transcript())
            return
        self._pending_text = ""
        self._preview_sent = 0
        if not text:
            self._set_partial(self.transcript())
            return
        if self._filter is not None and self._filter(text):
            logger.debug("dropping probable silence hallucination at a chunk boundary: %r", text)
            self._set_partial(self.transcript())
            return
        self._parts.append(text)
        self._set_partial(self.transcript())

    def _maybe_preview(self, decode: Decoder) -> None:
        if self._interval is None:
            return
        pending = self._cutter.pending
        if (
            not pending
            or not self._cutter.pending_has_speech
            or len(pending) < int(PREVIEW_MIN_AUDIO_S * _BYTES_PER_S)
            or len(pending) <= self._preview_sent
            or time.monotonic() < self._next_preview
        ):
            return
        self._preview(pending, decode)
        # Measured from the end of the run: a slow machine never queues a backlog.
        self._next_preview = time.monotonic() + self._interval

    def _preview(self, pcm: bytes, decode: Decoder) -> None:
        try:
            text = (decode(pcm, self._prompt) or "").strip()
        except Exception:
            logger.warning("local preview decode failed; keeping the committed words", exc_info=True)
            return
        self._preview_sent = len(pcm)
        if not text or (self._filter is not None and self._filter(text)):
            self._pending_text = ""
        else:
            self._pending_text = _shown_text(text)
        self._set_partial(self._combined())

    def _combined(self) -> str:
        return " ".join(part for part in (*self._parts, self._pending_text) if part).strip()

    def transcript(self) -> str:
        return " ".join(part for part in self._parts if part).strip()


def _open_local_decoder() -> Decoder:
    """Build the production decoder: cached model, the app's own transcribe kwargs."""
    from speech.transcription.local import (
        _join_confident_segments,
        build_local_transcribe_kwargs,
    )
    from speech.transcription.settings import DEFAULT_LOCAL_MODEL
    from speech.transcription.transcriber import (
        _get_or_load_local_model,
        _load_stt_config,
        _touch_transcription_time,
    )

    stt_config = _load_stt_config() or {}
    raw_local = stt_config.get("local")
    local_cfg: dict[str, Any] = raw_local if isinstance(raw_local, dict) else {}
    model_name = str(local_cfg.get("model") or DEFAULT_LOCAL_MODEL)
    model = cast(Any, _get_or_load_local_model(model_name, local_cfg))
    if model is None:
        raise RuntimeError("local whisper model failed to load")
    base_kwargs = build_local_transcribe_kwargs(stt_config)

    def decode(pcm: bytes, prompt: Optional[str]) -> str:
        call = dict(base_kwargs)
        if prompt:
            call["initial_prompt"] = prompt
        else:
            call.pop("initial_prompt", None)
        # Chunked decode never passes through _transcribe_local, so reset the idle timer here:
        # without this a take longer than stt.local.unload_after_idle_seconds would drop the
        # model between chunks and reload it mid-dictation.
        _touch_transcription_time()
        with _DECODE_LOCK:
            segments, _info = model.transcribe(_wav_bytes(pcm), **call)
            segments = list(segments)  # the decode happens while iterating
        return _join_confident_segments(segments, local_cfg)

    return decode


def local_streaming_available(stt_config: Optional[dict[str, Any]] = None) -> bool:
    """Would :func:`open_local_session` produce a working session on this host?"""
    try:
        found = importlib.util.find_spec("faster_whisper")
    except (ImportError, ValueError):
        # A half-installed package raises here instead of returning None.
        return False
    if found is None:
        return False

    from speech.transcription.transcriber import _load_stt_config

    cfg = _load_stt_config() if stt_config is None else stt_config
    local_cfg = (cfg or {}).get("local")
    # No ``stt.local`` section is fine: the default model decodes the same way the file path
    # does. Only a malformed section (a string where a mapping belongs) means "not usable".
    return local_cfg is None or isinstance(local_cfg, dict)


def open_local_session(on_partial: Optional[PartialCallback] = None) -> Optional[StreamingSession]:
    """A started chunked local session, or None when the provider cannot run."""
    from speech.transcription.transcriber import _load_stt_config
    from speech.voice_mode_transcript import is_whisper_hallucination

    cfg = _load_stt_config() or {}
    if not local_streaming_available(cfg):
        return None
    prompt = str(cfg.get("prompt") or "").strip() or None
    try:
        session = LocalChunkedSession(
            on_partial, prompt=prompt, hallucination_filter=is_whisper_hallucination
        )
        return session.start()
    except Exception:
        logger.warning("local chunked STT session could not start", exc_info=True)
        return None
