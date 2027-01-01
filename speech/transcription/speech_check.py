"""Did anybody speak in this clip? Asked before a hands-free take becomes a user turn.

Whisper and the cloud engines write a plausible sentence for room noise, and an open microphone hears noise
all day. The voice detector that ships with the local engine answers from the audio instead of guessing from
the words, whichever engine transcribes.

Only a clear "no" counts. When the detector is not on this machine, cannot read the clip or takes too long, the
answer is None and the clip goes on as if nothing had been asked. A television is speech: this does not stop it.
"""

from __future__ import annotations

import logging
import tempfile
import threading
import time
import wave
from pathlib import Path
from typing import Callable, Optional

from agent.memory_provider import spawn_context_thread
from speech.transcription import tinyasr

logger = logging.getLogger(__name__)

_BYTES_PER_S = 2 * tinyasr._RATE
# The detector needs a moment of quiet before the first word, and reads 30 s at most.
_LEAD = bytes(_BYTES_PER_S // 2)
_WINDOW = 29 * _BYTES_PER_S
_STEP = 28 * _BYTES_PER_S  # windows overlap, so a word on the seam is whole in one of them
_LONGEST_S = 120.0
_TIME_LIMIT_S = 2.0  # for the whole check, reading the clip included
_RETRY_FETCH_S = 600.0

_fetch_lock = threading.Lock()
_next_fetch: dict[str, float] = {}


def speech_in(file_path: str) -> Optional[bool]:
    """True or False when the detector heard the whole clip, None when it cannot tell. Never downloads or raises."""
    deadline = time.monotonic() + _TIME_LIMIT_S

    def left() -> float:
        if (seconds := deadline - time.monotonic()) <= 0:
            raise TimeoutError("out of time")
        return seconds

    try:
        engine, models = tinyasr.engine_path(), tinyasr.models_dir()
        if engine is None or not tinyasr.ensure_models(tinyasr._LID, tinyasr._VAD, download=False):
            _fetch_in_background("the voice detector", _get_detector)
            return None
        with tempfile.TemporaryDirectory(prefix="hermes-speech-check-", ignore_cleanup_errors=True) as work:
            pcm, window = Path(work) / "clip.pcm", Path(work) / "window.pcm"
            if not 0 < tinyasr._decode(file_path, pcm, download=False, timeout=left()) <= _LONGEST_S:
                return None
            audio = pcm.read_bytes()
            for start in range(0, len(audio), _STEP):
                window.write_bytes(_LEAD + audio[start:start + _WINDOW])
                found = tinyasr._run(engine, window, 0, "detect", "--lid", str(models / tinyasr._LID),
                                     "--vad", str(models / tinyasr._VAD), "--candidates", "en", timeout=left())
                if float(found["speech"]) > 0:
                    return True
        return False
    except Exception as exc:  # health: allow BLE001 -- a check that fails must never cost the user their words
        logger.debug("speech check skipped for %s: %s", Path(file_path).name, exc)
        if not _has_ffmpeg():
            _fetch_in_background("ffmpeg", tinyasr._ffmpeg)
        return None


def speech_in_pcm(pcm: bytes, sample_rate: int) -> Optional[bool]:
    """:func:`speech_in` for s16le mono samples from a live stream."""
    try:
        with tempfile.TemporaryDirectory(prefix="hermes-speech-check-", ignore_cleanup_errors=True) as work:
            clip = Path(work) / "take.wav"
            with wave.open(str(clip), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(sample_rate)
                out.writeframes(pcm)
            return speech_in(str(clip))
    except OSError as exc:
        logger.debug("speech check skipped for a live take: %s", exc)
        return None


def _get_detector() -> None:
    tinyasr.ensure_engine()
    tinyasr.ensure_models(tinyasr._LID, tinyasr._VAD)


def _has_ffmpeg() -> bool:
    try:
        return bool(tinyasr._ffmpeg(download=False))
    except (KeyError, OSError, RuntimeError):
        return False


def _fetch_in_background(what: str, get: Callable[[], object]) -> None:
    """Get a missing part for later clips, once per machine, where the caller's profile allows on-demand installs.
    A profile that forbids them does not use up the retry wait of the others."""
    if time.monotonic() < _next_fetch.get(what, 0.0):
        return

    def fetch() -> None:
        try:
            get()
        except Exception as exc:  # health: allow BLE001 -- tried again later; clips pass unchecked until then
            logger.warning("Voice chat cannot filter room noise yet, could not fetch %s: %s", what, exc)

    try:
        if not tinyasr.installable():
            return
    except Exception as exc:  # health: allow BLE001 -- an unreadable install policy means no install
        logger.debug("not fetching %s: %s", what, exc)
        return
    with _fetch_lock:
        if time.monotonic() < _next_fetch.get(what, 0.0):
            return
        _next_fetch[what] = time.monotonic() + _RETRY_FETCH_S
    spawn_context_thread(fetch, name="speech-check-fetch").start()
