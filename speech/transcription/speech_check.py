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
from typing import Optional

from agent.memory_provider import spawn_context_thread
from speech.transcription import tinyasr

logger = logging.getLogger(__name__)

_BYTES_PER_S = 2 * tinyasr._RATE
# The detector needs a moment of quiet before the first word, and reads 30 s at most.
_LEAD = bytes(_BYTES_PER_S // 2)
_WINDOW = 29 * _BYTES_PER_S
_STEP = 28 * _BYTES_PER_S  # windows overlap, so a word on the seam is whole in one of them
_LONGEST_S = 120.0
_TIME_LIMIT_S = 2.0
_RETRY_FETCH_S = 600.0

_fetch_lock = threading.Lock()
_next_fetch = 0.0


def speech_in(file_path: str) -> Optional[bool]:
    """True or False when the detector heard the whole clip, None when it cannot tell. Never downloads or raises."""
    engine = tinyasr.engine_path()
    if engine is None or not tinyasr.ensure_models(tinyasr._LID, tinyasr._VAD, download=False):
        _fetch_in_background()
        return None
    models = tinyasr.models_dir()
    try:
        with tempfile.TemporaryDirectory(prefix="hermes-speech-check-", ignore_cleanup_errors=True) as work:
            pcm, window = Path(work) / "clip.pcm", Path(work) / "window.pcm"
            if not 0 < tinyasr._decode(file_path, pcm, download=False) <= _LONGEST_S:
                return None
            audio = pcm.read_bytes()
            for start in range(0, len(audio), _STEP):
                window.write_bytes(_LEAD + audio[start:start + _WINDOW])
                found = tinyasr._run(engine, window, 0, "detect", "--lid", str(models / tinyasr._LID),
                                     "--vad", str(models / tinyasr._VAD), "--candidates", "en", timeout=_TIME_LIMIT_S)
                if float(found["speech"]) > 0:
                    return True
        return False
    except Exception as exc:  # health: allow BLE001 -- a check that fails must never cost the user their words
        logger.debug("speech check skipped for %s: %s", Path(file_path).name, exc)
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


def _fetch_in_background() -> None:
    """Get the detector (about 6 MB, once per machine) for later clips, where on-demand installs are allowed."""
    global _next_fetch
    with _fetch_lock:
        if time.monotonic() < _next_fetch:
            return
        _next_fetch = time.monotonic() + _RETRY_FETCH_S

    def fetch() -> None:
        try:
            if tinyasr.installable():
                tinyasr.ensure_engine()
                tinyasr.ensure_models(tinyasr._LID, tinyasr._VAD)
        except Exception as exc:  # health: allow BLE001 -- tried again later; clips pass unchecked until then
            logger.info("could not fetch the voice detector: %s", exc)

    spawn_context_thread(fetch, name="speech-check-fetch").start()
