"""Live words for an STT provider with no live wire: re-transcribe the growing utterance.

A provider without a streaming socket (the local model, a ``local_command``, batch-only cloud
APIs) still gets words on screen while the user speaks: :class:`RetranscribeSession` buffers the
audio and, at most every ``PREVIEW_INTERVAL_S``, transcribes its current window with the configured
batch provider and reports all words so far as a partial. The partials are display-only:
``finalize`` returns a failed envelope on purpose, so the caller keeps the recorded clip and
transcribes it exactly as it does without a preview. The text sent to the agent never changes.

Runs are serialized on the session's worker (one in flight; the next one takes the newest buffer),
and a run that finishes after cancel is dropped. A run re-reads at most ``PREVIEW_MAX_AUDIO_S`` of
audio: when the utterance outgrows that window, the window's words are kept and a fresh window
starts, so a long take keeps showing words at a cost that grows linearly, not quadratically. A
failed run (for TinyASR also one whose language has no model on disk yet) changes no shown words.
The provider is the one checked when the preview opened: before each run the gate is re-read, and a
profile now routing to another provider (a paid API in place of the local model) ends the preview
instead of re-billing the audio. A run transcribes with the provider and config its gate check
admitted, never a second read a switch could land in between.
Nothing is sent before the take holds speech (Whisper reads silence as "You" / "Thank you"), and a
cut-off clip's trailing non-word tokens ("// //", "...") are dropped from the shown text.

Who gets it (:func:`preview_available`), with no new setting:

- never when the purpose already streams over a real wire (that wire's partials are better);
- local providers (``local``, ``local_command``): on unless ``voice.streaming_stt: off``; the cost is
  host CPU only;
- any other provider re-bills the audio on every run, so only when the user opted into streaming
  for that purpose (``voice.streaming_stt: on``, or ``stt.streaming: true`` for dictation).
"""

from __future__ import annotations

import logging
import tempfile
import time
import wave
from pathlib import Path
import re
from array import array
from typing import Any, Callable, Optional

from speech.transcription.streaming import (
    INPUT_RATE,
    PartialCallback,
    StreamingSession,
    StreamPurpose,
    _streaming_stt_mode,
    streaming_available,
)
from utils import is_truthy_value

logger = logging.getLogger(__name__)

PREVIEW_INTERVAL_S = 0.7
PREVIEW_MIN_AUDIO_S = 0.6
PREVIEW_MAX_AUDIO_S = 30.0
LOCAL_PROVIDERS = frozenset({"local", "local_command"})
PREVIEW_ONLY = "live preview only: transcribe the recorded clip"
_BYTES_PER_S = INPUT_RATE * 2
# A 100 ms window this loud (s16 RMS) is speech; a quiet room reads < 200.
SPEECH_RMS = 500
_WINDOW_BYTES = _BYTES_PER_S // 10
_TRAILING_NOISE = re.compile(r"(?:\s+[^\w\s]+)+\s*$")


def has_speech(pcm: bytes) -> bool:
    """Whether any 100 ms window of s16le ``pcm`` is louder than a quiet room."""
    for start in range(0, len(pcm) - _WINDOW_BYTES + 1, _WINDOW_BYTES):
        window = array("h")
        window.frombytes(pcm[start:start + _WINDOW_BYTES])
        if (sum(s * s for s in window) / len(window)) ** 0.5 >= SPEECH_RMS:
            return True
    return False


def shown_text(transcript: str) -> str:
    """A partial as shown: a cut-off clip's trailing punctuation-only tokens dropped."""
    return _TRAILING_NOISE.sub("", transcript.strip())

Transcribe = Callable[[str], dict[str, Any]]


def _batch_transcribe(path: str) -> dict[str, Any]:
    from speech.transcription.transcriber import transcribe_audio
    return transcribe_audio(path, source="live_preview")


class RetranscribeSession(StreamingSession):
    """Partials from re-transcribing the utterance so far; never a final transcript."""

    def __init__(self, provider: str, on_partial: Optional[PartialCallback] = None,
                 transcribe: Transcribe = _batch_transcribe, interval_s: float = PREVIEW_INTERVAL_S,
                 still_allowed: Callable[[], bool] = lambda: True) -> None:
        super().__init__(on_partial)
        self.provider = provider
        self._transcribe = transcribe
        self._interval = interval_s
        self._still_allowed = still_allowed
        self.stats = {"runs": 0, "audio_s": 0.0, "compute_s": 0.0, "spoken_s": 0.0}

    def _session(self) -> dict[str, Any]:
        heard = bytearray()  # the current window: at most PREVIEW_MAX_AUDIO_S
        kept = ""  # the words of the windows already closed
        shown = ""  # the current window's latest words
        spoken = 0
        sent = 0
        spoke = False
        checked = 0
        # Once the gate no longer admits this provider: drain, keep and send nothing.
        over = False
        cap = PREVIEW_MAX_AUDIO_S * _BYTES_PER_S
        due = time.monotonic() + self._interval
        tmp = Path(tempfile.mkdtemp(prefix="stt-preview-"))

        def run(pcm: bytes) -> None:
            nonlocal shown
            text = self._retranscribe(pcm, tmp / f"take-{self.stats['runs']}.wav")
            if text is not None:
                shown = text
                self._set_partial(_joined(kept, shown))

        try:
            while True:
                chunk, ended = self._drain(self._take_audio(block=True, timeout=0.05))
                if self._cancelled.is_set():
                    return self._error("cancelled")
                spoken += len(chunk)
                if ended:
                    return self._error(PREVIEW_ONLY)
                if over:
                    continue
                if heard and len(heard) + len(chunk) > cap:
                    # Close the full window: its words (brought up to date by one last run over the
                    # window) stay on screen, and the next window starts with this chunk.
                    if spoke and len(heard) > sent:
                        if not self._still_allowed():
                            over = True
                            heard.clear()
                            continue
                        run(bytes(heard))
                    kept, shown = _joined(kept, shown), ""
                    heard, sent, spoke, checked = bytearray(), 0, False, 0
                heard += chunk
                if len(heard) > cap:  # one drained backlog longer than a window: keep its newest part
                    del heard[:len(heard) - (int(cap) & ~1)]  # whole s16 samples
                    sent, spoke, checked = 0, False, 0
                if not spoke and len(heard) - checked >= _WINDOW_BYTES:
                    spoke = has_speech(bytes(heard[checked:]))
                    checked = len(heard) - (len(heard) - checked) % _WINDOW_BYTES
                grown = spoke and len(heard) > sent and PREVIEW_MIN_AUDIO_S * _BYTES_PER_S <= len(heard)
                if grown and time.monotonic() >= due:
                    if not self._still_allowed():
                        over = True
                        heard.clear()
                        continue
                    sent = len(heard)
                    run(bytes(heard))
                    # Measured from the end of the run: a slow provider never queues a backlog.
                    due = time.monotonic() + self._interval
        finally:
            self.stats["spoken_s"] = round(spoken / _BYTES_PER_S, 2)
            logger.info("Live STT preview (%s): %d runs re-transcribed %.1f s of audio for %.1f s spoken, "
                        "%.2f s compute", self.provider, self.stats["runs"], self.stats["audio_s"],
                        self.stats["spoken_s"], self.stats["compute_s"])
            for leftover in tmp.glob("*"):
                leftover.unlink(missing_ok=True)
            tmp.rmdir()

    def _drain(self, first: Optional[bytes]) -> tuple[bytes, bool]:
        """``first`` plus every chunk already queued behind it, and whether the audio ended: a pass
        always reads all the audio received so far, never a backlog left behind by a slow run."""
        pending = bytearray(first or b"")
        more = first
        while more:
            more = self._take_audio(block=False)
            pending += more or b""
        return bytes(pending), more is None

    def _retranscribe(self, pcm: bytes, path: Path) -> Optional[str]:
        """The window's words as shown, or None when the run failed or the session was cancelled."""
        with wave.open(str(path), "wb") as out:
            out.setnchannels(1)
            out.setsampwidth(2)
            out.setframerate(INPUT_RATE)
            out.writeframes(pcm)
        started = time.monotonic()
        result = self._transcribe(str(path))
        path.unlink(missing_ok=True)
        self.stats["runs"] += 1
        self.stats["audio_s"] += len(pcm) / _BYTES_PER_S
        self.stats["compute_s"] += time.monotonic() - started
        if result.get("success") and not self._cancelled.is_set():
            return shown_text(str(result.get("transcript") or ""))
        return None


def _joined(kept: str, shown: str) -> str:
    return " ".join(part for part in (kept, shown) if part)


def _opted_in(stt_config: dict[str, Any], purpose: StreamPurpose,
              voice_config: Optional[dict[str, Any]]) -> bool:
    if _streaming_stt_mode(voice_config) == "on":
        return True
    return purpose == "dictation" and is_truthy_value(stt_config.get("streaming", False), default=False)


def preview_available(stt_config: Optional[dict[str, Any]] = None, purpose: StreamPurpose = "dictation",
                      voice_config: Optional[dict[str, Any]] = None, *, provider: Optional[str] = None) -> bool:
    """Would :func:`open_preview_session` open? (No connection, no transcription.) ``provider`` is
    one the caller already resolved: the opt-in rules applied are that provider's, not a second
    resolution's (autodetect can answer differently from one read to the next)."""
    from speech.transcription import transcriber as tt
    cfg = tt._load_stt_config() if stt_config is None else stt_config
    if not tt.is_stt_enabled(cfg) or streaming_available(cfg, purpose):
        return False
    if provider is None:
        provider = tt._get_provider(cfg)
    if provider == "none":
        return False
    if provider in LOCAL_PROVIDERS:
        return _streaming_stt_mode(voice_config) != "off"
    return _opted_in(cfg, purpose, voice_config)


def open_preview_session(on_partial: Optional[PartialCallback] = None,
                         stt_config: Optional[dict[str, Any]] = None,
                         purpose: StreamPurpose = "dictation") -> Optional[RetranscribeSession]:
    """Start a re-transcribe preview for the active profile's provider, or None."""
    from speech.transcription import transcriber as tt
    cfg = tt._load_stt_config() if stt_config is None else stt_config
    provider = tt._get_provider(cfg)
    if not preview_available(cfg, purpose, provider=provider):
        return None
    checked = [cfg]

    def still_allowed() -> bool:
        # Re-read per run: the profile may have moved to a provider this preview never admitted.
        checked[0] = tt._load_stt_config() if stt_config is None else stt_config
        return tt._get_provider(checked[0]) == provider and preview_available(checked[0], purpose, provider=provider)

    def transcribe(path: str) -> dict[str, Any]:
        # The session runs this right after a passing still_allowed() on the same worker: transcribe
        # with what that check admitted, not a fresh read a provider switch could land in between.
        # A partial never downloads a model: a guess from the first words may name the wrong language.
        with tt.tinyasr.downloads_off():
            return tt.transcribe_audio(path, source="live_preview", route=(provider, checked[0]))

    session = RetranscribeSession(provider, on_partial, transcribe=transcribe, still_allowed=still_allowed)
    session.start()
    return session
