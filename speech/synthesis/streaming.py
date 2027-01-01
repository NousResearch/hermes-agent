"""Provider-agnostic streaming TTS: sentence text → int16 mono PCM chunk iterator.

``stream_tts_to_speaker`` (``tools.tts_tool``) owns the sentence buffer, sounddevice
output and stop/queue protocol; this module owns the *provider* half so playback
starts on sentence one. True streamers (``StreamingTTSProvider.stream``) wrap chunked
APIs; providers with no chunked API (edge, the default) get per-sentence playback via
the sync ``text_to_speech_tool`` path. Adding a streamer is ``@register("name")`` on
a subclass; the dispatcher, config gate (``tts.<name>.streaming``) and resolver come free.
Plugin ``TTSProvider``s join by declaring ``streams_pcm`` + ``stream_sample_rate``.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, Iterator, List, Optional

from agent.think_scrubber import THINK_TAG_NAMES
from speech.elevenlabs_error import elevenlabs_api_failure
from tools.tool_backend_helpers import NOUS_MANAGED_PROVIDER, read_selection, resolve_openai_audio_api_key
from tools.tts_tool import _get_provider, _load_tts_config
from speech.synthesis import nous_speech, openai_realtime
from speech.synthesis.openai_compatible import (
    DEFAULT_OPENAI_MODEL, MANAGED_OPENAI_TTS_MODELS, _has_openai_audio_backend, _openai_extra_body,
    _resolve_openai_audio_client_config, default_openai_voice, openai_tts_instructions)
from speech.synthesis.plugins import _plugin_pcm_streaming_provider, _plugin_voice_kwargs
from speech.synthesis.providers import DEFAULT_XAI_SAMPLE_RATE

logger = logging.getLogger(__name__)

# Per-sentence PCM byte cap, mirroring the sync providers' 16 MiB bounded-body invariant.
_STREAM_SENTENCE_BYTE_CAP = 16 * 1024 * 1024


def _resolve_key(env_var: str, provider_id: str) -> str:
    """Provider secret lookup (config > env/.env > credential pool); seam over ``tts_tool._resolve_provider_key``.
    ALL streaming-provider key lookups go through here — never bare ``get_env_value``."""
    try:
        from tools.tts_tool import _resolve_provider_key
        return _resolve_provider_key(env_var, provider_id) or ""
    except Exception:
        from hermes_cli.config import get_env_value
        return get_env_value(env_var) or ""


def _gemini_key() -> str:
    return _resolve_key("GEMINI_API_KEY", "gemini") or _resolve_key("GOOGLE_API_KEY", "gemini")


# Interruption latch: a barge-in on a spoken reply marks it; the next turn's submit path takes it
# and prepends SPEECH_INTERRUPTED_NOTE to the model-bound message (API-call local, never
# persisted). The TTL keeps a stale barge from annotating an unrelated message minutes later.
SPEECH_INTERRUPTED_NOTE = "[Note: the user interrupted your previous spoken reply before it finished.]"
_INTERRUPT_TTL_S = 120.0
_interrupted_at: Optional[float] = None


def mark_speech_interrupted() -> None:
    global _interrupted_at
    _interrupted_at = time.monotonic()


def take_speech_interrupted() -> bool:
    """Pop the latch; True when a barge happened within the TTL."""
    global _interrupted_at
    at, _interrupted_at = _interrupted_at, None
    return at is not None and time.monotonic() - at < _INTERRUPT_TTL_S

# Sentence boundary: after .!? followed by whitespace, or a blank line.
SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])(?:\s|\n)|(?:\n\n)")
# Reasoning tags come from the one canonical list (agent.think_scrubber), matched case-insensitively,
# so feed() and flush() strip/cut exactly the tags every other reasoning-hiding surface does.
_THINK_NAMES = "|".join(re.escape(name) for name in THINK_TAG_NAMES)
_THINK_BLOCK_RE = re.compile(rf"<({_THINK_NAMES})[\s>].*?</\1>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(rf"<(?:{_THINK_NAMES})(?=[\s>]|$)", flags=re.IGNORECASE)


class SentenceChunker:
    """Incremental sentence cutter for LLM token deltas, shared by the speaker pipeline and the
    speak-stream WebSocket so every surface cuts speech identically. Strips ``<think>`` blocks (even
    split across deltas) and merges fragments shorter than *min_len* into the following sentence."""

    def __init__(self, min_len: int = 20):
        self.min_len = min_len
        self.buf = ""

    @classmethod
    def from_config(cls, tts_config: dict) -> SentenceChunker:
        """Chunker honouring ``tts.streaming.min_len``. 20 suits English; a CJK opener of 5–7
        characters is a whole clause, so voice setups lower it to speak the first sentence
        alone instead of buffering it behind the second. Floor 1: 0 would emit every boundary."""
        try:
            return cls(min_len=max(1, int((tts_config.get("streaming") or {}).get("min_len", 20))))
        except (AttributeError, TypeError, ValueError):  # non-mapping / non-numeric → default
            return cls()

    def feed(self, delta: str) -> list[str]:
        """Absorb *delta*; return every complete sentence now ready to speak."""
        self.buf = _THINK_BLOCK_RE.sub("", self.buf + delta)
        if _THINK_OPEN_RE.search(self.buf):
            return []  # open think tag — the closing tag may arrive next delta
        out: list[str] = []
        start = 0  # skip boundaries that would leave the head too short
        while m := SENTENCE_BOUNDARY_RE.search(self.buf, start):
            head = self.buf[: m.end()]
            if len(head.strip()) < self.min_len:
                start = m.end()
                continue
            out.append(head)
            self.buf = self.buf[m.end():]
            start = 0
        return out

    def flush(self) -> list[str]:
        """Drain the tail (end-of-text or long-idle flush)."""
        tail, self.buf = _THINK_BLOCK_RE.sub("", self.buf), ""
        if m := _THINK_OPEN_RE.search(tail):
            tail = tail[: m.start()]  # unterminated reasoning block: never speak it
        tail = tail.strip()
        return [tail] if tail else []


class StreamingTTSProvider(ABC):
    """Yields raw int16, little-endian, mono PCM chunks at ``sample_rate`` (built-ins: 24 kHz).

    ``previous_text`` is what the listener heard just before, set by the caller before ``stream()``: a hint for
    continuous tone, never spoken. Providers without an equivalent ignore it.

    ``sample_rate`` is provisional until ``stream()`` has yielded its first chunk: a provider may
    update the instance attribute once the endpoint's real format is known (OpenAI-compatible
    servers advertise it in the response headers), so consumers open their output device or WAV
    header after pulling the first chunk, never at construction.
    """

    sample_rate: int = 24000
    channels: int = 1
    sample_width: int = 2  # bytes/sample (int16)
    previous_text: Optional[str] = None

    def __init__(self, tts_config: dict, section: dict):
        self.tts_config = tts_config
        self.section = section

    @staticmethod
    @abstractmethod
    def available() -> bool:
        """True when this provider's credentials/SDK are usable right now."""

    @abstractmethod
    def stream(self, text: str) -> Iterator[bytes]:
        """Yield PCM chunks for ``text``. Raise on failure (caller logs)."""


_REGISTRY: dict[str, type[StreamingTTSProvider]] = {}


def register(name: str) -> Callable[[type[StreamingTTSProvider]], type[StreamingTTSProvider]]:
    def _wrap(cls: type[StreamingTTSProvider]) -> type[StreamingTTSProvider]:
        _REGISTRY[name] = cls
        return cls
    return _wrap


def _try_instantiate(name: str, tts_config: dict) -> Optional[StreamingTTSProvider]:
    """Construct the registered streamer *name* if it's usable, else None."""
    cls = _REGISTRY.get(name)
    if cls is None or not cls.available():
        return None
    try:
        return cls(tts_config, tts_config.get(name) or {})
    except Exception as exc:  # pragma: no cover - defensive
        logger.debug("streaming provider %s init failed: %s", name, exc)
        return None


# Fallback priority for ``tts.streaming.provider: auto`` — best chunked latency/quality
# first. Deliberately hard-coded (a UX decision); edge is absent (no chunked-PCM API).
_PROVIDER_PRIORITY: list[str] = ["elevenlabs", "gemini", "openai", "xai"]


class _PluginPCMStreamer(StreamingTTSProvider):
    """A plugin ``TTSProvider`` that opted into raw PCM (``streams_pcm``; see
    ``speech.synthesis.plugins._plugin_pcm_streaming_provider``) behind this ABC."""

    def __init__(self, provider: Any, sample_rate: int, tts_config: dict):
        super().__init__(tts_config, tts_config.get(provider.name) or {})
        self._provider, self.sample_rate = provider, sample_rate

    @staticmethod
    def available() -> bool:
        return True  # gated at resolve time, per instance

    def stream(self, text: str) -> Iterator[bytes]:
        yield from _capped(
            self._provider.stream(text, format="pcm", **_plugin_voice_kwargs(self.tts_config)),
            f"plugin streamer {self._provider.name}")


def _plugin_streamer(name: str, tts_config: dict) -> Optional[StreamingTTSProvider]:
    found = _plugin_pcm_streaming_provider(name, tts_config)
    return _PluginPCMStreamer(*found, tts_config) if found is not None else None


def resolve_streaming_provider(
    tts_config: dict, preferred: Optional[str] = None) -> Optional[StreamingTTSProvider]:
    """Return a ready streamer for the *configured* provider, else ``None``.
    ``tts.streaming.provider`` when set: a name pins that exact streamer (``None`` if unusable);
    ``auto`` returns the first usable in ``_PROVIDER_PRIORITY``. Otherwise the configured TTS
    provider (or ``preferred``): ``None`` means "no chunked API" — the dispatcher speaks
    per-sentence via the sync path, preserving the user's chosen voice. We never silently swap
    providers just to get streaming.

    A plugin ``TTSProvider`` that opted into raw PCM (``streams_pcm``) streams here too, after the
    built-ins and under the same rules (a pinned name never substitutes another voice)."""
    pinned = str((tts_config.get("streaming") or {}).get("provider") or "").lower().strip()
    if pinned == "auto":
        for name in _PROVIDER_PRIORITY:
            if (inst := _try_instantiate(name, tts_config)) is not None:
                return inst
        return _plugin_streamer(_get_provider(tts_config), tts_config)
    name = pinned or (preferred or _get_provider(tts_config)).lower().strip()
    return _try_instantiate(name, tts_config) or _plugin_streamer(name, tts_config)


def _capped(chunks: Iterator[bytes], label: str) -> Iterator[bytes]:
    """Pass chunks through, aborting past the per-sentence byte cap (runaway/hostile upstream)."""
    total = 0
    for chunk in chunks:
        total += len(chunk)
        if total > _STREAM_SENTENCE_BYTE_CAP:
            logger.warning("%s exceeded %d bytes for one sentence; truncating", label, _STREAM_SENTENCE_BYTE_CAP)
            return
        yield chunk


@register("elevenlabs")
class ElevenLabsStreamer(StreamingTTSProvider):
    """ElevenLabs chunked HTTP → pcm_24000 (the original reference path)."""

    @staticmethod
    def available() -> bool:
        return bool(_resolve_key("ELEVENLABS_API_KEY", "elevenlabs"))

    def stream(self, text: str) -> Iterator[bytes]:
        from tools.tts_tool import _import_elevenlabs
        from speech.synthesis.providers import (
            DEFAULT_ELEVENLABS_STREAMING_MODEL_ID, DEFAULT_ELEVENLABS_VOICE_ID, _elevenlabs_environment_kwargs,
            elevenlabs_context)
        client = _import_elevenlabs()(
            api_key=_resolve_key("ELEVENLABS_API_KEY", "elevenlabs"), **_elevenlabs_environment_kwargs(self.section),
        )
        model_id = self.section.get("streaming_model_id",
                                    self.section.get("model_id", DEFAULT_ELEVENLABS_STREAMING_MODEL_ID))
        try:
            yield from client.text_to_speech.convert(
                text=text, voice_id=self.section.get("voice_id", DEFAULT_ELEVENLABS_VOICE_ID),
                model_id=model_id, **elevenlabs_context(model_id, self.previous_text), output_format="pcm_24000")
        except Exception as exc:
            raise elevenlabs_api_failure("ElevenLabs TTS", exc) from exc


def _openai_config_api_key() -> str:
    """Return ``tts.openai.api_key`` from config.yaml, or empty string."""
    try:
        return (_load_tts_config().get("openai") or {}).get("api_key") or ""
    except Exception:
        return ""


_WAV_MAX_HEADER_BYTES = 64 * 1024
_WAV_FORMAT_PCM = 1
_WAV_FORMAT_EXTENSIBLE = 0xFFFE
_WAV_SUBTYPE_PCM_GUID = b"\x01\x00\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
_WAV_UNKNOWN_DATA_SIZE = 0xFFFFFFFF


def _parse_wav_fmt(fmt: bytes) -> tuple[int, int]:
    """Validate a WAV ``fmt `` chunk and return ``(sample_rate, channels)`` for 16-bit PCM."""
    import struct

    if len(fmt) < 16:
        raise ValueError(f"Unsupported WAV response: truncated fmt chunk ({len(fmt)} bytes)")
    audio_format, channels, sample_rate, _byte_rate, _block_align, bits_per_sample = struct.unpack_from(
        "<HHIIHH", fmt, 0
    )
    if audio_format == _WAV_FORMAT_EXTENSIBLE:
        if len(fmt) < 40 or fmt[24:40] != _WAV_SUBTYPE_PCM_GUID:
            raise ValueError("Unsupported WAV response: extensible format is not PCM")
        audio_format = _WAV_FORMAT_PCM
    if audio_format != _WAV_FORMAT_PCM or bits_per_sample != 16:
        raise ValueError(
            f"Unsupported WAV response: expected 16-bit PCM (got format={audio_format}, bits={bits_per_sample})"
        )
    if channels < 1 or sample_rate <= 0:
        raise ValueError(
            f"Unsupported WAV response: invalid channels={channels} or sample_rate={sample_rate}"
        )
    return sample_rate, channels


def _downmix_int16_to_mono(data: bytes, channels: int) -> bytes:
    """Average interleaved signed 16-bit LE frames into mono signed 16-bit LE."""
    import array
    import sys

    samples = array.array("h")
    samples.frombytes(data)
    if sys.byteorder != "little":
        samples.byteswap()
    mono = array.array(
        "h",
        (sum(samples[i : i + channels]) // channels for i in range(0, len(samples), channels)),
    )
    if sys.byteorder != "little":
        mono.byteswap()
    return mono.tobytes()


def _unwrap_wav_pcm_stream(
    chunks: Iterator[bytes],
    on_sample_rate: Callable[[int], None],
    *,
    max_header_bytes: int = _WAV_MAX_HEADER_BYTES,
) -> Iterator[bytes]:
    """Pass raw PCM through unchanged; unwrap RIFF/WAVE containers to 16-bit mono PCM.

    Some OpenAI-compatible servers ignore ``response_format=pcm`` and answer with a WAV
    container (e.g. LocalAI returns 22050 Hz ``audio/wav``). Sniffing the first 12 bytes
    avoids playing the RIFF header as samples and invokes ``on_sample_rate`` with the
    container's real rate before yielding the first PCM byte.
    """
    import struct

    it = iter(chunks)
    buf = bytearray()
    while len(buf) < 12:
        try:
            chunk = next(it)
        except StopIteration:
            if buf:
                yield bytes(buf)
            return
        if chunk:
            buf.extend(chunk)

    if buf[:4] != b"RIFF" or buf[8:12] != b"WAVE":
        yield bytes(buf)
        yield from it
        return

    del buf[:12]
    header_bytes = 12
    fmt_info: Optional[tuple[int, int]] = None
    data_remaining: Optional[int] = None

    def _fill(need: int) -> bool:
        while len(buf) < need:
            if header_bytes + (need - len(buf)) > max_header_bytes:
                raise ValueError("Unsupported WAV response: header exceeds size limit")
            try:
                chunk = next(it)
            except StopIteration:
                return False
            if chunk:
                buf.extend(chunk)
        return True

    while data_remaining is None:
        if header_bytes > max_header_bytes:
            raise ValueError("Unsupported WAV response: header exceeds size limit")
        if not _fill(8):
            raise ValueError("Unsupported WAV response: truncated before data chunk")
        chunk_id = bytes(buf[:4])
        chunk_size = struct.unpack_from("<I", buf, 4)[0]
        del buf[:8]
        header_bytes += 8
        if chunk_id == b"data":
            if fmt_info is None:
                raise ValueError("Unsupported WAV response: data chunk before fmt chunk")
            if chunk_size != _WAV_UNKNOWN_DATA_SIZE:
                data_remaining = chunk_size
            break
        padded_size = chunk_size + (chunk_size & 1)
        if header_bytes + padded_size > max_header_bytes:
            raise ValueError("Unsupported WAV response: header exceeds size limit")
        if chunk_id == b"fmt ":
            if not _fill(padded_size):
                raise ValueError("Unsupported WAV response: truncated fmt chunk")
            fmt_info = _parse_wav_fmt(bytes(buf[:chunk_size]))
            del buf[:padded_size]
            header_bytes += padded_size
        else:
            skip = padded_size
            while skip > 0:
                if buf:
                    take = min(skip, len(buf))
                    del buf[:take]
                    skip -= take
                    header_bytes += take
                else:
                    try:
                        nxt = next(it)
                    except StopIteration:
                        raise ValueError("Unsupported WAV response: truncated chunk before data")
                    if nxt:
                        buf.extend(nxt)

    sample_rate, channels = fmt_info
    on_sample_rate(sample_rate)

    frame_bytes = channels * 2
    carry = bytearray()

    def _emit(payload: bytes) -> Optional[bytes]:
        if not payload:
            return None
        if channels == 1:
            return payload
        carry.extend(payload)
        usable = len(carry) - (len(carry) % frame_bytes)
        if usable == 0:
            return None
        out = _downmix_int16_to_mono(bytes(carry[:usable]), channels)
        del carry[:usable]
        return out

    def _take(chunk: bytes) -> Optional[bytes]:
        nonlocal data_remaining
        if not chunk:
            return None
        if data_remaining is None:
            return chunk
        if data_remaining <= 0:
            return None
        take = min(len(chunk), data_remaining)
        data_remaining -= take
        return chunk[:take]

    if buf:
        first = _emit(_take(bytes(buf)) or b"")
        del buf[:]
        if first:
            yield first
        if data_remaining == 0:
            return

    for chunk in it:
        if not chunk:
            continue
        piece = _take(chunk)
        if piece is None:
            return
        out = _emit(piece)
        if out:
            yield out
        if data_remaining == 0:
            return


def _sample_rate_from_headers(headers) -> Optional[int]:
    """Rate an OpenAI-compatible TTS endpoint advertises: ``X-Audio-Sample-Rate`` (the convention
    local servers use) or ``rate=`` in ``Content-Type`` (``audio/pcm; rate=44100``); None if absent."""
    if not headers:
        return None
    raw = headers.get("x-audio-sample-rate")
    if raw is None:
        m = re.search(r"(?:^|[;\s])rate\s*=\s*(\d+)", str(headers.get("content-type") or ""), re.IGNORECASE)
        raw = m.group(1) if m else None
    try:
        rate = int(str(raw).strip())
    except (TypeError, ValueError):
        return None
    return rate if rate > 0 else None


@register("openai")
class OpenAIStreamer(StreamingTTSProvider):
    """OpenAI speech with ``response_format=pcm`` (OpenAI itself: 24 kHz mono int16).

    Compatible servers may emit another rate: ``tts.openai.pcm_sample_rate`` sets the expected
    rate up front and a rate reported by the response (``X-Audio-Sample-Rate`` / Content-Type
    ``rate=``) overrides it before the first chunk is yielded (#76466).
    """

    def __init__(self, tts_config: dict, section: dict):
        super().__init__(tts_config, section)
        configured = section.get("pcm_sample_rate", self.sample_rate)
        if isinstance(configured, bool) or not isinstance(configured, (int, float, str)) \
                or not str(configured).strip().isdigit() or int(str(configured).strip()) <= 0:
            logger.warning("Invalid tts.openai.pcm_sample_rate %r; using %d Hz", configured, self.sample_rate)
        else:
            self.sample_rate = int(str(configured).strip())

    @staticmethod
    def available() -> bool:
        if read_selection("tts") == NOUS_MANAGED_PROVIDER:
            return _has_openai_audio_backend()
        return bool(_openai_config_api_key() or resolve_openai_audio_api_key())

    def stream(self, text: str) -> Iterator[bytes]:
        from openai import OpenAI
        from hermes_cli.config import get_env_value
        model = self.section.get("model", DEFAULT_OPENAI_MODEL)
        if read_selection("tts") == NOUS_MANAGED_PROVIDER:
            # Keep the rotating gateway token paired with its own origin, never a direct override.
            api_key, base_url, managed = _resolve_openai_audio_client_config()
            if managed and model not in MANAGED_OPENAI_TTS_MODELS:
                model = DEFAULT_OPENAI_MODEL
        else:
            managed = False
            api_key = self.section.get("api_key") or resolve_openai_audio_api_key()
            base_url = self.section.get("base_url") or get_env_value("OPENAI_BASE_URL") or None
        if managed and nous_speech.has_moved(model):
            yield from self._nous_speech(text, model, base_url)
            return
        realtime_model = openai_realtime.realtime_model_for(model, api_key, base_url)
        if realtime_model is None:
            try:
                yield from self._speech_api(OpenAI(api_key=api_key, base_url=base_url), text, model, base_url, managed)
                return
            except Exception as exc:  # a refusal arrives before the first chunk, so nothing is spoken twice
                if managed and nous_speech.note_refused(exc, model):
                    yield from self._nous_speech(text, model, base_url)
                    return
                if not openai_realtime.note_retired(exc, model, api_key, base_url):
                    raise
                realtime_model = openai_realtime.REALTIME_SPEECH_MODEL
        self.sample_rate = openai_realtime.REALTIME_SAMPLE_RATE
        yield from _capped(openai_realtime.stream_realtime_pcm(
            text, api_key=api_key, base_url=base_url, model=realtime_model,
            voice=self.section.get("voice") or default_openai_voice(model, base_url, is_managed=managed),
            speed=float(self.section.get("speed", self.tts_config.get("speed", 1.0))),
            instructions=str(self.section.get("instructions") or "").strip()), "OpenAI realtime TTS")

    def _nous_speech(self, text: str, model: str, base_url: Optional[str]) -> Iterator[bytes]:
        voice = self.section.get("voice") or default_openai_voice(model, base_url, is_managed=True)
        self.sample_rate, pcm = nous_speech.speak_pcm(text, voice)
        step = self.sample_rate // 5  # 100 ms of int16: playback checks for an interruption between chunks
        step += step % 2
        yield from _capped((pcm[i:i + step] for i in range(0, len(pcm), step)), "Nous speech")

    def _speech_api(self, client: Any, text: str, model: str, base_url: Optional[str], managed: bool) -> Iterator[bytes]:
        extra: dict = {"extra_body": body} if (body := _openai_extra_body(self.section)) else {}
        if managed:
            extra["extra_headers"] = {"x-idempotency-key": str(uuid.uuid4())}
        if instructions := openai_tts_instructions(self.section, model):
            extra["instructions"] = instructions
        if managed:
            speed = float(self.section.get("speed", self.tts_config.get("speed", 1.0)))
            if speed != 1.0:
                extra["speed"] = max(0.25, min(4.0, speed))
        with client.audio.speech.with_streaming_response.create(
            model=model, voice=self.section.get("voice") or default_openai_voice(model, base_url, is_managed=managed),
            input=text, response_format="pcm", **extra,
        ) as response:
            # Runs on the first next(), before any audio is yielded, so consumers reading
            # ``sample_rate`` after the first chunk open their device at the endpoint's rate.
            rate = _sample_rate_from_headers(getattr(response, "headers", None))
            if managed and rate is None:
                self.sample_rate = type(self).sample_rate
            if rate is not None and rate != self.sample_rate:
                logger.info("TTS endpoint reports %d Hz PCM (expected %d Hz); honoring it", rate, self.sample_rate)
                self.sample_rate = rate
            def _set_rate(wav_rate: int) -> None:
                if wav_rate != self.sample_rate:
                    logger.info(
                        "TTS endpoint returned %d Hz WAV for response_format=pcm (expected %d Hz); unwrapping it",
                        wav_rate, self.sample_rate,
                    )
                    self.sample_rate = wav_rate

            yield from _capped(
                _unwrap_wav_pcm_stream(response.iter_bytes(), _set_rate),
                "OpenAI streaming TTS",
            )


@register("gemini")
class GeminiStreamer(StreamingTTSProvider):
    """Gemini ``streamGenerateContent?alt=sse`` → SSE feed of base64 PCM chunks (24 kHz), bounded streamed body.

    Salvaged from PR #47588 (@Cdddo) and rebased onto the post-campaign infrastructure: credentials via the
    provider-secret resolver, requests (not httpx) with a bounded streamed body, and main's provider ABC.
    """

    @staticmethod
    def available() -> bool:
        return bool(_gemini_key())

    def stream(self, text: str) -> Iterator[bytes]:
        import base64
        import json as _json
        import requests
        from speech.synthesis.providers import (
            DEFAULT_GEMINI_TTS_BASE_URL, DEFAULT_GEMINI_TTS_MODEL, DEFAULT_GEMINI_TTS_VOICE)
        from hermes_cli.config import get_env_value
        api_key = _gemini_key()
        model = str(self.section.get("model", DEFAULT_GEMINI_TTS_MODEL)).strip() or DEFAULT_GEMINI_TTS_MODEL
        voice = str(self.section.get("voice", DEFAULT_GEMINI_TTS_VOICE)).strip() or DEFAULT_GEMINI_TTS_VOICE
        from agent.gemini_urls import normalize_gemini_base_url
        base_url = normalize_gemini_base_url(
            self.section.get("base_url") or get_env_value("GEMINI_BASE_URL") or DEFAULT_GEMINI_TTS_BASE_URL,
        )
        payload = {
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}}}}
        url = f"{base_url}/models/{model}:streamGenerateContent"

        def _sse_chunks() -> Iterator[bytes]:
            with requests.post(
                url, params={"alt": "sse"}, headers={"x-goog-api-key": api_key},
                json=payload, timeout=60, stream=True,
            ) as response:
                response.raise_for_status()
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    try:
                        parts = _json.loads(line[len("data: "):])["candidates"][0]["content"]["parts"]
                    except (ValueError, KeyError, IndexError, TypeError):
                        continue
                    for part in parts:
                        b64 = (part.get("inlineData") or part.get("inline_data") or {}).get("data", "")
                        if not b64:
                            continue
                        try:
                            yield base64.b64decode(b64)
                        except (ValueError, TypeError) as exc:
                            logger.warning("Gemini SSE: bad base64 audio: %s", exc)

        yield from _capped(_sse_chunks(), "Gemini streaming TTS")


# Bounded like SpeakerPipeline's _CHUNK_QUEUE_MAX: the pump waits for the consumer instead of
# buffering up to the full byte cap.
_XAI_QUEUE_MAX = 64


def _put_unless_stopped(q, item, stop, poll_s: float = 0.1) -> bool:
    """Put *item* on bounded *q*, giving up once *stop* is set; False when dropped."""
    import queue

    while not stop.is_set():
        try:
            q.put(item, timeout=poll_s)
            return True
        except queue.Full:
            continue
    return False


@register("xai")
class XAIStreamer(StreamingTTSProvider):
    """xAI WebSocket TTS → base64 PCM ``audio.delta`` frames (24 kHz mono int16).

    Salvaged from PR #47588 (@Cdddo) and rewritten against the real wire
    protocol: voice/language/codec/sample_rate ride in the URL query string
    (the server 400s the bare path at handshake), the client sends
    ``text.delta`` + ``text.done``, and the server streams JSON
    ``audio.delta`` envelopes (base64 PCM in ``delta``) until ``audio.done``.
    Credentials route through ``resolve_xai_http_credentials`` (XAI_API_KEY
    first, OAuth as fallback), same as the sync ``_generate_xai_tts`` path. The async WS
    loop runs on a background thread feeding a queue, so ``stream()`` yields
    chunks as they arrive and works from sync CLI code and from gateway
    adapters that already run an event loop.
    """

    sample_rate = DEFAULT_XAI_SAMPLE_RATE

    _RECV_TIMEOUT_S = 60  # a sentence of TTS should never gap this long

    @staticmethod
    def available() -> bool:
        try:
            from hermes_cli.auth_xai import resolve_xai_http_credentials  # health: allow PLC0415 -- inside the try: an auth failure reads as xAI unavailable
            # Same ordering as the sync path: the subscription OAuth bearer
            # authorizes but 403s on metered TTS, so an explicit key wins (#87045).
            return bool(str(resolve_xai_http_credentials(prefer_api_key=True).get("api_key") or "").strip())
        except Exception:
            return False

    def stream(self, text: str) -> Iterator[bytes]:
        # The per-sentence byte cap is enforced once, pump-side (``_pump``), before enqueueing.
        yield from self._queued_frames(text)

    # -- async→sync bridge -------------------------------------------------

    def _queued_frames(self, text: str) -> Iterator[bytes]:
        """Yield PCM chunks as the WS delivers them, on a pump thread.

        The thread owns a fresh event loop, so ``asyncio.run`` never fights
        a loop the caller is already running (gateway adapters are async).
        Exceptions from the pump are re-raised on the consumer side so the
        caller's "raise on failure" contract holds.

        The byte budget is enforced in the pump before each enqueue (see
        ``_pump``); the queue is bounded and every put polls ``stop``, so a
        consumer that stops early makes the pump close the socket instead of
        blocking on (or piling PCM into) a queue nobody drains.
        """
        import asyncio
        import queue
        import threading
        from contextvars import copy_context

        q: queue.Queue[object] = queue.Queue(maxsize=_XAI_QUEUE_MAX)
        done = object()
        stop = threading.Event()

        def _pump_thread() -> None:
            try:
                asyncio.run(self._pump(text, q, stop))
            except BaseException as exc:  # hand failures to the consumer
                _put_unless_stopped(q, exc, stop)
            finally:
                _put_unless_stopped(q, done, stop)

        threading.Thread(
            target=copy_context().run, args=(_pump_thread,), name="xai-tts-pump", daemon=True
        ).start()
        try:
            while True:
                item = q.get()
                if item is done:
                    return
                if isinstance(item, BaseException):
                    raise item
                yield item
        finally:
            # Generator closed early (cap, playback failure, caller dropped
            # it): stop the pump at its next frame.
            stop.set()

    async def _pump(self, text: str, q, stop) -> None:
        import asyncio
        import base64
        import json as _json
        from urllib.parse import urlencode

        import websockets

        from speech.synthesis.providers import DEFAULT_XAI_LANGUAGE, DEFAULT_XAI_VOICE_ID
        from hermes_cli.auth_xai import resolve_xai_http_credentials  # health: allow PLC0415 -- call-time import keeps the auth stack off this module's import path
        api_key = str(resolve_xai_http_credentials(prefer_api_key=True).get("api_key") or "").strip()
        if not api_key:
            raise RuntimeError("No xAI credentials for streaming TTS")
        voice = str(self.section.get("voice_id", DEFAULT_XAI_VOICE_ID)).strip() or DEFAULT_XAI_VOICE_ID
        language = str(self.section.get("language", DEFAULT_XAI_LANGUAGE)).strip() or DEFAULT_XAI_LANGUAGE
        base = str(
            self.section.get("streaming_url") or "wss://api.x.ai/v1/tts"
        ).strip()
        params = urlencode({
            "voice": voice,
            "language": language,
            "codec": "pcm",
            "sample_rate": self.sample_rate,
        })
        sep = "&" if "?" in base else "?"
        ws_url = f"{base}{sep}{params}"

        async with websockets.connect(
            ws_url, additional_headers={"Authorization": f"Bearer {api_key}"}
        ) as ws:
            await ws.send(_json.dumps({"type": "text.delta", "delta": text}))
            await ws.send(_json.dumps({"type": "text.done"}))
            enqueued = 0
            while True:
                try:
                    message = await asyncio.wait_for(
                        ws.recv(), timeout=self._RECV_TIMEOUT_S
                    )
                except TimeoutError:
                    raise RuntimeError(f"xAI streaming TTS: no audio for {self._RECV_TIMEOUT_S}s")
                except websockets.exceptions.ConnectionClosedOK:
                    return  # clean close, with or without audio.done
                except websockets.exceptions.ConnectionClosedError as exc:
                    raise RuntimeError(f"xAI WS closed mid-stream: {exc}") from exc
                if isinstance(message, (bytes, bytearray, memoryview)):
                    continue  # the server speaks JSON; binary is not expected
                try:
                    envelope = _json.loads(message)
                except (ValueError, TypeError):
                    continue
                msg_type = envelope.get("type")
                if msg_type == "audio.delta":
                    b64 = envelope.get("delta") or ""
                    if b64:
                        pcm = base64.b64decode(b64)
                        enqueued += len(pcm)
                        if enqueued > _STREAM_SENTENCE_BYTE_CAP:
                            # The single per-sentence byte-budget check,
                            # BEFORE enqueueing, so a runaway upstream
                            # never piles decoded PCM into the queue.
                            # Returning exits the context manager, which
                            # closes the socket — we stop reading upstream.
                            logger.warning(
                                "xAI streaming TTS exceeded %d bytes for one "
                                "sentence; closing upstream",
                                _STREAM_SENTENCE_BYTE_CAP,
                            )
                            return
                        if not _put_unless_stopped(q, pcm, stop):
                            # Consumer went away (playback failure, caller
                            # dropped it): close and stop reading rather
                            # than blocking on a queue nobody drains.
                            return
                elif msg_type == "audio.done":
                    return
                elif msg_type == "error":
                    detail = (
                        envelope.get("message") or envelope.get("error") or envelope
                    )
                    raise RuntimeError(f"xAI streaming TTS error: {detail}")
