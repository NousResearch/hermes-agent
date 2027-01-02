"""Grok Voice for the CLI and Discord voice channels: the Python client of the Grok Voice engine.

The Desktop drives Grok Voice from the renderer (``apps/desktop/src/lib/grok-live.ts``); surfaces
that own their audio in Python (``/voice on`` in the interactive CLI, a Discord voice channel)
use this client instead. Both sides speak to the same engine, ``speech.voice.grok_live``: it
resolves the profile's xAI credential, mints the short-lived client secret and builds the
``session.update`` (shared persona, the ``ask_hermes`` / ``steer_hermes`` / ``cancel_hermes``
hand-off tools, VAD, audio formats), so the persona and the delegation contract are the same on
every surface. This module owns the transport: the WebSocket, 16 kHz PCM16 microphone frames, 24 kHz
PCM16 playback with barge-in flush, reconnects, the idle pause, and Hermes' replies spoken with
``force_message`` (exact text, queued so one never cuts off another).

The microphone and the speaker are injected per surface (``mic_factory``,
``playout_sink_factory``); the defaults are the local sounddevice devices. Heavy dependencies
(websockets, sounddevice, numpy) import lazily: voice is an optional extra.

From Jaaneek's realtime session in #163685.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import queue
import re
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Literal, Optional

from agent.memory_provider import spawn_context_thread
from hermes_cli.version_info import hermes_user_agent
from speech.voice import grok_live
from speech.voice.live_engines import normalize_voice_chat_mode
from speech.voice.live_policy import MissingLiveCredential, greeting_text
from utils.env import is_truthy_value

logger = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = grok_live.INPUT_SAMPLE_RATE
OUTPUT_SAMPLE_RATE = grok_live.OUTPUT_SAMPLE_RATE
FRAME_MS = 100  # xAI guidance: ~100 ms per append
FRAME_SAMPLES = INPUT_SAMPLE_RATE * FRAME_MS // 1000
# After the last delay fails the session goes "dead" (the surface falls back).
RECONNECT_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
_PREBUFFER_MAX_FRAMES = 20
# A connection that stays up at least this long resets the reconnect budget.
_STABLE_CONNECTION_S = 5.0
# A response we asked for that the server never acknowledges (dropped) must not hold the slot.
_RESPONSE_ACK_S = 2.5
# After the user stops talking the server answers them first; deferred work waits this long for it.
_USER_TURN_SETTLE_S = 1.5
# A response whose transcript has fewer words than this did not acknowledge the hand-off.
SPOKEN_ACK_MIN_WORDS = 2
# 408 (timeout) and 429 (rate limit) clear up on their own; any other 4xx is the request itself
# (xAI answers a bad API key with 400, not 401).
_RETRYABLE_CLIENT_STATUSES = frozenset({408, 429})

WakeNamePolicy = Literal["auto", "true", "false"]
_WAKE_NAME_ALIASES = {"always": "true", "never": "false", "on": "true", "off": "false"}


class GrokVoiceError(RuntimeError):
    """The Grok Voice session cannot be started."""


class GrokVoiceRejected(GrokVoiceError):
    """xAI refused the session (no or bad credential, a refused mint or connection): redialling
    with the same request cannot help, so the session gives up at once instead of backing off."""


def _wake_name_policy(raw: Any) -> WakeNamePolicy:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    policy = str(raw or "auto").strip().lower()
    policy = _WAKE_NAME_ALIASES.get(policy, policy)
    return policy if policy in ("auto", "true", "false") else "auto"


def _number(raw: Any, default: float, accept: Callable[[float], bool]) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    value = float(raw)
    return value if math.isfinite(value) and accept(value) else default


@dataclass(frozen=True)
class GrokVoiceSurfaceConfig:
    """The surface-side ``voice`` settings, parsed once. The engine-side ones (model, voice,
    instructions, credentials) stay in ``voice.grok_live`` and are read by ``speech.voice.grok_live``."""

    voice: dict  # the profile's whole ``voice:`` section, handed to the engine at every mint
    full_duplex: bool = False  # voice.grok_live.full_duplex: mic stays hot while the voice speaks
    barge_in: bool = True  # voice.barge_in
    barge_multiplier: float = 3.0  # voice.barge_in_threshold_multiplier
    idle_pause_seconds: float = 120.0  # voice.grok_live.idle_pause_seconds; 0 disables
    discord: bool = False  # voice.grok_live.discord
    require_wake_name: WakeNamePolicy = "auto"  # voice.grok_live.require_wake_name
    wake_names: tuple[str, ...] = ()  # voice.grok_live.wake_names
    discord_text_mirror: bool = False  # voice.grok_live.discord_text_mirror


def load_surface_config(voice_cfg: Any) -> GrokVoiceSurfaceConfig:
    voice = voice_cfg if isinstance(voice_cfg, dict) else {}
    raw_section = voice.get("grok_live")
    section: dict = raw_section if isinstance(raw_section, dict) else {}
    names = section.get("wake_names")
    return GrokVoiceSurfaceConfig(
        voice=voice,
        full_duplex=is_truthy_value(section.get("full_duplex"), default=False),
        barge_in=is_truthy_value(voice.get("barge_in"), default=True),
        barge_multiplier=_number(voice.get("barge_in_threshold_multiplier"), 3.0, lambda m: m > 1.0),
        idle_pause_seconds=_number(section.get("idle_pause_seconds"), 120.0, lambda s: s >= 0),
        discord=is_truthy_value(section.get("discord"), default=False),
        require_wake_name=_wake_name_policy(section.get("require_wake_name", "auto")),
        wake_names=tuple(str(n).strip() for n in names if str(n).strip())[:16] if isinstance(names, list) else (),
        discord_text_mirror=is_truthy_value(section.get("discord_text_mirror"), default=False),
    )


def cli_grok_voice_selected(voice_cfg: Any) -> bool:
    """True when ``/voice on`` should run Grok Voice: ``voice.voice_chat_mode`` names it. ``auto``
    stays on the chained pipeline in the CLI, so an upgrade never starts a metered live call."""
    voice = voice_cfg if isinstance(voice_cfg, dict) else {}
    return normalize_voice_chat_mode(voice.get("voice_chat_mode")) == "grok-live"


def check_requirements(voice_cfg: Any, *, require_local_audio: bool = True,
                       check_credential: bool = True) -> tuple[bool, str]:
    """``(ok, detail)``: the packages (and, unless ``check_credential`` is off, the xAI credential)
    Grok Voice needs. Never raises."""
    try:
        import websockets.sync.client
        if require_local_audio:
            import numpy
            from tools.tts_tool import _import_sounddevice
            _import_sounddevice()
    except ImportError:
        return False, "websockets/sounddevice/numpy not installed (pip install 'hermes-agent[voice]')"
    except OSError as exc:  # PortAudio missing, or installed with no reachable audio backend
        return False, f"no local audio: {exc}"
    if not check_credential:
        return True, ""
    try:
        status = grok_live.grok_live_status(voice_cfg if isinstance(voice_cfg, dict) else {})
    except Exception as exc:  # a readiness probe reports a broken credential store, never raises
        logger.debug("Grok Voice readiness check failed", exc_info=True)
        return False, f"xAI credential check failed: {exc}"
    if not status.get("available"):
        return False, str(status.get("reason") or grok_live.NO_CREDENTIAL_REASON)
    return True, ""


def _refusal_status(exc: BaseException) -> Optional[int]:
    status = getattr(exc, "status", None)
    if isinstance(status, int):
        return status
    match = re.search(r"\((\d{3})\)", str(exc))
    return int(match.group(1)) if match else None


def _is_permanent(status: Optional[int]) -> bool:
    return status is not None and 400 <= status < 500 and status not in _RETRYABLE_CLIENT_STATUSES


def _default_connect(url: str, token: str) -> Any:
    """Open the realtime socket with the minted client secret (the same subprotocol the
    Desktop renderer uses, since browsers cannot set upgrade headers)."""
    from websockets.exceptions import InvalidStatus  # lazy: optional voice extra
    from websockets.sync.client import connect
    from websockets.typing import Subprotocol

    try:
        return connect(url, subprotocols=[Subprotocol(f"xai-client-secret.{token}")],
                       additional_headers={"User-Agent": hermes_user_agent("Hermes-Agent")},
                       open_timeout=10, max_size=2**22)
    except InvalidStatus as exc:
        status = exc.response.status_code
        if not _is_permanent(status):
            raise
        body = bytes(exc.response.body or b"").decode("utf-8", "replace")[:300]
        raise GrokVoiceRejected(f"xAI rejected the realtime connection (HTTP {status}): {body}") from exc


def _close_quietly(resource: Any, what: str) -> None:
    """Close a mic, socket or sink during teardown; surfaces inject their own, so a failure is
    logged and the rest of the teardown still runs."""
    try:
        resource.close()
    except Exception:
        logger.debug("Grok Voice %s close failed", what, exc_info=True)


def _poll(callback: Callable[[], Any], fallback: bool, what: str) -> bool:
    try:
        return bool(callback())
    except Exception:
        logger.debug("Grok Voice %s callback failed", what, exc_info=True)
        return fallback


def _sink_pending(sink: Any) -> bool:
    """True while a buffering sink (the Discord mixer) still holds audio it was given."""
    pending = getattr(sink, "pending", None)
    return pending is not None and _poll(pending, False, "playout sink pending")


class _SounddevicePlayoutSink:
    """Default speaker: local output at 24 kHz mono int16, marked in ``speech.voice.mode``'s
    audio-output refcount so the CLI's gate, idle and barge logic see it like any playback."""

    def __init__(self):
        import numpy as np  # lazy: optional voice extra
        import sounddevice as sd

        from speech.voice.mode import mark_audio_output_active

        self._np = np
        self._stream_error = sd.PortAudioError
        self._mark = mark_audio_output_active
        self._stream = sd.OutputStream(samplerate=OUTPUT_SAMPLE_RATE, channels=1, dtype="int16")
        self._stream.start()

    def write(self, chunk: bytes) -> None:
        self._stream.write(self._np.frombuffer(chunk, dtype=self._np.int16))

    def set_active(self, active: bool) -> None:
        self._mark(active)

    def close(self) -> None:
        try:
            self._stream.stop()
            self._stream.close()
        except self._stream_error:
            logger.debug("Grok Voice speaker close failed", exc_info=True)


@dataclass
class _HeardItem:
    """An assistant audio item on its way out: each chunk handed to the speaker (its start on the
    playout clock and its length, seconds) and how many chunks still wait in the queue."""

    item_id: str
    content_index: int
    chunks: list[tuple[float, float]]
    queued: int = 0

    def end(self) -> float:
        return self.chunks[-1][0] + self.chunks[-1][1] if self.chunks else 0.0

    def unfinished(self, now: float) -> bool:
        return self.queued > 0 or now < self.end()

    def heard_ms(self, now: float) -> int:
        """Milliseconds heard by ``now``: gaps between chunks (an underrun) are not audio."""
        return round(1000 * sum(min(max(0.0, now - at), length) for at, length in self.chunks))


class _HeardLedger:
    """Which assistant audio the user actually heard, per item (the Desktop's ``heardMs``,
    grok-live.ts). A barge-in cuts each unfinished item at its heard length with
    ``conversation.item.truncate``, so the model's memory holds only what was said aloud; an item
    still queued was heard for zero ms. Thread-safe: audio arrives on the receive thread and is
    played on the playout thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: list[_HeardItem] = []
        self._play_head = 0.0

    def queued(self, item_id: str, content_index: int, now: float) -> None:
        if not item_id:
            return
        with self._lock:
            tail = self._items[-1] if self._items else None
            # Items heard in full need no truncation, except the one this chunk continues after an
            # underrun: its heard prefix still counts toward where a barge-in cuts it.
            self._items = [item for item in self._items
                           if item.unfinished(now) or (item is tail and item.item_id == item_id)]
            if not self._items or self._items[-1].item_id != item_id:
                self._items.append(_HeardItem(item_id, content_index, []))
            self._items[-1].queued += 1

    def played(self, item_id: str, seconds: float, now: float) -> None:
        """A chunk goes to the speaker: it starts once the audio ahead of it has played."""
        with self._lock:
            at = max(now, self._play_head)
            self._play_head = at + seconds
            item = next((i for i in reversed(self._items) if i.item_id == item_id), None) if item_id else None
            if item is not None and item.queued > 0:
                item.queued -= 1
                item.chunks.append((at, seconds))

    def cut(self, now: float) -> list[_HeardItem]:
        """Forget everything queued or playing; the unfinished items, to truncate at ``heard_ms``."""
        with self._lock:
            items, self._items, self._play_head = self._items, [], 0.0
        return [item for item in items if item.unfinished(now)]


class _SounddeviceMic:
    """Default microphone: 16 kHz mono int16 InputStream → frame callback."""

    def __init__(self, on_frame: Callable[[bytes], None]):
        import sounddevice as sd  # lazy: optional voice extra

        def _callback(indata, frames, _time, status):
            if status:
                logger.debug("Grok Voice mic status: %s", status)
            on_frame(bytes(indata.tobytes()))

        self._stream = sd.InputStream(samplerate=INPUT_SAMPLE_RATE, channels=1, dtype="int16",
                                      blocksize=FRAME_SAMPLES, callback=_callback)
        self._stream.start()

    def close(self) -> None:
        try:
            self._stream.stop()
        finally:
            self._stream.close()


class _CompletedToolCalls:
    """Which function calls may run: only those whose item finished ``completed``. A call in a
    response the user interrupted ends ``cancelled``/``incomplete`` and must not start work. The
    completed item arrives as ``response.output_item.done``; the response's own terminal status
    settles calls known only from ``response.function_call_arguments.done``. Each call id runs at
    most once. The Python twin of the Desktop's ``CompletedToolCalls`` (``grok-live.ts``); every
    method runs on the session's receive thread."""

    _FINISHED_KEEP = 64

    def __init__(self, run: Callable[[dict], None]):
        self._run = run
        self._pending: dict[str, tuple[dict, str]] = {}  # call_id -> (call, response_id)
        self._settled: set[str] = set()
        self._finished: dict[str, str] = {}  # response_id -> terminal status

    def reset(self) -> None:
        """A new connection: calls of the old one never complete."""
        self._pending.clear()
        self._finished.clear()

    def arguments_done(self, call: dict, response_id: str) -> None:
        call_id = str(call.get("call_id") or "")
        if not call_id or call_id in self._settled:
            return
        status = self._finished.get(response_id) if response_id else None
        if status is not None:
            self._settle(call, status)
        else:
            self._pending[call_id] = (call, response_id)

    def item_done(self, item: Any) -> None:
        if not isinstance(item, dict) or item.get("type") != "function_call":
            return
        call_id = str(item.get("call_id") or "")
        if call_id and call_id not in self._settled:
            stashed = self._pending.get(call_id, ({}, ""))[0]
            self._settle({**stashed, **item}, str(item.get("status") or ""))

    def response_done(self, response_id: str, status: str, output: Any) -> None:
        if response_id:
            self._finished[response_id] = status
            while len(self._finished) > self._FINISHED_KEEP:
                self._finished.pop(next(iter(self._finished)))
        for item in output if isinstance(output, list) else ():
            if isinstance(item, dict) and item.get("type") == "function_call":
                call_id = str(item.get("call_id") or "")
                if call_id and call_id not in self._settled:
                    stashed = self._pending.get(call_id, ({}, ""))[0]
                    self._settle({**stashed, **item}, str(item.get("status") or status))
        for call_id, (call, owner) in list(self._pending.items()):
            if not owner or owner == response_id:
                self._settle(call, status)

    def _settle(self, call: dict, status: str) -> None:
        call_id = str(call.get("call_id") or "")
        self._settled.add(call_id)
        self._pending.pop(call_id, None)
        if status == "completed":
            self._run(call)


def _response_of(event: dict[str, Any]) -> dict[str, Any]:
    response = event.get("response")
    return response if isinstance(response, dict) else {}


_NYTRO_AUDIO_LOCK = threading.Lock()
_NYTRO_AUDIO_LOADED = False
_NYTRO_PCM16_TO_F32 = None
_NYTRO_RMS_ENERGY_F32 = None


def _get_nytro_rms_fns():
    """Lazily load verified ``nytro.stdlib.audio`` helpers (thread-safe)."""
    global _NYTRO_AUDIO_LOADED, _NYTRO_PCM16_TO_F32, _NYTRO_RMS_ENERGY_F32
    if _NYTRO_AUDIO_LOADED:
        return _NYTRO_PCM16_TO_F32, _NYTRO_RMS_ENERGY_F32
    with _NYTRO_AUDIO_LOCK:
        if not _NYTRO_AUDIO_LOADED:
            p_fn = r_fn = None
            if os.environ.get("HERMES_DISABLE_NYTRO") != "1":
                try:
                    from nytro.stdlib.audio import pcm16_bytes_to_f32, rms_energy_f32

                    p_fn, r_fn = pcm16_bytes_to_f32, rms_energy_f32
                except Exception:
                    p_fn = r_fn = None
            _NYTRO_PCM16_TO_F32 = p_fn
            _NYTRO_RMS_ENERGY_F32 = r_fn
            _NYTRO_AUDIO_LOADED = True
    return _NYTRO_PCM16_TO_F32, _NYTRO_RMS_ENERGY_F32


def _rms(frame: bytes) -> int:
    if isinstance(frame, memoryview):
        frame = frame.cast("B")
    sample_bytes = len(frame) - (len(frame) % 2)
    if not sample_bytes:
        return 0
    if isinstance(frame, (bytes, bytearray, memoryview)) and sample_bytes >= 128:
        pcm_to_f32, rms_f32 = _get_nytro_rms_fns()
        if pcm_to_f32 is not None and rms_f32 is not None:
            try:
                raw = frame[:sample_bytes] if sample_bytes != len(frame) else frame
                return int(rms_f32(pcm_to_f32(raw)) * 32768.0)
            except Exception:
                pass
    try:
        samples = struct.iter_unpack("<h", memoryview(frame)[:sample_bytes])
        return int(math.sqrt(math.fsum(s * s for (s,) in samples) / (sample_bytes // 2)))
    except (TypeError, ValueError, struct.error):
        return 0


class GrokVoiceSession:
    """One Grok Voice call: microphone → socket → server VAD, the voice's speech → speaker.

    Callbacks fire on session threads; keep them fast and thread-safe:

    * ``on_transcript(text, utterance_id)`` — the user's finished utterance (armed and gate open
      only); ``utterance_id`` is the server's item id for it ("" when the server names none)
    * ``on_reply_text(text)`` — what the voice said in a finished response
    * ``on_speech_started()`` / ``on_speech_stopped(utterance_id)`` — server VAD edges
    * ``on_state(state, detail)`` — ``connected`` | ``reconnecting`` | ``dead``
    * ``on_idle_pause()`` — the idle timer fired; the session disarmed itself first
    * ``input_gate()`` — False drops mic frames and suppresses speech events
    * ``activity_hold()`` — True while the user is correctly silent; the idle timer waits
    * ``on_function_call(name, call_id, args_json)`` — a hand-off tool call whose item completed
      (never one of a response the user interrupted), once per call id
    * ``history()`` — recent chat turns for the engine's prior-context brief, read at each mint
    """

    def __init__(
        self,
        cfg: GrokVoiceSurfaceConfig,
        *,
        on_transcript: Callable[[str, str], Any],
        on_reply_text: Optional[Callable[[str], Any]] = None,
        on_speech_started: Optional[Callable[[], Any]] = None,
        on_speech_stopped: Optional[Callable[[str], Any]] = None,
        on_state: Optional[Callable[[str, str], Any]] = None,
        on_idle_pause: Optional[Callable[[], Any]] = None,
        input_gate: Optional[Callable[[], bool]] = None,
        activity_hold: Optional[Callable[[], bool]] = None,
        on_function_call: Optional[Callable[[str, str, str], Any]] = None,
        history: Optional[Callable[[], Optional[list]]] = None,
        connect_fn: Optional[Callable[[str, str], Any]] = None,
        mint_fn: Optional[Callable[[dict, Optional[list]], dict]] = None,
        mic_factory: Optional[Callable[[Callable[[bytes], None]], Any]] = None,
        playout_sink_factory: Optional[Callable[[], Any]] = None,
        require_local_audio: bool = True,
    ):
        self._cfg = cfg
        self._require_local_audio = require_local_audio
        self._on_transcript = on_transcript
        self._on_reply_text = on_reply_text
        self._on_speech_started = on_speech_started
        self._on_speech_stopped = on_speech_stopped
        self._on_state = on_state
        self._on_idle_pause = on_idle_pause
        self._input_gate = input_gate
        self._activity_hold = activity_hold
        self._on_function_call = on_function_call
        self._history = history
        self._connect_fn = connect_fn or _default_connect
        self._mint_fn = mint_fn or grok_live.create_grok_session
        self._mic_factory = mic_factory if mic_factory is not None else _SounddeviceMic
        self._playout_sink_factory = playout_sink_factory or _SounddevicePlayoutSink

        self._armed = threading.Event()
        self._stop = threading.Event()
        self._dead = threading.Event()
        self._frames: queue.Queue[bytes] = queue.Queue(maxsize=100)
        self._prebuffer: deque = deque(maxlen=_PREBUFFER_MAX_FRAMES)
        self._ws: Any = None
        self._send_lock = threading.Lock()
        self._mic: Any = None
        self._net_thread: Optional[threading.Thread] = None
        self._pump_thread: Optional[threading.Thread] = None
        self._last_voice_activity = time.monotonic()
        self._current_rms = 0
        self._greeted = False
        # Speech playback.
        self._playout_q: queue.Queue[tuple[str, bytes]] = queue.Queue(maxsize=400)
        self._heard = _HeardLedger()
        self._playout_thread: Optional[threading.Thread] = None
        self._playout_sink: Any = None
        self._playing = False
        # The response slot: xAI runs one response at a time and a forced message cuts off the one
        # still being spoken. ``requested`` from the moment we send a forced message or
        # ``response.create`` until the server acknowledges it (``response.created``), then
        # ``active`` until that response's own ``response.done`` (the Desktop's rule, grok-live.ts).
        self._speech_lock = threading.Lock()
        self._slot: Literal["free", "requested", "active"] = "free"
        self._active_response_id = ""
        self._ack_timer: Optional[threading.Timer] = None
        self._response_words = 0
        self._response_text: list[str] = []
        self._speech_queue: deque[str] = deque()
        self._pending_response = False
        # The user's turn: talking, then ``awaiting`` the server's answer once they stop (up to
        # _USER_TURN_SETTLE_S), then ``answering`` until that answer's response.done. No turn of
        # ours starts until it is ``idle`` again, so a late response.done of the reply they cut
        # off cannot release deferred work ahead of their answer.
        self._user_speaking = False
        self._user_turn: Literal["idle", "awaiting", "answering"] = "idle"
        self._answer_response_id = ""
        self._settle_timer: Optional[threading.Timer] = None
        self._utterance_id = ""
        self._utterances = 0
        self._tool_calls = _CompletedToolCalls(self._dispatch_tool_call)
        # The current connection took the session config (``session.updated``). Until then (and
        # through a reconnect) forced speech waits in the queue instead of being lost.
        self._ready = False
        # Loud barge-in while half-duplex speech plays: the tracked speaker-bleed floor,
        # consecutive hot frames, the open-mic window after a trigger, and a short tail of gated
        # frames replayed so the start of the user's words is not clipped.
        self._bleed_floor = 0.0
        self._barge_hot_frames = 0
        self._barge_until = 0.0
        self._gated_tail: deque = deque(maxlen=5)

    # -- public surface ----------------------------------------------------

    @property
    def config(self) -> GrokVoiceSurfaceConfig:
        return self._cfg

    @property
    def alive(self) -> bool:
        return (self._net_thread is not None and self._net_thread.is_alive()
                and not self._dead.is_set() and not self._stop.is_set())

    @property
    def connected(self) -> bool:
        return self.alive and self._ws is not None

    @property
    def current_rms(self) -> int:
        """Mic level for the CLI's audio meter (same contract as AudioRecorder)."""
        return self._current_rms

    @property
    def armed(self) -> bool:
        return self._armed.is_set()

    @property
    def speaking(self) -> bool:
        """True while speech is queued, playing, or draining inside a buffering sink."""
        if self._playing or not self._playout_q.empty():
            return True
        return _sink_pending(self._playout_sink)

    @property
    def barge_active(self) -> bool:
        """True right after a loud barge-in: the gate lets mic frames through over the speech."""
        return time.monotonic() < self._barge_until

    @property
    def last_response_spoke(self) -> bool:
        """Whether the response in progress (or the last one) said a few words."""
        return self._response_words >= SPOKEN_ACK_MIN_WORDS

    def start(self) -> None:
        """Open the mic and start connecting (non-blocking; results via ``on_state``, where a
        missing or refused credential reports ``dead``). Raises ``GrokVoiceError`` only when the
        packages or the mic are missing."""
        ok, detail = check_requirements(self._cfg.voice, require_local_audio=self._require_local_audio,
                                        check_credential=False)
        if not ok:
            raise GrokVoiceError(detail)
        try:
            self._mic = self._mic_factory(self._enqueue_frame)
        except Exception as exc:
            raise GrokVoiceError(f"microphone open failed: {exc}") from exc
        self._last_voice_activity = time.monotonic()
        # Threads do not inherit ContextVars: every session thread is spawned in the caller's
        # context, so each mint (connect and reconnect) reads the caller's profile credential.
        self._net_thread = spawn_context_thread(self._net_loop, name="grok-voice-net")
        self._pump_thread = spawn_context_thread(self._pump_loop, name="grok-voice-pump")
        try:
            self._net_thread.start()
            self._pump_thread.start()
        except RuntimeError as exc:  # the interpreter cannot start another thread
            self.stop()
            raise GrokVoiceError(f"could not start Grok Voice: {exc}") from exc

    def stop(self) -> None:
        """Tear down mic, socket and threads. Idempotent."""
        self._stop.set()
        self._armed.clear()
        with self._speech_lock:
            self._cancel_timer_locked("_ack_timer")
            self._cancel_timer_locked("_settle_timer")
        self.clear_playout()
        mic, self._mic = self._mic, None
        if mic is not None:
            _close_quietly(mic, "mic")
        self._close_ws()
        for thread in (self._net_thread, self._pump_thread, self._playout_thread):
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=3)

    def take_unsaid(self) -> list[str]:
        """Forced speech still waiting (a call ended while paused or reconnecting), oldest first;
        the queue is emptied so the surface delivers it its own way exactly once."""
        with self._speech_lock:
            unsaid = list(self._speech_queue)
            self._speech_queue.clear()
        return unsaid

    def set_armed(self, armed: bool) -> None:
        """Arm or disarm listening; disarming clears the server buffer and the audio held for a
        reconnect, so a paused mic cannot produce a stale utterance."""
        if armed:
            self._last_voice_activity = time.monotonic()
            self._armed.set()
            self._pump()  # answers that finished while paused: said on resume, in order
            return
        self._armed.clear()
        with self._speech_lock:
            # The server drops the paused user's turn with the buffer: nobody is talking any more.
            self._user_speaking = False
            self._end_user_turn_locked()
        self._prebuffer.clear()
        self._send_event({"type": "input_audio_buffer.clear"})
        self.clear_playout()

    def speak_verbatim(self, text: str) -> bool:
        """Say exact text in the voice (xAI ``force_message``), after whatever is being said. True
        when accepted: during a reconnect it waits for the next connection, and while listening is
        paused (its audio would be dropped) it waits for the resume; ``take_unsaid`` hands back
        what never got said. False only for empty text or a session that has ended."""
        text = (text or "").strip()
        if not text or self._dead.is_set() or self._stop.is_set():
            return False
        with self._speech_lock:
            self._speech_queue.append(text)
        self._pump()
        return True

    def system_note(self, text: str) -> bool:
        """Context for the voice model that starts no response (status of Hermes' work)."""
        return self._send_event({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "system", "content": [{"type": "input_text", "text": text}]},
        })

    def send_function_output(self, call_id: str, output: Any, *, respond: bool = True) -> None:
        """Complete a tool call; ``respond`` asks the voice for a turn (now, or once the slot is
        free and the user is not talking). ``respond=False`` completes it silently (a wake-name miss)."""
        payload = output if isinstance(output, str) else json.dumps(output)
        self._send_event({
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": call_id, "output": payload},
        })
        if respond:
            with self._speech_lock:
                self._pending_response = True
            self._pump()

    def cancel_response(self) -> None:
        """Stop the voice's speech in flight (wake-name miss, barge-in). The slot stays held until
        the cancelled response's own ``response.done``: a turn started sooner would be refused."""
        self.clear_playout()
        with self._speech_lock:
            self._speech_queue.clear()
            self._pending_response = False
        self._send_event({"type": "response.cancel"})

    def clear_playout(self) -> None:
        """Drop queued speech audio (barge-in, pause), and cut each interrupted item in the
        model's memory at what the user heard, so it does not believe it said the rest."""
        now = time.monotonic()
        for item in self._heard.cut(now):
            self._send_event({"type": "conversation.item.truncate", "item_id": item.item_id,
                              "content_index": item.content_index, "audio_end_ms": item.heard_ms(now)})
        try:
            while True:
                self._playout_q.get_nowait()
        except queue.Empty:
            pass
        clear = getattr(self._playout_sink, "clear", None)  # buffering sinks hold written audio too
        if clear is not None:
            try:
                clear()
            except Exception:
                logger.debug("playout sink clear failed", exc_info=True)

    # -- the response slot and forced speech --------------------------------

    def _can_start_turn_locked(self) -> bool:
        """Caller holds ``_speech_lock``. A turn of ours may start: connected and configured,
        listening, the slot free, and the user neither talking nor awaiting an answer."""
        return (self._ready and self._armed.is_set() and self._slot == "free"
                and not self._user_speaking and self._user_turn == "idle")

    def _pump(self) -> None:
        """Start what waited: queued speech first, then a deferred ``response.create``. The slot is
        reserved before anything is sent, so no second turn can start ahead of the ack."""
        with self._speech_lock:
            if not self._can_start_turn_locked():
                return
            text = self._speech_queue.popleft() if self._speech_queue else None
            create = text is None and self._pending_response
            if text is None and not create:
                return
            self._pending_response = False
            self._reserve_slot_locked()
        if text is not None:
            sent = self._send_event({
                "type": "conversation.item.create",
                "item": {"type": "force_message", "role": "assistant", "interruptible": True,
                         "content": [{"type": "output_text", "text": text}]},
            })
        else:
            sent = self._send_event({"type": "response.create"})
        if not sent:  # a socket that just dropped: the turn waits for the next connection
            with self._speech_lock:
                if text is not None:
                    self._speech_queue.appendleft(text)
                else:
                    self._pending_response = True
                self._release_slot_locked()

    def _reserve_slot_locked(self) -> None:
        self._slot = "requested"
        self._active_response_id = ""
        # The never-acknowledged check and the spoken-ack count read this response, not the last.
        self._response_words = 0
        self._response_text = []
        self._cancel_timer_locked("_ack_timer")
        timer = threading.Timer(_RESPONSE_ACK_S, self._ack_expired)
        timer.daemon = True
        self._ack_timer = timer
        timer.start()

    def _release_slot_locked(self) -> None:
        self._cancel_timer_locked("_ack_timer")
        self._slot = "free"
        self._active_response_id = ""

    def _cancel_timer_locked(self, name: str) -> None:
        timer = getattr(self, name)
        if timer is not None:
            timer.cancel()
            setattr(self, name, None)

    def _end_user_turn_locked(self) -> None:
        self._cancel_timer_locked("_settle_timer")
        self._user_turn = "idle"
        self._answer_response_id = ""

    def _ack_expired(self) -> None:
        """The response we asked for was never acknowledged (dropped server-side): free the slot."""
        with self._speech_lock:
            if self._slot != "requested":
                return
            self._release_slot_locked()
        self._pump()

    def _settle_expired(self) -> None:
        """No answer to the user started in time: our deferred work may go."""
        with self._speech_lock:
            if self._user_turn != "awaiting":
                return
            self._end_user_turn_locked()
        self._pump()

    def _dispatch_tool_call(self, call: dict) -> None:
        name, call_id = str(call.get("name") or ""), str(call.get("call_id") or "")
        args = call.get("arguments")
        if name and call_id:
            self._emit(self._on_function_call, name, call_id,
                       args if isinstance(args, str) else json.dumps(args or {}))

    # -- internals ----------------------------------------------------------

    def _gate_open(self) -> bool:
        return self._input_gate is None or _poll(self._input_gate, True, "input gate")

    def _emit(self, callback: Optional[Callable], *args: Any) -> None:
        if callback is None:
            return
        try:
            callback(*args)
        except Exception:
            logger.warning("Grok Voice surface callback failed", exc_info=True)

    def _enqueue_frame(self, frame: bytes) -> None:
        try:
            self._frames.put_nowait(frame)
            return
        except queue.Full:
            pass
        try:  # drop the oldest frame rather than block the audio callback
            self._frames.get_nowait()
            self._frames.put_nowait(frame)
        except (queue.Empty, queue.Full):
            pass

    def _pump_loop(self) -> None:
        """Mic frame consumer: level meter, gating, loud barge-in, idle pause.

        A source that only emits while someone talks (Discord RTP) goes quiet by sending nothing;
        server VAD needs real silence to end the turn, so a source quiet for two frame periods gets
        keep-alive zeros at one frame per FRAME_MS. A single empty poll of a local mic is callback
        jitter, not silence, and gets nothing.
        """
        silence = b"\x00" * (FRAME_SAMPLES * 2)
        frame_s = FRAME_MS / 1000.0
        last_fed = time.monotonic()
        while not self._stop.is_set():
            try:
                frame = self._frames.get(timeout=frame_s)
            except queue.Empty:
                self._check_idle_pause()
                now = time.monotonic()
                if now - last_fed < 2 * frame_s:
                    continue
                if self._armed.is_set() and self._gate_open() and self._ws is not None:
                    self._send_frame(silence)
                last_fed = max(last_fed + frame_s, now - 2 * frame_s)
                continue
            last_fed = time.monotonic()
            self._current_rms = _rms(frame)
            self._update_barge_detector()
            self._check_idle_pause()
            if not self._armed.is_set() or not self._gate_open():
                if self._playing:
                    self._gated_tail.append(frame)
                continue
            if self._gated_tail:
                # The tail is speaker bleed behind the closed gate: replay it only when a barge-in
                # opened the gate (it holds the onset of the user's words), never after playback.
                while self.barge_active and self._gated_tail:
                    self._send_frame(self._gated_tail.popleft())
                self._gated_tail.clear()
            self._send_frame(frame)

    def _send_frame(self, frame: bytes) -> None:
        if self._ws is None or not self._send_event(
                {"type": "input_audio_buffer.append", "audio": base64.b64encode(frame).decode("ascii")}):
            self._prebuffer.append(frame)

    def _update_barge_detector(self) -> None:
        """Half-duplex loud barge-in: the user talking clearly OVER the speech (level well above
        the tracked speaker-bleed floor) cuts playback and opens the mic."""
        if self._cfg.full_duplex or not self._cfg.barge_in:
            return
        if not self._playing:
            self._barge_hot_frames = 0
            self._bleed_floor = 0.0  # recalibrate on the next playback
            return
        rms = float(self._current_rms)
        floor = self._bleed_floor
        if floor <= 0:
            self._bleed_floor = max(rms, 200.0)
            return
        # Rise slowly (a shout must not become the floor), fall quickly.
        self._bleed_floor = floor + (0.05 if rms > floor else 0.3) * (rms - floor)
        if rms <= max(self._bleed_floor, 200.0) * self._cfg.barge_multiplier:
            self._barge_hot_frames = max(0, self._barge_hot_frames - 1)
            return
        self._barge_hot_frames += 1
        if self._barge_hot_frames >= 2:  # ~200 ms sustained
            self._barge_hot_frames = 0
            self._barge_until = time.monotonic() + 4.0
            self.cancel_response()

    def _check_idle_pause(self) -> None:
        limit = self._cfg.idle_pause_seconds
        if limit <= 0 or not self._armed.is_set():
            return
        if not self._gate_open() or (
                self._activity_hold is not None and _poll(self._activity_hold, False, "activity hold")):
            self._last_voice_activity = time.monotonic()  # suppressed input or a busy turn is not idle
            return
        if time.monotonic() - self._last_voice_activity >= limit:
            self.set_armed(False)
            self._emit(self._on_idle_pause)

    def _net_loop(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            try:
                ws = self._open_session()
            except Exception as exc:  # any failure to connect is retried, then reported dead
                logger.debug("Grok Voice connect attempt failed", exc_info=True)
                if self._stop.is_set():
                    return
                if isinstance(exc, GrokVoiceRejected) or attempt >= len(RECONNECT_DELAYS):
                    logger.warning("Grok Voice connection failed permanently: %s", exc)
                    self._dead.set()
                    self._emit(self._on_state, "dead", str(exc))
                    return
                delay = RECONNECT_DELAYS[attempt]
                attempt += 1
                self._emit(self._on_state, "reconnecting", f"retry in {delay:.0f}s: {exc}")
                if self._stop.wait(delay):
                    return
                continue
            connected_at = time.monotonic()
            try:
                self._recv_loop(ws)
            except Exception:  # a dropped connection ends the loop; the session reconnects
                logger.debug("Grok Voice receive loop ended", exc_info=True)
            finally:
                with self._speech_lock:
                    # The next connection starts with no turn asked, no response running and
                    # nobody mid-utterance; its forced speech waits for its session.updated.
                    self._ready = False
                    self._pending_response = False
                    self._release_slot_locked()
                    self._user_speaking = False
                    self._end_user_turn_locked()
                self._tool_calls.reset()
                self._ws = None
                _close_quietly(ws, "socket")
            if self._stop.is_set():
                return
            # A connection that lived was healthy: reconnect at once with a fresh budget. One the
            # server closed right away (refused session, quota) counts as a failed attempt, or the
            # loop would redial forever without ever reporting the session dead.
            if time.monotonic() - connected_at >= _STABLE_CONNECTION_S:
                attempt = 0
                self._emit(self._on_state, "reconnecting", "connection lost")
                continue
            if attempt >= len(RECONNECT_DELAYS):
                self._dead.set()
                self._emit(self._on_state, "dead", "connection closed repeatedly after connect")
                return
            delay = RECONNECT_DELAYS[attempt]
            attempt += 1
            self._emit(self._on_state, "reconnecting", f"connection lost; retry in {delay:.0f}s")
            if self._stop.wait(delay):
                return

    def _mint(self) -> dict:
        history = self._history() if self._history is not None else None
        try:
            return self._mint_fn(self._cfg.voice, history)
        except MissingLiveCredential as exc:
            raise GrokVoiceRejected(str(exc)) from exc
        except RuntimeError as exc:
            if _is_permanent(_refusal_status(exc)):
                raise GrokVoiceRejected(str(exc)) from exc
            raise

    def _open_session(self) -> Any:
        grant = self._mint()
        ws = self._connect_fn(str(grant["url"]), str(grant["token"]))
        # A blocking connect cannot be interrupted: stop() may have run while we dialled, and a
        # configured socket would fire "connected" (and bill a call) on a surface already gone.
        if self._stop.is_set():
            _close_quietly(ws, "socket")
            raise GrokVoiceError("session stopped during connect")
        with self._send_lock:
            ws.send(json.dumps(grant["session_update"]))
            if not self._armed.is_set():
                self._prebuffer.clear()  # paused since: that audio must never become an utterance
            while self._prebuffer:  # audio buffered while disconnected
                frame = self._prebuffer.popleft()
                ws.send(json.dumps({"type": "input_audio_buffer.append",
                                    "audio": base64.b64encode(frame).decode("ascii")}))
        self._ws = ws
        self._emit(self._on_state, "connected", "")
        return ws

    def _recv_loop(self, ws: Any) -> None:
        while not self._stop.is_set():
            raw = ws.recv()
            if isinstance(raw, (bytes, bytearray, memoryview)):
                continue  # audio arrives as base64 JSON deltas, not binary frames
            try:
                event = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if isinstance(event, dict):
                handler = self._EVENT_HANDLERS.get(str(event.get("type") or ""))
                if handler is not None:
                    handler(self, event)

    def _send_event(self, event: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            with self._send_lock:
                ws.send(json.dumps(event))
            return True
        except Exception:  # a closing socket; the net loop reconnects
            logger.debug("Grok Voice send failed", exc_info=True)
            return False

    def _close_ws(self) -> None:
        ws, self._ws = self._ws, None
        if ws is not None:
            _close_quietly(ws, "socket")

    # -- speech playback ----------------------------------------------------

    def _enqueue_playout(self, item_id: str, content_index: int, chunk: bytes) -> None:
        # A sink exception ends the playout loop; a dead-but-referenced thread would silently drop
        # all later speech, so a dead one is replaced.
        if self._playout_thread is None or not self._playout_thread.is_alive():
            self._playout_thread = spawn_context_thread(self._playout_loop, name="grok-voice-playout")
            self._playout_thread.start()
        try:
            self._playout_q.put_nowait((item_id, chunk))
            self._heard.queued(item_id, content_index, time.monotonic())
        except queue.Full:
            pass  # a sustained overrun: dropping late audio beats blocking the receive loop

    def _playout_loop(self) -> None:
        try:
            sink = self._playout_sink_factory()
        except Exception:  # no speaker device, or a surface sink that failed to open
            logger.warning("Grok Voice playback unavailable", exc_info=True)
            return
        self._playout_sink = sink
        set_active = getattr(sink, "set_active", None)

        def _mark(active: bool) -> None:
            if self._playing == active:
                return
            self._playing = active
            if set_active is not None:
                try:
                    set_active(active)
                except Exception:
                    logger.debug("playout sink set_active failed", exc_info=True)

        try:
            while not self._stop.is_set():
                try:
                    item_id, chunk = self._playout_q.get(timeout=0.25)
                except queue.Empty:
                    if not _sink_pending(sink):  # buffering sinks stay audible after the queue drains
                        _mark(False)
                    continue
                _mark(True)
                self._heard.played(item_id, len(chunk) / (2 * OUTPUT_SAMPLE_RATE), time.monotonic())
                sink.write(chunk)
        except Exception:  # a sink write failure ends playback; the next audio respawns the loop
            logger.warning("Grok Voice playback stopped", exc_info=True)
        finally:
            _mark(False)
            self._playout_sink = None
            _close_quietly(sink, "playout sink")

    # -- server events (dispatched by ``type`` through _EVENT_HANDLERS) -------

    def _evt_session_updated(self, event: dict[str, Any]) -> None:
        with self._speech_lock:
            self._ready = True
            queued = bool(self._speech_queue)
        if not self._greeted:
            self._greeted = True
            greeting = greeting_text(self._cfg.voice)
            if greeting and not queued:
                self.speak_verbatim(greeting)
                return
        self._pump()  # speech accepted while (re)connecting: said now, in order

    def _evt_speech_started(self, event: dict[str, Any]) -> None:
        self._last_voice_activity = time.monotonic()
        self._utterances += 1
        self._utterance_id = str(event.get("item_id") or f"utterance-{self._utterances}")
        # The server interrupts its own response in VAD mode; drop the local remainder and any
        # queued forced speech to match. Nothing of ours starts while the user talks.
        self.clear_playout()
        with self._speech_lock:
            self._speech_queue.clear()
            self._user_speaking = True
            self._end_user_turn_locked()
        if self._armed.is_set() and self._gate_open():
            self._emit(self._on_speech_started)

    def _evt_speech_stopped(self, event: dict[str, Any]) -> None:
        self._last_voice_activity = time.monotonic()
        utterance = str(event.get("item_id") or self._utterance_id)
        with self._speech_lock:
            self._user_speaking = False
            # The server's answer to what the user just said comes first; only when none starts in
            # time does our own work run.
            self._end_user_turn_locked()
            self._user_turn = "awaiting"
            timer = threading.Timer(_USER_TURN_SETTLE_S, self._settle_expired)
            timer.daemon = True
            self._settle_timer = timer
            timer.start()
        if self._armed.is_set() and self._gate_open():
            self._emit(self._on_speech_stopped, utterance)

    def _evt_transcription_completed(self, event: dict[str, Any]) -> None:
        self._last_voice_activity = time.monotonic()
        # xAI repeats "completed" with status in_progress while the user is still talking; only
        # the final one is the utterance, else one sentence becomes several turns.
        if event.get("status") == "in_progress":
            return
        transcript = str(event.get("transcript") or "").strip()
        if transcript and self._armed.is_set() and self._gate_open():
            self._emit(self._on_transcript, transcript, str(event.get("item_id") or ""))

    def _evt_response_created(self, event: dict[str, Any]) -> None:
        response = _response_of(event)
        with self._speech_lock:
            self._cancel_timer_locked("_ack_timer")
            self._slot = "active"
            self._active_response_id = str(response.get("id") or "")
            self._response_words = 0
            self._response_text = []
            if self._user_turn == "awaiting":
                self._cancel_timer_locked("_settle_timer")
                self._user_turn = "answering"
                self._answer_response_id = self._active_response_id

    def _evt_response_done(self, event: dict[str, Any]) -> None:
        response = _response_of(event)
        response_id = str(response.get("id") or "")
        # Tool calls first: a hand-off's follow-up turn then queues behind this response's release.
        self._tool_calls.response_done(response_id, str(response.get("status") or ""), response.get("output"))
        said = "".join(self._response_text).strip()
        if said:
            self._emit(self._on_reply_text, said)
        with self._speech_lock:
            if self._user_turn == "answering" and (not self._answer_response_id
                                                    or response_id == self._answer_response_id):
                self._end_user_turn_locked()
            # Only the response holding the slot frees it: an older response ending late, or one
            # ending while ours is still unacknowledged, must not let a second response start.
            if self._slot == "active" and not (response_id and self._active_response_id
                                               and response_id != self._active_response_id):
                self._release_slot_locked()
        self._pump()

    def _evt_reply_transcript(self, event: dict[str, Any]) -> None:
        delta = event.get("delta")
        if isinstance(delta, str):
            self._response_text.append(delta)
            self._response_words = len("".join(self._response_text).split())

    def _evt_audio_delta(self, event: dict[str, Any]) -> None:
        b64 = event.get("delta") or event.get("audio") or ""
        if self._armed.is_set() and b64:
            try:
                self._enqueue_playout(str(event.get("item_id") or ""), int(event.get("content_index") or 0),
                                      base64.b64decode(b64))
            except (ValueError, TypeError):
                logger.debug("Grok Voice: bad base64 audio delta")

    def _evt_function_call_arguments_done(self, event: dict[str, Any]) -> None:
        self._tool_calls.arguments_done(event, str(event.get("response_id") or ""))

    def _evt_output_item_done(self, event: dict[str, Any]) -> None:
        self._tool_calls.item_done(event.get("item"))

    def _evt_error(self, event: dict[str, Any]) -> None:
        logger.warning("Grok Voice server error: %s", event.get("error") or event.get("message") or event)

    _EVENT_HANDLERS: dict[str, Callable[[GrokVoiceSession, dict[str, Any]], None]] = {
        "session.updated": _evt_session_updated,
        "input_audio_buffer.speech_started": _evt_speech_started,
        "input_audio_buffer.speech_stopped": _evt_speech_stopped,
        "conversation.item.input_audio_transcription.completed": _evt_transcription_completed,
        "response.created": _evt_response_created,
        "response.done": _evt_response_done,
        "response.output_audio_transcript.delta": _evt_reply_transcript,
        "response.audio_transcript.delta": _evt_reply_transcript,
        "response.output_audio.delta": _evt_audio_delta,
        "response.audio.delta": _evt_audio_delta,
        "response.function_call_arguments.done": _evt_function_call_arguments_done,
        "response.output_item.done": _evt_output_item_done,
        "error": _evt_error,
    }


__all__ = [
    "GrokVoiceError",
    "GrokVoiceRejected",
    "GrokVoiceSession",
    "GrokVoiceSurfaceConfig",
    "check_requirements",
    "cli_grok_voice_selected",
    "load_surface_config",
]
