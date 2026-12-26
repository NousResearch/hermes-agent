"""Gemini Live Python client for Discord voice channels (and other Python audio surfaces).

Parallel to :mod:`speech.voice.grok_live_client`, this module implements the same transport-
agnostic session interface expected by :class:`gateway.voice_realtime.calls.GrokVoiceCalls` and
:class:`speech.voice.live_delegation.LiveDelegationController`, backed by Google's Gemini Live
WebSocket API (``BidiGenerateContentConstrained``) using ephemeral tokens minted by
:func:`speech.voice.gemini_live.create_gemini_session`.

Audio formats match Discord's existing realtime audio bridges in
``plugins/platforms/discord/voice/grok_audio.py`` with zero extra resampling:
  * Input (mic_factory):  16 kHz mono int16 PCM -> ``realtimeInput.audio`` (``audio/pcm;rate=16000``)
  * Output (playout_sink): 24 kHz mono int16 PCM <- ``serverContent.modelTurn.parts[].inlineData``
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import queue
import re
import threading
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, Callable, Optional

from agent.memory_provider import spawn_context_thread
from speech.voice import gemini_live
from speech.voice.live_auth import KeyRejected
from speech.voice.live_policy import DEFAULT_GREETING, MissingLiveCredential, greeting_text
from utils.env import is_truthy_value

logger = logging.getLogger(__name__)

INPUT_SAMPLE_RATE = 16_000
OUTPUT_SAMPLE_RATE = 24_000
SETUP_TIMEOUT_S = 15.0
RECONNECT_DELAYS: tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
_STABLE_CONNECTION_S = 5.0
_GO_AWAY_DRAIN_TIMEOUT_S = 4.0
_MAX_AUDIO_QUEUE = 120  # ~6s of 50ms Discord frames; drops oldest on backpressure
_WAKE_NAME_ALIASES = {"always": "true", "never": "false", "on": "true", "off": "false"}
_SILENT_RECEIPT_STATUSES = frozenset({"working", "steered", "cancelled", "ignored"})
_RETRYABLE_CLIENT_STATUSES = frozenset({408, 429})


def _non_negative_number(raw: Any, default: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return default
    value = float(raw)
    return value if math.isfinite(value) and value >= 0.0 else default


def _is_permanent_mint_error(exc: BaseException) -> bool:
    if isinstance(exc, (MissingLiveCredential, KeyRejected, ValueError)):
        return True
    if isinstance(exc, RuntimeError):
        match = re.search(r"\((\d{3})\)", str(exc))
        if match:
            status = int(match.group(1))
            return 400 <= status < 500 and status not in _RETRYABLE_CLIENT_STATUSES
    return False


@dataclass(frozen=True)
class GeminiVoiceSurfaceConfig:
    """Configuration for a Python-driven Gemini Live voice session (Discord VC, etc.)."""

    discord: bool = False
    model: str = ""
    voice: str = gemini_live.DEFAULT_GEMINI_LIVE_VOICE
    turn_detection: str = "balanced"
    full_duplex: bool = True
    idle_pause_seconds: float = 0.0
    require_wake_name: str = "auto"
    wake_names: tuple[str, ...] = ()
    discord_text_mirror: bool = False
    greeting: str = DEFAULT_GREETING


def _normalize_wake_policy(raw: Any) -> str:
    if isinstance(raw, bool):
        return "true" if raw else "false"
    word = str(raw or "auto").strip().lower()
    word = _WAKE_NAME_ALIASES.get(word, word)
    return word if word in ("auto", "true", "false") else "auto"


def _normalize_wake_names(raw: Any) -> tuple[str, ...]:
    if not raw:
        return ()
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",")]
    elif isinstance(raw, (list, tuple)):
        items = [str(s).strip() for s in raw]
    else:
        return ()
    return tuple(item for item in items if item)


def load_gemini_surface_config(voice_cfg: Any) -> GeminiVoiceSurfaceConfig:
    """Parse ``voice.gemini_live`` from the loaded config dict."""
    voice_dict = voice_cfg if isinstance(voice_cfg, dict) else {}
    section = voice_dict.get("gemini_live")
    cfg = section if isinstance(section, dict) else {}
    return GeminiVoiceSurfaceConfig(
        discord=is_truthy_value(cfg.get("discord"), default=False),
        model=str(cfg.get("model") or "").strip(),
        voice=str(cfg.get("voice") or gemini_live.DEFAULT_GEMINI_LIVE_VOICE).strip()
        or gemini_live.DEFAULT_GEMINI_LIVE_VOICE,
        turn_detection=str(cfg.get("turn_detection") or "balanced").strip().lower() or "balanced",
        full_duplex=is_truthy_value(cfg.get("full_duplex"), default=True),
        idle_pause_seconds=_non_negative_number(cfg.get("idle_pause_seconds"), 0.0),
        require_wake_name=_normalize_wake_policy(cfg.get("require_wake_name", "auto")),
        wake_names=_normalize_wake_names(cfg.get("wake_names")),
        discord_text_mirror=is_truthy_value(cfg.get("discord_text_mirror"), default=False),
        greeting=greeting_text(voice_dict),
    )


class GeminiVoiceSession:
    """Full-duplex Gemini Live WebSocket session compatible with ``GrokVoiceCalls`` and
    ``LiveDelegationController``."""

    def __init__(
        self,
        config: GeminiVoiceSurfaceConfig,
        *,
        on_transcript: Optional[Callable[[str, str], Any]] = None,
        on_speech_started: Optional[Callable[[], Any]] = None,
        on_speech_stopped: Optional[Callable[[str], Any]] = None,
        on_state: Optional[Callable[[str, str], Any]] = None,
        on_function_call: Optional[Callable[[str, str, str], Any]] = None,
        mic_factory: Optional[Callable[[Callable[[bytes], None]], Any]] = None,
        playout_sink_factory: Optional[Callable[[], Any]] = None,
        require_local_audio: bool = False,
    ):
        del require_local_audio  # Discord injects mic/speaker factories; kept for signature parity
        self._config = config
        self._on_transcript = on_transcript
        self._on_speech_started = on_speech_started
        self._on_speech_stopped = on_speech_stopped
        self._on_state = on_state
        self._on_function_call = on_function_call
        self._mic_factory = mic_factory
        self._playout_sink_factory = playout_sink_factory

        self._stop_event = threading.Event()
        self._armed = False
        self._alive = False
        self._last_response_spoke = False
        self._greeted = False
        self._resume_handle = ""

        self._mic: Any = None
        self._sink: Any = None
        self._thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ctrl_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self._audio_queue: queue.Queue[bytes] = queue.Queue(maxsize=_MAX_AUDIO_QUEUE)
        self._ws_wake: Optional[asyncio.Event] = None

        self._call_names: dict[str, str] = {}
        self._cancelled_calls: set[str] = set()
        self._call_seq = 0
        self._call_lock = threading.Lock()
        self._utterance_seq = 0
        self._in_utterance = False
        self._input_transcript_parts: list[str] = []
        self._output_transcript_parts: list[str] = []
        self._response_had_audio = False
        self._model_turn_open = False
        self._go_away_deadline: Optional[float] = None
        self._last_spoken_result_at = 0.0

    # -- public properties --------------------------------------------------

    @property
    def config(self) -> GeminiVoiceSurfaceConfig:
        return self._config

    @property
    def alive(self) -> bool:
        return self._alive and not self._stop_event.is_set()

    @property
    def last_response_spoke(self) -> bool:
        return self._last_response_spoke

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._alive = True
        if self._playout_sink_factory is not None:
            self._sink = self._playout_sink_factory()
        if self._mic_factory is not None:
            self._mic = self._mic_factory(self._on_mic_frame)
        self._thread = spawn_context_thread(
            target=self._run_thread,
            name="gemini-live-discord",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._alive = False
        self._wake_loop()
        if self._mic is not None:
            try:
                self._mic.close()
            except Exception:
                logger.debug("Gemini Live mic close failed", exc_info=True)
            self._mic = None
        if self._sink is not None:
            try:
                self._sink.clear()
                self._sink.close()
            except Exception:
                logger.debug("Gemini Live sink close failed", exc_info=True)
            self._sink = None
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        self._thread = None

    def set_armed(self, armed: bool) -> None:
        self._armed = bool(armed)

    # -- delegation methods expected by LiveDelegationController / GrokVoiceCalls --

    def send_function_output(self, call_id: str, payload: dict[str, Any], *, respond: bool = True) -> None:
        if not self.alive:
            return
        with self._call_lock:
            if call_id in self._cancelled_calls:
                self._cancelled_calls.discard(call_id)
                self._call_names.pop(call_id, None)
                return
            name = self._call_names.pop(call_id, "ask_hermes")
        response_obj = payload if isinstance(payload, dict) else {"result": str(payload)}
        resp_entry: dict[str, Any] = {
            "id": call_id,
            "name": name,
            "response": response_obj,
        }
        # Hand-off receipts (ask/steer/cancel/ignored) are always SILENT on Gemini Live:
        # default WHEN_IDLE scheduling makes Gemini take an extra turn on the receipt itself.
        if not respond or response_obj.get("status") in _SILENT_RECEIPT_STATUSES:
            resp_entry["scheduling"] = "SILENT"
        self._enqueue_ctrl({"toolResponse": {"functionResponses": [resp_entry]}})

    def cancel_response(self) -> None:
        sink = self._sink
        if sink is not None:
            try:
                sink.clear()
            except Exception:
                logger.debug("Gemini Live sink clear failed", exc_info=True)

    def speak_verbatim(self, text: str) -> bool:
        if not self.alive:
            return False
        cleaned = (text or "").strip()
        if not cleaned:
            return True
        self._last_spoken_result_at = time.monotonic()
        self._enqueue_ctrl({
            "realtimeInput": {
                "text": f"[Task result] Tell the user this result directly:\n{cleaned}",
            }
        })
        return True

    def system_note(self, text: str) -> None:
        if not self.alive:
            return
        cleaned = (text or "").strip()
        if not cleaned:
            return
        # LiveDelegationController calls system_note() immediately after speak_verbatim().
        # Sending clientContent right after realtimeInput.text interrupts Gemini's spoken reply,
        # and Gemini already saw the [Task result] text we just sent.
        if (
            "the task is finished" in cleaned.lower()
            and self._last_spoken_result_at > 0.0
            and (time.monotonic() - self._last_spoken_result_at) < 2.0
        ):
            return
        self._enqueue_ctrl({
            "clientContent": {
                "turnComplete": False,
                "turns": [{"role": "user", "parts": [{"text": cleaned}]}],
            }
        })

    # -- internal helpers ---------------------------------------------------

    def _emit_state(self, state: str, detail: str = "") -> None:
        cb = self._on_state
        if cb is not None:
            try:
                cb(state, detail)
            except Exception:
                logger.debug("Gemini Live on_state callback failed", exc_info=True)

    def _on_mic_frame(self, pcm_16k: bytes) -> None:
        if not self._armed or not pcm_16k or self._stop_event.is_set():
            return
        try:
            self._audio_queue.put_nowait(pcm_16k)
        except queue.Full:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                self._audio_queue.put_nowait(pcm_16k)
            except queue.Full:
                pass
        self._wake_loop()

    def _enqueue_ctrl(self, frame: dict[str, Any]) -> None:
        self._ctrl_queue.put(frame)
        self._wake_loop()

    def _wake_loop(self) -> None:
        loop = self._loop
        wake = self._ws_wake
        if loop is not None and wake is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(wake.set)
            except RuntimeError:
                pass

    def _run_thread(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        self._ws_wake = asyncio.Event()
        try:
            loop.run_until_complete(self._session_loop())
        except Exception as exc:
            logger.warning("Gemini Live session loop crashed: %s", exc, exc_info=True)
            self._alive = False
            self._emit_state("dead", str(exc))
        finally:
            self._alive = False
            self._loop = None
            self._ws_wake = None
            try:
                loop.close()
            except RuntimeError:
                logger.debug("Gemini Live event loop close skipped", exc_info=True)

    def _reset_connection_state(self) -> None:
        self._model_turn_open = False
        self._go_away_deadline = None
        self._response_had_audio = False
        self._output_transcript_parts.clear()
        self._in_utterance = False
        self._input_transcript_parts.clear()
        with self._call_lock:
            self._call_names.clear()
            self._cancelled_calls.clear()
        # Discard stale mic audio from the prior connection or reconnect backoff, and drop
        # toolResponse frames whose call IDs belonged to the closed socket (while keeping
        # speak_verbatim / system_note frames so completed results survive goAway rotation).
        while True:
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        kept: list[dict[str, Any]] = []
        while True:
            try:
                frame = self._ctrl_queue.get_nowait()
            except queue.Empty:
                break
            if "toolResponse" not in frame:
                kept.append(frame)
        for frame in kept:
            self._ctrl_queue.put(frame)

    async def _mint_session(self) -> dict[str, Any]:
        return await asyncio.to_thread(
            gemini_live.create_gemini_session,
            model=self._config.model or None,
            voice=self._config.voice or None,
            resume_handle=self._resume_handle,
        )

    async def _backoff_or_die(
        self,
        attempt: int,
        connected_at: float,
        reason: str,
    ) -> Optional[int]:
        if connected_at and (time.monotonic() - connected_at) >= _STABLE_CONNECTION_S:
            attempt = 0
        if attempt >= len(RECONNECT_DELAYS):
            logger.warning("Gemini Live exhausted reconnects: %s", reason)
            self._alive = False
            self._emit_state("dead", reason)
            return None
        delay = RECONNECT_DELAYS[attempt]
        attempt += 1
        logger.warning("Gemini Live connection dropped (%s); reconnecting in %.1fs", reason, delay)
        self._emit_state("reconnecting", f"{reason}; retry in {delay:.0f}s")
        await self._sleep_interruptible(delay)
        return None if self._stop_event.is_set() else attempt

    async def _session_loop(self) -> None:
        import websockets

        attempt = 0
        while not self._stop_event.is_set():
            connected_at = 0.0
            self._reset_connection_state()
            try:
                self._emit_state("connecting", "")
                try:
                    minted = await self._mint_session()
                except (MissingLiveCredential, KeyRejected, ValueError, RuntimeError) as exc:
                    if not _is_permanent_mint_error(exc):
                        raise
                    if self._stop_event.is_set():
                        return
                    logger.warning("Gemini Live connection failed permanently: %s", exc)
                    self._alive = False
                    self._emit_state("dead", str(exc))
                    return
                if self._stop_event.is_set():
                    return
                ws_url = f"{minted['ws_url']}?access_token={urllib.parse.quote(minted['token'], safe='')}"
                model_name = str(minted.get("model") or gemini_live.DEFAULT_GEMINI_LIVE_MODEL)
                model_path = model_name if model_name.startswith("models/") else f"models/{model_name}"

                async with websockets.connect(
                    ws_url,
                    open_timeout=SETUP_TIMEOUT_S,
                    close_timeout=5.0,
                    max_size=16 * 1024 * 1024,
                    ping_interval=20.0,
                    ping_timeout=20.0,
                ) as ws:
                    await ws.send(json.dumps({"setup": {"model": model_path}}))
                    await self._wait_setup_complete(ws)
                    if self._stop_event.is_set():
                        return
                    connected_at = time.monotonic()
                    self._emit_state("connected", f"model={model_name} voice={minted.get('voice', '')}")

                    if not self._greeted:
                        self._greeted = True
                        if self._config.greeting:
                            await ws.send(json.dumps({
                                "realtimeInput": {"text": f"Greet the user briefly: {self._config.greeting}"},
                            }))

                    rotated = await self._pump(ws)
                    if self._stop_event.is_set():
                        return
                # A connection that stayed healthy resets the reconnect budget; an immediate
                # clean close (1000/1001) or immediate goAway counts against backoff so the loop
                # never spins minting tokens without bound.
                if connected_at and (time.monotonic() - connected_at) >= _STABLE_CONNECTION_S:
                    attempt = 0
                    self._emit_state("reconnecting", "goAway rotation" if rotated else "connection closed")
                    continue
                reason = (
                    "server sent goAway immediately after connect"
                    if rotated
                    else "connection closed immediately after connect"
                )
                next_attempt = await self._backoff_or_die(attempt, 0.0, reason)
                if next_attempt is None:
                    return
                attempt = next_attempt
            except Exception as exc:
                if self._stop_event.is_set():
                    return
                logger.warning("Gemini Live session error: %s", exc, exc_info=True)
                next_attempt = await self._backoff_or_die(attempt, connected_at, str(exc))
                if next_attempt is None:
                    return
                attempt = next_attempt

    async def _sleep_interruptible(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while not self._stop_event.is_set() and time.monotonic() < end:
            await asyncio.sleep(min(0.2, max(0.0, end - time.monotonic())))

    async def _wait_setup_complete(self, ws: Any) -> None:
        deadline = time.monotonic() + SETUP_TIMEOUT_S
        while not self._stop_event.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Gemini Live setupComplete timed out")
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=min(0.25, remaining))
            except TimeoutError:
                continue
            frame = self._parse_frame(raw)
            if frame and "setupComplete" in frame:
                return
            if frame:
                self._handle_frame(frame)

    async def _pump(self, ws: Any) -> bool:
        sender = asyncio.create_task(self._send_loop(ws))
        receiver = asyncio.create_task(self._recv_loop(ws))
        try:
            done, pending = await asyncio.wait(
                {sender, receiver},
                return_when=asyncio.FIRST_COMPLETED,
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                exc = task.exception()
                if exc is not None and not isinstance(exc, asyncio.CancelledError):
                    raise exc
            if receiver in done and not receiver.cancelled():
                return bool(receiver.result())
            return False
        finally:
            if not sender.done():
                sender.cancel()
            if not receiver.done():
                receiver.cancel()

    async def _send_loop(self, ws: Any) -> None:
        wake = self._ws_wake
        assert wake is not None
        audio_stream_open = False
        last_audio_at = 0.0
        # Discord uses DTX (stops sending RTP packets the instant the speaker pauses).
        # Gemini Live's server-side VAD needs either silence frames or audioStreamEnd
        # to know the speaker finished their turn.
        stream_end_gap_s = 0.65

        while not self._stop_event.is_set():
            sent_any = False
            while True:
                try:
                    ctrl = self._ctrl_queue.get_nowait()
                except queue.Empty:
                    break
                await ws.send(json.dumps(ctrl))
                sent_any = True

            # Batch any pending mic PCM chunks into one frame to reduce WS overhead.
            pcm_parts: list[bytes] = []
            while True:
                try:
                    pcm_parts.append(self._audio_queue.get_nowait())
                except queue.Empty:
                    break
            if pcm_parts:
                pcm = b"".join(pcm_parts)
                await ws.send(json.dumps({
                    "realtimeInput": {
                        "audio": {
                            "data": base64.b64encode(pcm).decode("ascii"),
                            "mimeType": f"audio/pcm;rate={INPUT_SAMPLE_RATE}",
                        }
                    }
                }))
                audio_stream_open = True
                last_audio_at = time.monotonic()
                sent_any = True
            elif audio_stream_open and (time.monotonic() - last_audio_at) >= stream_end_gap_s:
                await ws.send(json.dumps({"realtimeInput": {"audioStreamEnd": True}}))
                audio_stream_open = False
                logger.info("Gemini Live audioStreamEnd sent after %.2fs Discord DTX pause",
                            time.monotonic() - last_audio_at)
                sent_any = True

            if not sent_any:
                wake.clear()
                wait_s = 0.15 if audio_stream_open else 0.25
                try:
                    await asyncio.wait_for(wake.wait(), timeout=wait_s)
                except TimeoutError:
                    pass

    def _has_pending_playout(self) -> bool:
        sink = self._sink
        if sink is None:
            return False
        pending_fn = getattr(sink, "pending", None)
        if not callable(pending_fn):
            return False
        try:
            return bool(pending_fn())
        except Exception:
            logger.debug("Gemini Live sink.pending() failed", exc_info=True)
            return False

    def _go_away_ready(self) -> bool:
        deadline = self._go_away_deadline
        if deadline is None:
            return False
        if not self._model_turn_open and not self._has_pending_playout():
            return True
        return time.monotonic() >= deadline

    async def _recv_loop(self, ws: Any) -> bool:
        """Read server frames until stop, clean close, or goAway rotation.

        Returns True when rotation was requested via ``goAway``, False on a normal
        WebSocket close (1000/1001) or stop signal.
        """
        from websockets.exceptions import ConnectionClosedOK

        while not self._stop_event.is_set():
            if self._go_away_ready():
                return True
            try:
                if self._go_away_deadline is not None:
                    remaining = max(0.01, self._go_away_deadline - time.monotonic())
                    raw = await asyncio.wait_for(ws.recv(), timeout=min(0.1, remaining))
                else:
                    raw = await ws.recv()
            except TimeoutError:
                continue
            except ConnectionClosedOK:
                return self._go_away_deadline is not None
            if self._stop_event.is_set():
                return False
            frame = self._parse_frame(raw)
            if frame is None:
                continue
            if self._handle_frame(frame):
                return True
        return False

    @staticmethod
    def _parse_frame(raw: Any) -> Optional[dict[str, Any]]:
        try:
            text = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except (ValueError, TypeError, UnicodeDecodeError):
            return None

    def _finish_input_utterance(self) -> None:
        if not self._in_utterance and not self._input_transcript_parts:
            return
        self._utterance_seq += 1
        utterance_id = f"u{self._utterance_seq}"
        transcript = "".join(self._input_transcript_parts).strip()
        self._input_transcript_parts.clear()
        self._in_utterance = False
        if self._on_speech_stopped is not None:
            try:
                self._on_speech_stopped(utterance_id)
            except Exception:
                logger.debug("Gemini Live on_speech_stopped failed", exc_info=True)
        if transcript and self._on_transcript is not None:
            try:
                self._on_transcript(transcript, utterance_id)
            except Exception:
                logger.debug("Gemini Live on_transcript failed", exc_info=True)

    def _handle_frame(self, frame: dict[str, Any]) -> bool:
        """Process one server frame. Returns True when the caller should rotate/reconnect."""
        resumption = frame.get("sessionResumptionUpdate")
        if isinstance(resumption, dict) and resumption.get("resumable", True):
            handle = str(resumption.get("newHandle") or "").strip()
            if handle:
                self._resume_handle = handle

        if "goAway" in frame and self._go_away_deadline is None:
            self._go_away_deadline = time.monotonic() + _GO_AWAY_DRAIN_TIMEOUT_S
            logger.info("Gemini Live goAway received; rotating connection once playout drains")

        cancellation = frame.get("toolCallCancellation")
        if isinstance(cancellation, dict):
            self._handle_tool_call_cancellation(cancellation)

        server_content = frame.get("serverContent")
        if isinstance(server_content, dict):
            self._handle_server_content(server_content)

        tool_call = frame.get("toolCall")
        if isinstance(tool_call, dict):
            self._handle_tool_call(tool_call)

        return self._go_away_ready()

    def _handle_tool_call_cancellation(self, cancellation: dict[str, Any]) -> None:
        raw_ids = cancellation.get("ids")
        if not isinstance(raw_ids, list):
            return
        with self._call_lock:
            for raw_id in raw_ids:
                cid = str(raw_id or "").strip()
                if cid:
                    self._cancelled_calls.add(cid)
                    self._call_names.pop(cid, None)

    def _handle_server_content(self, server_content: dict[str, Any]) -> None:
        if server_content.get("interrupted"):
            self.cancel_response()
            self._response_had_audio = False
            self._model_turn_open = False

        in_tr = server_content.get("inputTranscription")
        if isinstance(in_tr, dict):
            chunk = str(in_tr.get("text") or "")
            if chunk:
                if not self._in_utterance:
                    self._in_utterance = True
                    if self._on_speech_started is not None:
                        try:
                            self._on_speech_started()
                        except Exception:
                            logger.debug("Gemini Live on_speech_started failed", exc_info=True)
                self._input_transcript_parts.append(chunk)

        out_tr = server_content.get("outputTranscription")
        if isinstance(out_tr, dict):
            chunk = str(out_tr.get("text") or "")
            if chunk:
                self._output_transcript_parts.append(chunk)

        model_turn = server_content.get("modelTurn")
        if isinstance(model_turn, dict):
            self._handle_model_turn(model_turn)

        if server_content.get("turnComplete"):
            if self._in_utterance or self._input_transcript_parts:
                self._finish_input_utterance()
            out_text = "".join(self._output_transcript_parts).strip()
            self._output_transcript_parts.clear()
            self._last_response_spoke = bool(self._response_had_audio or len(out_text.split()) >= 2)
            self._response_had_audio = False
            self._model_turn_open = False

    def _handle_model_turn(self, model_turn: dict[str, Any]) -> None:
        self._model_turn_open = True
        if self._in_utterance or self._input_transcript_parts:
            self._finish_input_utterance()
        for part in model_turn.get("parts") or []:
            if not isinstance(part, dict):
                continue
            inline = part.get("inlineData")
            if not isinstance(inline, dict):
                continue
            b64_data = inline.get("data")
            mime = str(inline.get("mimeType") or "")
            if not b64_data or (mime and "audio" not in mime.lower()):
                continue
            try:
                pcm_24k = base64.b64decode(b64_data)
            except (ValueError, TypeError):
                continue
            if pcm_24k and self._sink is not None:
                self._response_had_audio = True
                self._sink.write(pcm_24k)

    def _handle_tool_call(self, tool_call: dict[str, Any]) -> None:
        if self._in_utterance or self._input_transcript_parts:
            self._finish_input_utterance()
        for fc in tool_call.get("functionCalls") or []:
            if not isinstance(fc, dict):
                continue
            name = str(fc.get("name") or "").strip()
            if not name:
                continue
            raw_id = str(fc.get("id") or "").strip()
            with self._call_lock:
                if raw_id and raw_id in self._cancelled_calls:
                    self._cancelled_calls.discard(raw_id)
                    continue
                if raw_id:
                    call_id = raw_id
                else:
                    self._call_seq += 1
                    call_id = f"call_{self._call_seq}"
                self._call_names[call_id] = name
            args = fc.get("args")
            args_json = json.dumps(args if isinstance(args, dict) else {})
            if self._on_function_call is not None:
                try:
                    self._on_function_call(name, call_id, args_json)
                except Exception:
                    logger.warning("Gemini Live on_function_call failed", exc_info=True)


__all__ = [
    "INPUT_SAMPLE_RATE",
    "OUTPUT_SAMPLE_RATE",
    "GeminiVoiceSession",
    "GeminiVoiceSurfaceConfig",
    "load_gemini_surface_config",
]
