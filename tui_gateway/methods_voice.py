"""Voice / TTS / wake-word JSON-RPC handlers and their process-global state (one mic, one speaker
per process). Bodies are rebound onto server.py's globals (method_ctx.bind_module), used bare.
"""

from __future__ import annotations

import contextlib
import json
import os
import threading

from .method_ctx import HandlerRegistry, bind_module

_registry = HandlerRegistry()
method = _registry.method
_profile_scoped = _registry.profile_scoped


# ── Voice state: HERMES_VOICE / HERMES_VOICE_TTS are runtime-only env flags (never config.yaml)
# so a prior session can't auto-start REC.

_voice_sid_lock = threading.Lock()
_voice_event_sid: str = ""
_voice_wake_owner: Optional[Transport] = None
# The transport that started the capture. A shared-owner (canonical) session is not in this process's
# ``_sessions``, so ``write_json`` cannot route its voice events by sid; they go to this caller instead.
_voice_event_transport: Optional[Transport] = None
# The session whose push-to-talk capture is live, and a generation that invalidates its callbacks
# when that session's voice mode goes off (a late transcript must not land after /voice off).
_voice_capture_sid: str = ""
_voice_capture_gen = 0


def _caller_transport():
    return current_transport() or _stdio_transport


def _voice_emit(event: str, payload: dict | None = None) -> None:
    """Emit toward the session that most recently turned voice on (empty sid = active session)."""
    with _voice_sid_lock:
        sid, transport = _voice_event_sid, _voice_event_transport
    _emit_on(transport, event, sid, payload)


def _emit_on(transport, event: str, sid: str, payload: dict | None) -> None:
    """``_emit`` with *transport* bound (``None``: keep the caller's)."""
    token = bind_transport(transport) if transport is not None else None
    try:
        _emit(event, sid, payload)
    finally:
        if token is not None:
            reset_transport(token)


def _resume_voice_wake() -> None:
    global _voice_wake_owner
    with _voice_sid_lock:
        owner, _voice_wake_owner = _voice_wake_owner, None
    if owner is not None:
        _wake_resume_if_owner(owner)


def _voice_mode_enabled() -> bool:
    return os.environ.get("HERMES_VOICE", "").strip() == "1"


def _session_voice_enabled(session_id) -> bool:
    """Push-to-talk gate: a shared-owner local session's own gateway ``/voice`` mode (what Ink's
    ``/voice on`` sets through slash.exec, T9); the sidecar's env flag for its own sessions."""
    try:
        from gateway.session_config import local_voice_enabled
        held = local_voice_enabled(session_id)
    except ImportError:
        held = None
    return _voice_mode_enabled() if held is None else held


def _set_session_voice_off(session_id) -> bool:
    """Turn a shared-owner session's own voice mode off (spoken stop, no-speech limit); False when
    no owner in this process holds it (the sidecar's env flag is the state)."""
    try:
        from gateway.session_config import set_local_voice_mode
        return set_local_voice_mode(session_id, "off") is True
    except ImportError:
        return False


def _stop_session_voice_capture(session_id) -> None:
    """End *session_id*'s live capture (not another session's) and drop its late text callbacks."""
    global _voice_capture_gen
    with _voice_sid_lock:
        if not session_id or session_id != _voice_capture_sid:
            return
        _voice_capture_gen += 1
    with contextlib.suppress(Exception):
        from hermes_cli.voice import stop_continuous
        stop_continuous()
    _resume_voice_wake()


def _capture_live() -> bool:
    try:
        from hermes_cli.voice import is_continuous_active
    except ImportError:  # an older voice wrapper without the probe
        return False
    return bool(is_continuous_active())


def _voice_capture_callback(fn):
    """*fn* while the capture it was registered for is still current; a no-op once invalidated."""
    with _voice_sid_lock:
        gen = _voice_capture_gen

    def call(*args):
        with _voice_sid_lock:
            current = gen == _voice_capture_gen
        if current:
            fn(*args)
    return call


def _voice_tts_enabled() -> bool:
    return os.environ.get("HERMES_VOICE_TTS", "").strip() == "1"


def _end_voice_chat(*, stop_loop: bool, stop_tts: bool) -> None:
    """Flip voice + TTS off; optionally halt the continuous loop / cut live TTS (best-effort)."""
    os.environ["HERMES_VOICE"] = os.environ["HERMES_VOICE_TTS"] = "0"
    if stop_loop:
        with contextlib.suppress(Exception):
            from hermes_cli.voice import stop_continuous
            stop_continuous()
    if stop_tts:
        with contextlib.suppress(Exception):
            _tts_stream_stop(user_barge=False)


def _end_session_voice_chat(session_id, *, stop_loop: bool, stop_tts: bool) -> None:
    """A stop phrase (spoken, typed or full-duplex) ends *session_id*'s voice chat: a shared-owner
    session through its own mode (which ends only its capture); else the sidecar's env flags."""
    if not _set_session_voice_off(session_id):
        _end_voice_chat(stop_loop=stop_loop, stop_tts=stop_tts)
    elif stop_tts:
        with contextlib.suppress(Exception):
            _tts_stream_stop(user_barge=False)


def _tts_lease_async(lease: str, active: bool) -> None:
    """Acquire/release a TTS lease off the RPC thread (acquiring warms a local engine; must not
    block the toggle's reply). Best-effort."""
    def _run():
        try:
            from speech.synthesis.lifecycle import acquire_tts_lease, release_tts_lease
            (acquire_tts_lease if active else release_tts_lease)(lease)
        except Exception as e:
            logger.debug("voice: tts lease %s active=%s failed: %s", lease, active, e)
    from agent.memory_provider import spawn_context_thread
    spawn_context_thread(_run, name=f"tts-lease-{lease}").start()


def _running_sessions() -> list:
    with _sessions_lock:
        return [s for s in _sessions.values() if s.get("running")]


def _any_session_running() -> bool:
    """Voice busy-probe: silent captures during a long turn don't count toward the no-speech limit."""
    try:
        return bool(_running_sessions())
    except Exception:
        return False


# ── Streaming TTS: one pipeline per process (one speaker); a new turn's pipeline barges in on
# the previous. Token deltas feed a sentence-buffering consumer (stream_tts_to_speaker).

_tts_stream_lock = threading.Lock()
_tts_stream_state: Optional[dict] = None


def _tts_stream_begin() -> Optional[queue.Queue]:
    """Start a per-turn streaming TTS consumer; None when TTS can't stream."""
    if not _voice_tts_enabled():
        return None
    try:
        from tools.tts_tool import check_tts_requirements
        from speech.synthesis.speaker import stream_tts_to_speaker
        if not check_tts_requirements():
            return None
    except Exception:
        return None
    _tts_stream_stop()
    from agent.memory_provider import spawn_context_thread
    text_queue: queue.Queue = queue.Queue()
    stop, done = threading.Event(), threading.Event()
    spawn_context_thread(stream_tts_to_speaker, name="voice-tts-stream", args=(text_queue, stop, done)).start()
    global _tts_stream_state
    with _tts_stream_lock:
        _tts_stream_state = {"stop": stop, "done": done}
    return text_queue


def _tts_stream_stop(user_barge: bool = True) -> None:
    """Cut in-flight streaming TTS and every ``voice.tts`` reply being read (a shared-gateway TUI
    speaks through that RPC). *user_barge* latches the interruption for the next turn's model note;
    ``False`` for mode changes (/voice off)."""
    global _tts_stream_state
    with _tts_stream_lock:
        state, _tts_stream_state = _tts_stream_state, None
    with _fd_listener_lock:  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        reading = [stop for stop, done in _fd_speak_pipelines if not done.is_set()]  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    if state is None and not reading:
        return
    for stop in reading:
        stop.set()
    if user_barge and (reading or not state["done"].is_set()):
        import traceback
        from speech.synthesis.streaming import mark_speech_interrupted
        logger.debug("TTS CUT: _tts_stream_stop(user_barge=True) — new turn or "
                     "interrupt cutting in-flight TTS\n%s", "".join(traceback.format_stack()))
        mark_speech_interrupted()
    if state is not None:
        state["stop"].set()
    with contextlib.suppress(Exception):
        from speech.voice.mode import stop_playback
        stop_playback()


def _voice_cfg_dict() -> dict:
    """Shape-safe ``voice:`` block (no deep-merged defaults: any YAML shape possible; bad → {}).

    ``_load_cfg()`` does not deep-merge DEFAULT_CONFIG, so both the root AND ``voice`` may be any YAML
    scalar / list / None. A hand-edit like ``voice: true`` or a malformed top-level config that parses to a
    scalar would otherwise break ``.get("…")`` and take every ``voice.*`` branch down with it (review
    round-3..7 review on 19835). Coerce through ``isinstance`` at every level so malformed config falls back
    to an empty dict instead of crashing /voice. See #19835.
    """
    cfg = _load_cfg()
    voice_cfg = cfg.get("voice") if isinstance(cfg, dict) else None
    return voice_cfg if isinstance(voice_cfg, dict) else {}


def _voice_cfg_number(value, default):
    """Numeric config value, else *default*; bool excluded (``silence_threshold: true`` ≠ 1)."""
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else default


def _voice_status_payload(**extra) -> dict:
    """``{enabled, record_key, tts, **extra}``: record_key (default ``ctrl+b``) rides every voice.toggle
    branch so a tts toggle never resets a custom binding."""
    record_key = _voice_cfg_dict().get("record_key")
    record_key = record_key if isinstance(record_key, str) and record_key else "ctrl+b"
    return {"enabled": _voice_mode_enabled(), "record_key": record_key, "tts": _voice_tts_enabled(), **extra}


# ── Wake word ("Hey Hermes"): process-global detector (one mic). The first eligible transport
# to call wake.start owns it until stop, disconnect, or stream failure; on detection we emit
# wake.detected and the client opens a session + its own capture. The detector yields the mic
# to voice.record (pause/resume) and to the desktop's browser mic (wake.pause/resume RPCs).
_wake_lock = threading.Lock()
_wake_owner_transport: Optional[Transport] = None
_wake_owner_surface = ""


def _wake_owner_snapshot():
    with _wake_lock:
        return _wake_owner_transport, _wake_owner_surface


def _release_wake_for_transport(transport: Transport) -> bool:
    """Release the wake lease iff ``transport`` is the current gateway owner."""
    global _wake_owner_transport, _wake_owner_surface
    with _wake_lock:
        if _wake_owner_transport is not transport:
            return False
        _wake_owner_transport, _wake_owner_surface = None, ""
    try:
        from speech.wake_word.listener import stop_listening
        stop_listening(owner=transport)
    except Exception as e:
        logger.debug("wake stop failed: %s", e)
    return True


def _release_gateway_wake_owner() -> bool:
    owner, _surface = _wake_owner_snapshot()
    return owner is not None and _release_wake_for_transport(owner)


_wake_resume_retry_lock = threading.Lock()
_wake_resume_retry_active = False


def _wake_resume_if_owner(owner: Transport, *, retry_seconds: float = 15.0,
                          retry_interval: float = 1.0) -> bool:
    """Resume the wake detector for ``owner``, self-healing a busy microphone: reopening right after
    a voice turn can fail while the device is still being released (browser WebRTC tracks release
    async), so an exception retries in a background thread until it sticks, the lease changes hands,
    or ``retry_seconds`` elapses. ``False`` (lease gone / other owner) is final — never retried."""
    from speech.wake_word.listener import resume_listening
    try:
        return resume_listening(owner=owner)
    except Exception as e:
        logger.debug("wake resume failed (will retry): %s", e)
    global _wake_resume_retry_active
    with _wake_resume_retry_lock:
        if _wake_resume_retry_active:
            return False
        _wake_resume_retry_active = True

    def _retry() -> None:
        global _wake_resume_retry_active
        deadline = time.monotonic() + retry_seconds
        try:
            while time.monotonic() < deadline:
                time.sleep(retry_interval)
                with contextlib.suppress(Exception):
                    if resume_listening(owner=owner):
                        logger.info("wake: detector resumed after retry")
                    return  # False — detector gone or lease moved: stop, don't fight it.
            logger.warning("wake: could not resume detector after voice turn "
                           "(microphone still busy?) — toggle the wake word to re-arm")
        finally:
            with _wake_resume_retry_lock:
                _wake_resume_retry_active = False
    threading.Thread(target=_retry, daemon=True, name="wake-resume-retry").start()
    return False


def _persist_wake_enabled(enabled: bool) -> str:
    """Write ``wake_word.enabled``; only for explicit gestures (ear toggle, /wake on|off).
    ``""`` on success, else why the write failed (the caller reports it to the user)."""
    try:
        from hermes_cli.config_backend import finish_interactive_config_save, write_config_key
        from hermes_constants import get_hermes_home, mkdir_under_hermes_home
        path = get_hermes_home() / "config.yaml"
        mkdir_under_hermes_home(path.parent)
        write_config_key(path, "wake_word.enabled", enabled)
        finish_interactive_config_save(path)
        return ""
    except Exception as e:
        logger.warning("wake: failed to persist wake_word.enabled=%s: %s", enabled, e)
        return str(e) or type(e).__name__


def _saved_wake_enabled() -> object:
    """``wake_word.enabled`` as this profile's own config file has it right now (``None``: unset)."""
    from hermes_cli.config import read_user_config_raw
    from hermes_constants import get_hermes_home
    section = (read_user_config_raw(get_hermes_home() / "config.yaml") or {}).get("wake_word")
    return section.get("enabled") if isinstance(section, dict) else None


def _saved_wake_token(value: object) -> str:
    """A saved ``wake_word.enabled`` as an opaque token (``"null"`` when unset): a client that
    could not get its enable saved echoes it back as ``persist_if`` so a retry only writes over
    the same state, never over a later choice made elsewhere."""
    return json.dumps(value, default=str)


def _settle_enabling_gesture(transport, saved: object) -> dict | None:
    """After a ``persist: true`` start: write ``enabled: true`` only if the file still holds what
    it held when the gesture began (compare-and-set). If another surface wrote meanwhile, its
    choice is the latest intent: on stays on (nothing to write); off stops this listener and
    returns ``None``. Otherwise the reply fields; when the write (or the re-read) fails, the
    listener keeps running for the session and ``persist_error`` / ``persist_if`` say so."""
    from speech.wake_word.phrases import wake_on
    unsaved = {"enabled_persisted": False, "persist_if": _saved_wake_token(saved)}
    try:
        now = _saved_wake_enabled()
    except Exception as e:  # health: allow BLE001 -- the listener already runs; an unreadable config must not orphan it, the caller reports it
        return {**unsaved, "persist_error": str(e) or type(e).__name__}
    if now != saved:
        if wake_on(now):
            return {"enabled_persisted": False}
        _release_wake_for_transport(transport)
        return None
    error = _persist_wake_enabled(True)
    return {**unsaved, "persist_error": error} if error else {"enabled_persisted": True}


def _owner_result(rid, field: str, ok, **extra) -> dict:
    """``{field: ok, reason: None | "not_owner", **extra}`` for the owner-gated wake RPCs."""
    return _ok(rid, {field: ok, "reason": None if ok else "not_owner", **extra})


def _frame_fields(frame: dict) -> dict:
    return {"sample_rate": frame.get("sample_rate", 16000), "frame_length": frame.get("frame_length", 1280)}


def _wake_probe(cfg: dict, params: dict, surface: str) -> tuple[str, dict]:
    """``(capture_mode, requirements)``; capture stamped so the probe matches what would arm.
    Desktop (gui) prefers client capture (Mac mic → wake.feed PCM); CLI/TUI stay local."""
    from speech.wake_word.listener import check_wake_word_requirements, resolve_capture_mode
    prefer_client = surface in ("gui", "desktop") or bool(params.get("client_capture"))
    capture_mode = resolve_capture_mode(cfg, prefer_client=prefer_client)
    return capture_mode, check_wake_word_requirements({**cfg, "capture": capture_mode})


def _wake_detect_handler(transport, sid: str, phrase: str, new_session: bool):
    """On-detect callback: pause, verify ownership, emit ``wake.detected`` on the owner's transport."""
    def _on_detect() -> None:
        from speech.wake_word.listener import get_last_match, owns_listener, pause_listening
        if not pause_listening(owner=transport) or not owns_listener(transport):
            return
        if _transport_is_dead(transport):
            _release_wake_for_transport(transport)
            return
        # Multi-phrase engines report WHICH phrase/profile fired; single-phrase engines fall back.
        matched_phrase, matched_profile = get_last_match() or (phrase, "")
        logger.info("wake.detected: emitting to sid=%r (transport=%s, profile=%r)",
                    sid, type(transport).__name__, matched_profile)
        token = bind_transport(transport)
        try:
            _emit("wake.detected", sid, {
                "phrase": matched_phrase or phrase, "profile": matched_profile or None,
                # detached-spawn: ok — not a spawn: a wake.detected event field
                "start_new_session": new_session})
        finally:
            reset_transport(token)
    return _on_detect


@method("gateway.capabilities")
def _(rid, params: dict) -> dict:
    """What THIS BUILD enforces (a client withholds unless advertised), sourced from the enforcing
    module, never config: a believed-but-absent capability is worse. ``resumed_handshake`` is read
    from the CONNECTION's own transport — the authority answers ``client.hello``, so a socket
    without one says False rather than advertising a fold that would answer -32601."""
    from hermes_cli.active_sessions import PER_SESSION_EXCLUSIVE_SUBMIT
    return _ok(rid, {"per_session_exclusive_submit": bool(PER_SESSION_EXCLUSIVE_SUBMIT),
                     "resumed_handshake": bool(getattr(_caller_transport(), "has_session_authority", False))})


@method("client.capabilities")
def _(rid, params: dict) -> dict:
    """What the calling client handles. ``server_requests: true`` marks this connection as one that answers
    server→client requests; a WebSocket client that never sends it gets every such request failed fast
    instead of stalling the agent for the deadline (#112548). The application (and its answer) is the
    shared ``connection_capabilities`` seam — ``client.hello`` applies the same declaration on its fold."""
    from tui_gateway.connection_capabilities import ClientCapabilitiesRefused, apply_client_capabilities
    try:
        return _ok(rid, apply_client_capabilities(_caller_transport(), params))
    except ClientCapabilitiesRefused as exc:
        return _err(rid, 4001, str(exc))


@method("client.activity")
def _(rid, params: dict) -> dict:
    """Whether the user is at the calling client, for the sessions it shows (gateway/session_presence.py).
    A transport that keeps no presence accepts it and keeps nothing."""
    from gateway.session_presence import report
    if problem := report(_caller_transport(), params):
        return _err(rid, 4001, problem)
    return _ok(rid, {})


@method("ping")
def _(rid, params: dict) -> dict:
    """Cheapest liveness probe, answered on the WS reader thread (works while every agent is mid-turn)
    so the desktop can tell a half-open socket after sleep/wake."""
    return _ok(rid, {"pong": True})


@method("wake.start")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Arm the wake-word listener for the calling surface ("tui" | "gui"); ``{started: False,
    reason}`` when disabled/owned/not ready. ``persist: true`` (explicit gesture) arms with
    ``enabled`` on in memory and writes ``wake_word.enabled: true`` only once the listener has
    started, so a refusal or failure leaves the config file untouched; auto-arm callers omit it."""
    global _wake_owner_transport, _wake_owner_surface
    surface = str(params.get("surface") or "auto").strip().lower()
    transport = _caller_transport()

    def refused(reason, **extra):
        return _ok(rid, {"started": False, "reason": reason, **extra})
    try:
        from speech.wake_word.listener import (
            WakeWordInUse, detector_frame_info, load_wake_word_config, owns_listener,
            start_listening, unheard_phrases, wake_phrase, wake_surface_enabled)
        from speech.wake_word.phrases import NoHearablePhrase
    except Exception as e:
        return _err(rid, 5026, f"wake module unavailable: {e}")
    cfg = load_wake_word_config()
    capture_mode, reqs = _wake_probe(cfg, params, surface)
    # Requirements first: a gesture on an un-armable setup must refuse WITHOUT flipping
    # wake_word.enabled — else config says on while nothing can arm.
    if not reqs["available"]:
        logger.warning("wake.start(%s): not available — %s", surface, reqs.get("hint"))
        return refused("unavailable", hint=reqs.get("hint") or "", capture=capture_mode)
    enable_on_start = bool(params.get("persist")) and not cfg.get("enabled")
    saved_enabled = _saved_wake_enabled() if enable_on_start else None
    # A retry of an enable that could not be saved: only over the state it was refused on.
    if enable_on_start and params.get("persist_if") is not None \
            and params["persist_if"] != _saved_wake_token(saved_enabled):
        return refused("disabled_elsewhere")
    if enable_on_start:
        cfg = {**cfg, "enabled": True}
    if not wake_surface_enabled(surface, cfg):
        # "disabled" (persist:true can turn it on) vs "disabled_for_surface" (explicit
        # wake_word.surface choice, which persist does NOT override).
        reason = "disabled" if not cfg.get("enabled") else "disabled_for_surface"
        logger.info("wake.start(%s): %s (enabled=%s, surface=%s)",
                    surface, reason, cfg.get("enabled"), cfg.get("surface"))
        return refused(reason)
    existing_owner, existing_surface = _wake_owner_snapshot()
    if existing_owner is not None and (_transport_is_dead(existing_owner) or not owns_listener(existing_owner)):
        _release_wake_for_transport(existing_owner)
        existing_owner, existing_surface = None, ""
    if existing_owner is not None and existing_owner is not transport:
        return refused("owned", owner_surface=existing_surface)
    try:
        on_detect = _wake_detect_handler(transport, str(params.get("session_id") or ""),
                                         wake_phrase(cfg), bool(cfg.get("start_new_session", True)))
        start_listening(on_detect, owner=transport, config=cfg,
                        external_audio=capture_mode == "client")
    except WakeWordInUse:
        return refused("owned", owner_surface=existing_surface or None)
    except NoHearablePhrase as e:  # the engine logged each phrase it dropped
        return refused("unheard", unheard=[entry.wire() for entry in e.unheard])
    except Exception as e:
        logger.warning("wake.start(%s): failed to start listener: %s", surface, e)
        if isinstance(e, ValueError):  # the wake_word config names a model or provider that cannot run
            return refused("misconfigured", hint=str(e))
        return _err(rid, 5026, str(e))
    with _wake_lock:
        _wake_owner_transport, _wake_owner_surface = transport, surface
    settled = _settle_enabling_gesture(transport, saved_enabled) if enable_on_start else {"enabled_persisted": False}
    if settled is None:  # another surface turned wake off while this gesture armed
        return refused("disabled_elsewhere")
    frame = detector_frame_info()
    logger.info("wake.start(%s): listening for %r (%s) capture=%s frame=%s",
                surface, reqs["phrase"], reqs["provider"], capture_mode, frame.get("frame_length"))
    return _ok(rid, {
        "started": True, "phrase": reqs["phrase"], "provider": reqs["provider"],
        "owner_surface": surface, "capture": capture_mode, **settled,
        "unheard": unheard_phrases(), **_frame_fields(frame)})


@method("wake.stop")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Stop this surface's listener; ``persist: true`` also writes ``wake_word.enabled: false``."""
    stopped = _release_wake_for_transport(_caller_transport())
    disabled_persisted = False
    if params.get("persist"):
        try:
            from speech.wake_word.listener import load_wake_word_config
            currently_enabled = bool(load_wake_word_config().get("enabled"))
        except Exception:
            currently_enabled = True
        disabled_persisted = currently_enabled and not _persist_wake_enabled(False)
    return _owner_result(rid, "stopped", stopped, disabled_persisted=disabled_persisted)


@method("wake.pause")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Release the mic (e.g. while the desktop's browser captures audio)."""
    try:
        from speech.wake_word.listener import pause_listening
        paused = pause_listening(owner=_caller_transport())
        logger.info("wake.pause: detector paused=%s", paused)
    except Exception as e:
        logger.debug("wake.pause failed: %s", e)
        paused = False
    return _owner_result(rid, "paused", paused)


@method("wake.resume")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Reclaim the mic after a pause; no-op if the listener isn't armed."""
    resumed = _wake_resume_if_owner(_caller_transport())
    logger.info("wake.resume: detector resumed=%s", resumed)
    return _owner_result(rid, "resumed", resumed)


@method("wake.status")
@_profile_scoped
def _(rid, params: dict) -> dict:
    try:
        from speech.wake_word.listener import (
            audio_is_silent, detector_frame_info, engine_error, get_input_device_status, is_listening,
            load_wake_word_config, owns_listener, silent_audio_hint, unheard_phrases)
        cfg = load_wake_word_config()
        probe_capture, reqs = _wake_probe(cfg, params, str(params.get("surface") or "").strip().lower())
        owner, owner_surface = _wake_owner_snapshot()
        owned_by_caller = owns_listener(_caller_transport())
        listening = owned_by_caller and is_listening()
        silent = listening and audio_is_silent()
        input_device = get_input_device_status(cfg)
        hint = reqs.get("hint", "")
        if input_device.get("error") and not hint:
            hint = f"Wake-word input device could not be resolved: {input_device['error']}"
        if silent and not hint:
            hint = silent_audio_hint(input_device)
        failing = engine_error() if listening else ""
        if failing and not hint:
            hint = f"The wake engine fails on every frame, so the phrase cannot be detected: {failing}"
        # Effective capture: prefer the *armed* detector over config/auto, else with capture:auto
        # a bare status probe reports "local" and the desktop never reattaches the PCM feeder.
        frame = detector_frame_info()
        if owned_by_caller and (frame.get("external_audio") or listening):
            capture = "client" if frame.get("external_audio") else "local"
        else:
            capture = probe_capture or reqs.get("capture") or str(cfg.get("capture") or "auto")
        # `enabled` is config truth (clients re-arm after a voice turn from it); `audio_silent` =
        # armed but deaf despite an open stream (see the platform-specific hint).
        return _ok(rid, {
            "listening": listening, "owned_by_caller": owned_by_caller,
            "owner_surface": owner_surface if owner is not None else None,
            "phrase": reqs["phrase"], "provider": reqs["provider"],
            "configured_surface": str(cfg.get("surface") or "auto"),
            "input_device": input_device, "available": reqs["available"], "hint": hint,
            "enabled": bool(cfg.get("enabled")), "audio_silent": silent, "engine_error": failing,
            "capture": capture,
            "local_input_available": bool(reqs.get("local_input_available")),
            "unheard": unheard_phrases() if owned_by_caller else [], **_frame_fields(frame)})
    except Exception as e:
        return _err(rid, 5026, str(e))


@method("wake.feed")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """Push client-captured PCM (``pcm``/``pcm_b64``: base64 int16 mono LE, 16 kHz only) into the
    armed detector (``capture: "client"``) — mic-less remote backends can run openWakeWord."""
    raw_b64 = params.get("pcm") or params.get("pcm_b64") or ""
    if not isinstance(raw_b64, str) or not raw_b64.strip():
        return _err(rid, 4001, "wake.feed requires base64 pcm")
    import base64
    try:
        pcm = base64.b64decode(raw_b64, validate=False)
    except Exception as e:
        return _err(rid, 4001, f"invalid base64 pcm: {e}")
    if not pcm:
        return _ok(rid, {"fed": False, "reason": "empty"})
    if len(pcm) > 64000:  # soft cap: 2s of 16 kHz int16 mono
        return _err(rid, 4001, "pcm frame too large")
    if params.get("sample_rate") is not None and int(params["sample_rate"]) not in (0, 16000):
        return _err(rid, 4001, "wake.feed only accepts 16 kHz PCM")
    try:
        from speech.wake_word.listener import feed_audio
        ok = feed_audio(owner=_caller_transport(), pcm_int16=pcm)
    except Exception as e:
        logger.debug("wake.feed failed: %s", e)
        return _err(rid, 5026, str(e))
    return _owner_result(rid, "fed", bool(ok))


def _voice_toggle_status(rid, params: dict) -> dict:
    # Mirrors CLI _show_voice_status: STT/TTS availability tells the user WHY voice isn't
    # working; record_key lets the TUI bind and display the shortcut.
    payload = _voice_status_payload()
    try:
        from speech.voice.mode import check_voice_requirements
        reqs = check_voice_requirements(list_devices=True)
        payload.update({k: bool(reqs.get(k)) for k in ("available", "audio_available", "stt_available")},
                       details=reqs.get("details") or "")
    except Exception as e:
        # Optional transcription deps — /voice status must always answer.
        logger.warning("voice.toggle status: requirements probe failed: %s", e)
    return _ok(rid, payload)


def _voice_toggle_mode(rid, params: dict) -> dict:
    enabled = params.get("action") == "on"
    os.environ["HERMES_VOICE"] = "1" if enabled else "0"
    stop_hint = ""
    if enabled:
        # Spoken-stop hint for the client; sourced from voice.stop_phrases, empty when disabled.
        with contextlib.suppress(Exception):
            from speech.voice_mode_transcript import voice_stop_hint
            stop_hint = voice_stop_hint()
        # Speech output already on → warm the engine now, not on the first reply.
        if _voice_tts_enabled():
            _tts_lease_async("tui:voice-tts", True)
        # CLI parity (_enable_voice_mode): voice.auto_tts turns speech output on with the mode.
        elif is_truthy_value(_voice_cfg_dict().get("auto_tts"), default=False):  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
            _set_voice_tts(True)
    else:
        # The continuous loop holds the microphone; tear it down with the mode.
        try:
            from hermes_cli.voice import stop_continuous
            stop_continuous()
        except ImportError:
            pass
        except Exception as e:
            logger.warning("voice: stop_continuous failed during toggle off: %s", e)
        _set_voice_tts(False)  # TTS is toggled independently later
    return _ok(rid, _voice_status_payload(stop_hint=stop_hint))


def _set_voice_tts(on: bool) -> None:
    """Flip TTS; off silences live speech. The lease pre-loads the engine (on) / releases it (off)."""
    os.environ["HERMES_VOICE_TTS"] = "1" if on else "0"
    if not on:
        _tts_stream_stop(user_barge=False)
    _tts_lease_async("tui:voice-tts", on)


def _voice_toggle_tts(rid, params: dict) -> dict:
    if not _voice_mode_enabled():
        return _err(rid, 4014, "enable voice mode first: /voice on")
    _set_voice_tts(not _voice_tts_enabled())
    return _ok(rid, _voice_status_payload())


_VOICE_TOGGLE_ACTIONS = {
    "status": _voice_toggle_status, "on": _voice_toggle_mode, "off": _voice_toggle_mode,
    "tts": _voice_toggle_tts}


@method("voice.toggle")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """CLI parity for ``/voice``: ``status``; ``on``/``off`` flip voice *mode* (off also tears
    down the continuous loop); ``tts`` toggles speech output (requires mode on)."""
    action = params.get("action", "status")
    handler = _VOICE_TOGGLE_ACTIONS.get(action) if isinstance(action, str) else None
    if handler is None:
        return _err(rid, 4013, f"unknown voice action: {action}")
    return handler(rid, params)


# voice.record callbacks: each terminal capture event resumes the wake detector so wake-triggered
# and manual captures coexist.
def _vr_transcript(payload: dict) -> None:
    _voice_emit("voice.transcript", payload)
    _resume_voice_wake()


def _vr_on_stop_phrase(t):
    # A SPOKEN bare stop phrase: end the chat like /voice off and emit a distinct signal so
    # clients end the conversation instead of treating it as a no-speech timeout.
    _end_session_voice_chat(_voice_capture_sid, stop_loop=False, stop_tts=True)
    _vr_transcript({"stop_phrase": True, "text": t})


def _vr_on_silent_limit():
    _set_session_voice_off(_voice_capture_sid)
    _vr_transcript({"no_speech_limit": True})


def _vr_on_status(state):
    _voice_emit("voice.status", {"state": state})
    if state == "idle":
        _resume_voice_wake()


@method("voice.record")
@_profile_scoped
def _(rid, params: dict) -> dict:
    """VAD-bounded push-to-talk. ``start`` emits ``voice.transcript`` when silence stops the
    capture; ``stop`` forces transcription. Three silent captures emit ``no_speech_limit``."""
    action = params.get("action", "start")
    wake_paused = False
    if action not in {"start", "stop"}:
        return _err(rid, 4019, f"unknown voice action: {action}")
    transport = _caller_transport()
    wake_owner, _surface = _wake_owner_snapshot()
    if wake_owner is not None and wake_owner is not transport:
        return _ok(rid, {"status": "busy", "reason": "wake_owned"})
    try:
        global _voice_event_sid, _voice_event_transport, _voice_wake_owner, _voice_capture_sid
        if action == "start" and not _session_voice_enabled(params.get("session_id")):
            return _err(rid, 4015, "voice mode is off — enable with /voice on")
        sid = params.get("session_id") or ""
        if _voice_capture_sid and sid != _voice_capture_sid and _capture_live():
            return _err(rid, 4016, "voice capture is busy in another session")
        with _voice_sid_lock:
            _voice_event_sid = sid or _voice_event_sid
            _voice_event_transport = transport
        if action == "stop":
            from hermes_cli.voice import stop_continuous
            stop_continuous(force_transcribe=True)
            _resume_voice_wake()
            return _ok(rid, {"status": "stopped"})
        # PTT barge-in (#40010): arming the mic cuts in-flight TTS so a stale
        # reply can't talk over the user — mirrors the CLI record-key handler.
        # user_barge=True also marks the speech interrupted for the next turn's
        # model note, and stop_playback() releases the file player.
        _tts_stream_stop(user_barge=True)
        from hermes_cli.voice import start_continuous
        # Busy probe holds the no-speech counter during long agent turns; safe to re-register every
        # start (older wrappers lack the setter).
        with contextlib.suppress(Exception):
            from hermes_cli.voice import set_voice_busy_probe
            set_voice_busy_probe(_any_session_running)
        # Shape-safe: malformed voice YAML falls back to documented defaults; an explicit numeric
        # max_recording_seconds <= 0 disables the cap (0.0).
        # Shape-safe lookups: malformed ``voice:`` YAML (bool/scalar/list) must not crash /voice with a 5025
        # — fall back to VAD defaults. Exclude ``bool`` from the numeric check since Python's bool is a
        # subclass of int — a hand-edit like ``silence_threshold: true`` would otherwise forward as ``1``
        # instead of falling back to the documented 200 / 3.0 defaults (review round-12 on #19835).
        voice_cfg = _voice_cfg_dict()
        max_rec = _voice_cfg_number(voice_cfg.get("max_recording_seconds"), 120.0)
        # Hand the mic to STT if the wake detector holds it; a terminal capture event resumes it.
        with contextlib.suppress(Exception):
            from speech.wake_word.listener import pause_listening
            wake_paused = pause_listening(owner=transport)
        if wake_paused:
            with _voice_sid_lock:
                _voice_wake_owner = transport
        live = _voice_capture_callback
        started = start_continuous(
            on_transcript=live(lambda t: _vr_transcript({"text": t})), on_status=_vr_on_status,
            on_silent_limit=live(_vr_on_silent_limit),
            silence_threshold=_voice_cfg_number(voice_cfg.get("silence_threshold"), 200),
            silence_duration=_voice_cfg_number(voice_cfg.get("silence_duration"), 3.0),
            auto_restart=False, max_recording_seconds=max_rec if max_rec > 0 else 0.0,
            on_stop_phrase=live(_vr_on_stop_phrase),
            on_partial=live(lambda t: _voice_emit("voice.partial", {"text": t})))
        if started is False:
            _resume_voice_wake()
        else:
            with _voice_sid_lock:
                _voice_capture_sid = sid
        return _ok(rid, {"status": "busy" if started is False else "recording"})
    except Exception as e:
        if wake_paused or action == "stop":
            _resume_voice_wake()
        if isinstance(e, ImportError):
            return _err(rid, 5025, "voice module not available — install audio dependencies")
        return _err(rid, 5025, str(e))


@method("voice.tts")
@_profile_scoped
def _(rid, params: dict) -> dict:
    if params.get("stop"):  # the client turned its read-aloud off: the reply being read stops too
        _tts_stream_stop(user_barge=False)
        return _ok(rid, {"status": "stopped"})  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    text = params.get("text", "")
    if not text:
        return _err(rid, 4020, "text required")
    try:
        import hermes_cli.voice
    except Exception as e:
        return _err(rid, 5026, "voice module not available" if isinstance(e, ImportError) else str(e))
    from agent.memory_provider import spawn_context_thread
    # Register before replying: a stop sent right after this reply must find the pair in
    # _fd_speak_pipelines even if the worker thread has not run yet (#169469).
    stop, done = threading.Event(), threading.Event()
    with _fd_listener_lock:  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        _fd_speak_pipelines.add((stop, done))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    try:
        spawn_context_thread(_speak_text_with_barge, name="voice-tts-rpc",  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
                             args=(text, stop, done)).start()
    except RuntimeError as e:  # thread could not start; deregister so the pair cannot leak
        done.set()
        with _fd_listener_lock:  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
            _fd_speak_pipelines.discard((stop, done))  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        return _err(rid, 5026, str(e) or type(e).__name__)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    return _ok(rid, {"status": "speaking"})


def register(server) -> None:
    bind_module(globals(), server, skip=("_",))
