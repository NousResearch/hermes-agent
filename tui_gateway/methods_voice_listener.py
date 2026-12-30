"""The full-duplex barge-in listener: one process-global mic, owned by one voice turn at a time.
Split from methods_voice.py; bodies are rebound onto server.py's globals (method_ctx.bind_module)
and use server.py and methods_voice.py names bare.
"""

from __future__ import annotations

import contextlib
import contextvars
import threading

from .method_ctx import bind_module


# ── Full-duplex agent-turn listener: arms at utterance-submit, spans generation AND playback
# (per-playback monitors were deaf during generation and mis-calibrated against speaker bleed),
# disarms when the owner's turn is done, no TTS is pending, and no audio flows. _fd_speak_pipelines
# holds (stop, done) pairs of fallback whole-reply speak paths: the listener cuts their private stop
# events too, and keeps listening while any is still speaking.
#
# One physical mic, one OWNER: the voice turn (sid, session record, transport, context) it listens
# for. A turn start claims the mic; a different owner bumps _fd_gen, the live listener stops at its
# next block and its exit starts the next one in the new owner's context (one input stream at a
# time). Capture settings, STT config/credentials, stop phrases and the interrupt target come from
# the owner a listener was started for, and its events go to that owner's session (a sessionless
# owner's go to the push-to-talk target), so a take already tripped finishes
# under the owner it began with. A listener's owner (and its context) is released when that listener
# ends; a pending owner is kept for the hand-off.

_fd_listener_lock = threading.Lock()
_fd_listener_active = False
_fd_owner: dict | None = None
_fd_gen = 0
_fd_closed = False  # one-way shutdown fence for later claims and workers entering the listener
_fd_speak_pipelines: set[tuple[threading.Event, threading.Event]] = set()


def _fd_owner_from_context() -> dict:
    """The calling voice turn as a mic owner: its session record (bound on the turn thread), that
    record's sid, the bound transport, and a copy of the caller's context (profile scope)."""
    session = _current_runtime_session_record.get()  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    # takes _sessions_lock, never under ours; a close unregistering the record mid-scan has stamped _sid
    sid = (_lifecycle_own_sid(session) or str(session.get("_sid") or "")) if session is not None else ""  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    turn = session.get(stream_segments.SESSION_KEY) if session is not None else None  # ty: ignore[unresolved-reference]  # server globals
    return {"sid": sid, "session": session, "turn": turn, "transport": current_transport(),  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
            "ctx": contextvars.copy_context()}


def _fd_spawn_listener(owner: dict, gen: int) -> None:
    """Start *owner*'s listener. A start that fails takes the exit step in place (a loop, not
    recursion): the mic is released, or a claim that landed meanwhile gets the next attempt."""
    while True:
        try:
            # health: allow HX012 -- runs in the OWNER's captured context; a hand-off spawns from the old listener
            threading.Thread(target=owner["ctx"].run, args=(_full_duplex_listener, gen, owner),
                             daemon=True, name="voice-full-duplex").start()
            return
        except RuntimeError:
            logger.warning("full-duplex listener thread could not start; handing the mic on or releasing it",  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
                           exc_info=True)
            if (pending := _fd_next_owner(gen)) is None:
                return
            owner, gen = pending


def _arm_full_duplex_listener(claim: bool = True) -> None:
    """Arm the process-global full-duplex listener for the calling turn (one mic). A voice turn's
    start (a session record bound) takes a live listener another owner holds; a sessionless caller
    (the ``voice.tts`` RPC) or a reply's playback (*claim* False) only takes the mic when it is idle."""
    global _fd_listener_active, _fd_owner, _fd_gen
    owner = _fd_owner_from_context()
    with _fd_listener_lock:
        if _fd_closed:
            return
        if _fd_listener_active:
            if (claim and owner["session"] is not None and _fd_owner is not None
                    and (_fd_owner["session"] is not owner["session"] or _fd_owner["turn"] is not owner["turn"])):
                _fd_gen += 1  # the live listener hands the mic over when it next checks
                _fd_owner = owner
            return
        _fd_gen += 1
        _fd_owner, _fd_listener_active, gen = owner, True, _fd_gen
    _fd_spawn_listener(owner, gen)


def _fd_next_owner(gen: int) -> tuple[dict, int] | None:
    """Listener *gen* is gone: the pending owner after a hand-off, else release the mic (``None``)."""
    global _fd_listener_active, _fd_owner
    with _fd_listener_lock:
        if _fd_gen == gen or _fd_owner is None or not _voice_mode_enabled():  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
            _fd_listener_active, _fd_owner = False, None
            return None
        return _fd_owner, _fd_gen


def _fd_listener_exit(gen: int) -> None:
    """A listener ended: start the pending owner's listener after a hand-off, else release the mic."""
    if (pending := _fd_next_owner(gen)) is not None:
        _fd_spawn_listener(*pending)


def _release_fd_listener_owner() -> None:
    """Reject later claims and workers entering after shutdown; cancel the pending hand-off.
    A worker already past its entry check may still open the stream, then stops at its next block.
    This is cooperative cancellation, not an atomic hardware-open fence. A take already tripped
    still finishes under its own owner."""
    global _fd_owner, _fd_closed
    with _fd_listener_lock:
        _fd_owner, _fd_closed = None, True


def _arm_barge_listener_if_enabled(claim: bool = True) -> None:
    """Arm the listener when voice mode is on and ``voice.barge_in`` isn't disabled."""
    if _voice_mode_enabled() and _voice_cfg_dict().get("barge_in", True):  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        _arm_full_duplex_listener(claim)


def _fd_tts_pending() -> bool:
    """True while any TTS (streaming pipeline or fallback speak) is unfinished."""
    with _tts_stream_lock:  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        state = _tts_stream_state  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    with _fd_listener_lock:
        pending = ([state["done"]] if state is not None else []) + [done for _stop, done in _fd_speak_pipelines]
    return any(not done.is_set() for done in pending)


def _fd_scope_missing() -> bool:
    """Multiplexing with no profile secret scope bound: the take could not resolve its profile's secrets."""
    from agent.secret_scope import current_secret_scope, is_multiplex_active
    return is_multiplex_active() and current_secret_scope() is None


def _full_duplex_listener(gen: int, owner: dict) -> None:
    """Mic live from utterance-submit to turn-complete; a trip transcribes -> ``voice.transcript``.
    Runs in *owner*'s context; once a newer owner holds the mic it stops at its next block, except
    that a take already tripped finishes under *owner*."""
    try:
        with _fd_listener_lock:
            if _fd_closed:  # shutdown landed between choosing this owner and starting its thread
                return
        if _fd_scope_missing():
            logger.warning("full-duplex listener: no profile scope for the owning turn; mic not opened")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
            return
        from speech.voice.mode import (full_duplex_listen, is_audio_output_active,
                                      transcribe_recording)
        session = owner["session"]

        def _superseded() -> bool:
            with _fd_listener_lock:
                return _fd_gen != gen or _fd_closed

        def _should_stop() -> bool:
            if _superseded():
                return True
            owner_running = bool(session is not None and session.get("running"))
            return not _voice_mode_enabled() or not (  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
                owner_running or _fd_tts_pending() or is_audio_output_active())
        tripped = threading.Event()

        def _on_trigger(phase: str) -> None:
            if _superseded():  # tripped after a hand-off or shutdown: drop it
                logger.debug("full-duplex listener: trip after the mic moved; dropped")  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
                return
            tripped.set()
            _fd_trip(phase, owner)
        mult, grace_ms = _fd_barge_params(_voice_cfg_dict())  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        wav_path = full_duplex_listen(_should_stop, is_playing=is_audio_output_active,
                                      on_trigger=_on_trigger, multiplier=mult or None,
                                      grace_ms=grace_ms)
        if not wav_path:
            return
        try:
            if not tripped.is_set():  # the trip was dropped after the mic moved; the take still captured
                return
            result = transcribe_recording(wav_path)
            if result.get("success") and (result.get("transcript") or "").strip():
                _deliver_fd_transcript(result["transcript"].strip(), owner)
        finally:
            with contextlib.suppress(OSError):
                os.unlink(wav_path)
    except Exception:
        logger.debug("full-duplex listener failed", exc_info=True)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    finally:
        _fd_listener_exit(gen)


def _fd_barge_params(cfg: dict) -> tuple[float, int]:
    """``(threshold multiplier, grace ms)`` from the voice config; malformed -> defaults."""
    def num(conv, key, default):
        try:
            return conv(cfg.get(key, default))
        except (TypeError, ValueError):
            return conv(default)
    mult = num(lambda v: float(v or 0), "barge_in_threshold_multiplier", 0)
    return mult, max(0, num(lambda v: int(float(v) * 1000), "barge_in_grace_seconds", 0.5))


def _fd_trip(phase: str, owner: dict) -> None:
    """Listener tripped: latch the interruption, cut TTS FIRST (so a stale reply can never
    speak), and during generation also interrupt the owner's running turn (the
    ``agent.interrupt()`` seam ``session.interrupt`` uses); other sessions' turns run on."""
    from speech.synthesis.streaming import mark_speech_interrupted
    from speech.voice.mode import stop_playback
    mark_speech_interrupted()
    if phase == "playback":
        logger.debug("TTS CUT: full-duplex listener tripped during playback")
    else:
        logger.debug("full-duplex listener tripped during generation — "
                     "interrupting running turn(s)")
    # Cut streaming TTS, every fallback speak pipeline, and the file player.
    _tts_stream_stop(user_barge=True)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    with _fd_listener_lock:
        for _stop, _done in _fd_speak_pipelines:
            _stop.set()
    stop_playback()
    session = owner["session"]
    if phase != "playback" and session is not None and session.get("running"):
        agent = session.get("agent")
        if agent is not None and hasattr(agent, "interrupt"):
            with contextlib.suppress(Exception):
                agent.interrupt()
    _fd_emit(owner, "voice.interrupted")


def _fd_emit(owner: dict, event: str, payload: dict | None = None) -> None:
    """Emit toward the mic owner's session and transport; a sessionless owner (the ``voice.tts``
    RPC with no voice turn running) keeps the push-to-talk target."""
    if not owner["sid"]:
        _voice_emit(event, payload)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        return
    _emit_on(owner["transport"], event, owner["sid"], payload)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals


def _deliver_fd_transcript(text: str, owner: dict) -> None:
    """Emit the captured interjection to its *owner* (a sessionless owner: the push-to-talk target);
    a bare stop phrase (the owner's ``voice.stop_phrases``: this runs in its context) also ends that
    session's voice chat. The stop check must never break delivery (stubbed voice_mode in tests,
    partial installs)."""
    try:
        from speech.voice_mode_transcript import is_voice_stop_phrase
        is_stop = is_voice_stop_phrase(text)
    except Exception:
        is_stop = False
    if is_stop:  # turn already interrupted / TTS cut at trip time; now end the chat
        sid = owner["sid"]
        if not sid:  # a sessionless owner (voice.tts): stop the push-to-talk target _fd_emit delivers to
            with _voice_sid_lock:  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
                sid = _voice_event_sid  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
        _end_session_voice_chat(sid, stop_loop=True, stop_tts=False)  # ty: ignore[unresolved-reference]  # rebound onto server.py globals
    _fd_emit(owner, "voice.transcript", {"stop_phrase": True, "text": text} if is_stop else {"text": text})


def _speak_text_with_barge(text: str, stop: threading.Event | None = None,
                           done: threading.Event | None = None) -> None:
    """speak_text registered in ``_fd_speak_pipelines`` so the listener can cut it / waits for it.
    A caller that replies before this worker runs (the ``voice.tts`` RPC) allocates and registers
    its pair up front and passes it in, so a stop landing in that window finds the events; the
    pre-speak check below makes that stop win even if it landed before this thread ran."""
    from hermes_cli.voice import speak_text
    stop = stop if stop is not None else threading.Event()
    done = done if done is not None else threading.Event()
    with _fd_listener_lock:
        _fd_speak_pipelines.add((stop, done))

    def _speak():
        try:
            if not stop.is_set():
                try:
                    speak_text(text, stop)
                except TypeError:  # older wrapper without the stop_event parameter
                    speak_text(text)
        finally:
            done.set()
            with _fd_listener_lock:
                _fd_speak_pipelines.discard((stop, done))
    from agent.memory_provider import spawn_context_thread
    try:
        spawn_context_thread(_speak, name="voice-tts-speak").start()
    except Exception:
        # The inner thread never started, so its finally cannot deregister: a pre-registered
        # pair left behind would keep _fd_tts_pending() true and the listener armed forever.
        done.set()
        with _fd_listener_lock:
            _fd_speak_pipelines.discard((stop, done))
        raise
    _arm_barge_listener_if_enabled(claim=False)  # playback never moves the mic off a running voice turn


def register(server) -> None:
    bind_module(globals(), server)
