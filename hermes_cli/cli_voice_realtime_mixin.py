"""Grok Voice in the interactive CLI: ``/voice on`` with ``voice.voice_chat_mode: grok-live``.

The xAI realtime voice holds the conversation and hands real work to Hermes through the shared
hand-off tools (``speech.voice.live_delegation``); the session is the Python client of the same
Grok Voice engine the Desktop uses (``speech.voice.grok_live_client``). ``HermesCLI`` inherits
``CLIVoiceRealtimeMixin``; methods resolve unchanged via the MRO.

Import discipline mirrors ``hermes_cli.cli_billing_mixin``:
  * this module never imports ``cli`` at load time
  * ``_cprint`` / theme constants are imported lazily inside methods
"""

from __future__ import annotations

import functools
import logging
import threading
import time
from typing import Any, Callable, Optional

from agent.i18n import t
from agent.memory_provider import spawn_context_thread
from hermes_cli.cli_voice_mixin import _config_section

logger = logging.getLogger(__name__)


def _ui():
    from cli import _ACCENT, _DIM, _RST, _cprint
    return _cprint, _DIM, _ACCENT, _RST


class _CLIVoiceTurnRunner:
    """TurnRunner for live-voice hand-offs: turns ride the CLI input queue."""

    def __init__(self, cli):
        self._cli = cli

    def submit(self, task: str) -> bool:
        from cli import _SeededQueryMessage  # lazy: cli imports this mixin

        # The task is the voice model's restatement, not keyboard input: it
        # must be submitted literally as a plain turn (full toolset, no voice
        # prefix) — a bare str would go through `!` shell dispatch, slash
        # routing and file-drop detection in process_loop.
        from hermes_cli.cli_loops_mixin import AutomaticPrompt
        prompt = AutomaticPrompt(task)
        prompt.typed = True  # a person asked for it out loud, wake word included
        self._cli._pending_input.put(_SeededQueryMessage(prompt))
        app = getattr(self._cli, "_app", None)
        if app:
            app.invalidate()
        return True

    def interrupt(self) -> None:
        if self._cli.agent is not None:
            self._cli.agent.interrupt()

    def is_busy(self) -> bool:
        return bool(getattr(self._cli, "_agent_running", False))

    def is_queue_empty(self) -> bool:
        return self._cli._pending_input.empty()

    def withdraw(self, texts: list[str]) -> None:
        from cli import _SeededQueryMessage  # lazy: cli imports this mixin

        pending = self._cli._pending_input
        with pending.mutex:  # queue.Queue: rebuild its deque in place, keeping everything else in order
            kept = [item for item in pending.queue
                    if not (isinstance(item, _SeededQueryMessage) and item.text in texts)]
            removed = len(pending.queue) - len(kept)
            pending.queue.clear()
            pending.queue.extend(kept)
            pending.unfinished_tasks = max(0, pending.unfinished_tasks - removed)


class CLIVoiceRealtimeMixin:
    """Mixin holding interactive-CLI Grok Voice session glue."""

    # Provided by HermesCLI and its other mixins (CLIVoiceMixin, the modal and TUI state).
    _app: Any
    _voice_mode: bool
    _voice_continuous: bool
    _voice_recording: bool
    _voice_recorder: Any
    _voice_lock: threading.Lock
    _voice_tts_done: threading.Event
    _voice_tts_stop: Optional[threading.Event]
    _clarify_state: Any
    _sudo_state: Any
    _approval_state: Any
    _slash_confirm_state: Any
    _no_speech_count: int
    _voice_start_recording: Callable[..., None]
    _disable_voice_mode: Callable[[], None]
    _voice_record_key_label: Callable[[], str]
    _voice_beeps_enabled: Callable[[], bool]

    def _init_voice_realtime_state(self) -> None:
        """Grok Voice session state — see _voice_realtime_start."""
        self._voice_rt_session = None
        self._voice_rt_lock = threading.Lock()
        self._voice_rt_failed = False
        self._voice_rt_playback_t0 = None
        self._voice_rt_reconnect_notified = False
        self._voice_rt_barge_grace_s = 0.5
        self._voice_rt_ctrl = None
        self._voice_rt_full_duplex = False
        self._voice_rt_output_ended_at = None
        # Call generation: every stop bumps it under ``_voice_rt_lock``, so a start scheduled
        # before that stop finds it moved and never connects (``_voice_realtime_schedule_start``).
        # The classic recorder reads the same number (``CLIVoiceMixin._voice_call``).
        self._voice_rt_generation = 0

    # ── Grok Voice (speech/voice/grok_live_client.py owns the session) ────
    # While the session is alive it owns the mic: the classic recorder and RMS listener must not run.

    def _voice_realtime_config_enabled(self) -> bool:
        """True when ``voice.voice_chat_mode`` is ``grok-live`` (unreadable config → off)."""
        from speech.voice.grok_live_client import cli_grok_voice_selected
        return cli_grok_voice_selected(_config_section("voice"))

    # The predicates below are hooks on shared CLI paths (chat turn, stream, TUI keys); like the
    # rest of cli_voice_mixin they tolerate a HermesCLI built without __init__.
    def _voice_realtime_session_alive(self) -> bool:
        sess = getattr(self, "_voice_rt_session", None)
        return sess is not None and sess.alive

    def _voice_realtime_supervisor_active(self) -> bool:
        """True while a Grok Voice session lives: it owns the speaker for every turn."""
        return self._voice_realtime_session_alive()

    def _voice_realtime_history(self) -> list:
        """Recent turns for the voice's prior-context brief (read at each connect)."""
        history = getattr(self, "conversation_history", None)
        return list(history[-16:]) if isinstance(history, list) else []

    def _voice_realtime_start(self, generation: Optional[int] = None) -> bool:
        """Ensure the realtime session exists and is armed (idempotent).
        False → backend unavailable; caller decides the fallback. *generation*: the call this
        start was scheduled for; a stop since then cancelled it (True: nothing to fall back to)."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        with self._voice_rt_lock:
            if generation is not None and generation != getattr(self, "_voice_rt_generation", 0):
                return True
            sess = self._voice_rt_session
            if sess is not None and sess.alive:
                sess.set_armed(True)
                with self._voice_lock:
                    self._voice_recording = True
                if hasattr(self, '_app') and self._app:
                    self._app.invalidate()
                return True
            if self._voice_rt_failed:
                return False
            from speech.voice.grok_live_client import GrokVoiceError, GrokVoiceSession, load_surface_config
            from speech.voice.live_delegation import LiveDelegationController
            voice_cfg = _config_section("voice")
            rt_cfg = load_surface_config(voice_cfg)
            try:
                self._voice_rt_barge_grace_s = max(
                    0.0, float(voice_cfg.get("barge_in_grace_seconds", 0.5))
                )
            except (TypeError, ValueError):
                self._voice_rt_barge_grace_s = 0.5
            self._voice_rt_full_duplex = rt_cfg.full_duplex
            self._voice_rt_output_ended_at = None
            # Callbacks that change the call (its state, pause, hand-offs) are bound to this call:
            # an old session's late failure must never stop or pause the one that replaced it.
            generation = getattr(self, "_voice_rt_generation", 0)
            own = self._voice_realtime_for_call(generation)
            sess = GrokVoiceSession(
                rt_cfg,
                on_transcript=own(self._voice_realtime_on_transcript),
                on_reply_text=own(self._voice_realtime_on_reply_text),
                on_speech_stopped=own(self._voice_realtime_on_speech_stopped),
                on_state=own(functools.partial(self._voice_realtime_on_state, generation=generation)),
                on_idle_pause=own(self._voice_realtime_on_idle_pause),
                input_gate=self._voice_realtime_gate,
                activity_hold=self._voice_realtime_activity_hold,
                on_function_call=own(self._voice_realtime_on_function_call),
                history=self._voice_realtime_history,
            )
            self._voice_rt_ctrl = LiveDelegationController(
                sess, _CLIVoiceTurnRunner(self), on_event=self._voice_realtime_on_supervisor_event)
            try:
                sess.start()
            except GrokVoiceError as e:
                self._voice_rt_failed = True
                _cprint(f"\n{_DIM}{t('cli.voice.realtime.start_failed', error=e)}{_RST}")
                return False
            self._voice_rt_session = sess
            sess.set_armed(True)
            with self._voice_lock:
                self._voice_recording = True
        if self._voice_beeps_enabled():
            from speech.voice.mode import play_beep
            play_beep(frequency=880, count=1)
        _cprint(f"\n{_DIM}{t('cli.voice.realtime.connecting')}{_RST}")
        if hasattr(self, '_app') and self._app:
            self._app.invalidate()
        return True

    def _voice_realtime_for_call(self, generation: int) -> Callable[[Callable[..., None]], Callable[..., None]]:
        """Wrap a session callback so it acts only while *generation* is the current call (a stop
        bumps it): a stopped session's callbacks still fire from its threads as they wind down."""
        def bind(callback: Callable[..., None]) -> Callable[..., None]:
            def bound(*args: Any) -> None:
                if generation == getattr(self, "_voice_rt_generation", 0):
                    callback(*args)
            return bound
        return bind

    def _voice_realtime_start_or_fallback(self, generation: Optional[int] = None) -> None:
        """Thread target for /voice on and key-resume: realtime, else classic."""
        if not self._voice_realtime_start(generation):
            self._voice_realtime_fallback_to_classic()

    def _voice_realtime_schedule_start(self, name: str) -> None:
        """Start (or re-arm) the call off the UI thread, for the call that is current NOW: a
        /voice off before the thread takes the lock cancels it instead of leaving a call connected."""
        spawn_context_thread(self._voice_realtime_start_or_fallback, name=name,
                             args=(getattr(self, "_voice_rt_generation", 0),)).start()

    def _voice_realtime_fallback_to_classic(self) -> None:
        """Hand the mic to the classic recorder. A realtime-only setup (no
        STT) can't fall back — end voice mode instead of a deaf live chat."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        if not (self._voice_mode and self._voice_continuous):
            return
        try:
            self._voice_start_recording()
        except Exception as e:
            # The recorder raises arbitrary audio-stack errors: end voice mode, not a deaf chat.
            logger.debug("classic voice fallback failed", exc_info=True)
            _cprint(f"\n{_DIM}{t('cli.voice.realtime.input_unavailable', error=e)}{_RST}")
            self._disable_voice_mode()

    def _voice_realtime_pause(self, announce: bool = True) -> None:
        """Pause realtime listening (session stays connected)."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        sess = self._voice_rt_session
        with self._voice_lock:
            self._voice_continuous = False
            self._voice_recording = False
        if sess is not None:
            sess.set_armed(False)
        if announce:
            _label = self._voice_record_key_label()
            _cprint(f"\n{_DIM}{t('cli.voice.realtime.paused', shortcut=_label)}{_RST}")
        if hasattr(self, '_app') and self._app:
            self._app.invalidate()

    def _voice_realtime_stop(self) -> None:
        """Tear down the realtime session (voice off / CLI exit)."""
        if getattr(self, "_voice_rt_lock", None) is None:
            return  # a HermesCLI built without __init__ never started a session
        with self._voice_rt_lock:
            self._voice_rt_generation = getattr(self, "_voice_rt_generation", 0) + 1
            sess, self._voice_rt_session = self._voice_rt_session, None
            self._voice_rt_failed = False  # fresh chance on the next /voice on
            ctrl, self._voice_rt_ctrl = self._voice_rt_ctrl, None
            if ctrl is not None:
                ctrl.reset()
        with self._voice_lock:
            if self._voice_recorder is None:
                # No classic recorder to stop — "listening" flag clears here.
                self._voice_recording = False
        if sess is not None:
            self._voice_realtime_print_unsaid(sess)
            spawn_context_thread(sess.stop, name="voice-rt-stop").start()

    def _voice_realtime_print_unsaid(self, sess) -> None:
        """An answer that finished while listening was paused waits for the resume; when the call
        ends first, it is printed instead of lost."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        for text in sess.take_unsaid():
            _cprint(f"\n{_DIM}{t('cli.voice.realtime.unsaid', text=text)}{_RST}")

    def _voice_realtime_gate(self) -> bool:
        """Input gate polled by the session; closed → frames and speech events are dropped.

        Half-duplex by default: the mic is muted while the voice speaks (plus a short tail) so open
        speakers cannot feed the voice its own words; ``voice.grok_live.full_duplex: true`` keeps it
        hot (headphones). Hermes working in the background never mutes the mic. No capture during
        modal prompts.
        """
        if not (self._voice_mode and self._voice_continuous):
            return False
        if (
            getattr(self, "_clarify_state", None)
            or getattr(self, "_sudo_state", None)
            or getattr(self, "_approval_state", None)
            or getattr(self, "_slash_confirm_state", None)
            or getattr(self, "_secret_state", None)
        ):
            return False
        from speech.voice.mode import is_audio_output_active
        output_active = not self._voice_tts_done.is_set() or is_audio_output_active()
        now = time.monotonic()
        _sess = self._voice_rt_session
        if _sess is not None and _sess.barge_active:
            return True  # loud barge-in window: the user talked over the speech
        if output_active:
            self._voice_rt_output_ended_at = None
            if not self._voice_rt_full_duplex:
                return False
            t0 = self._voice_rt_playback_t0
            if t0 is None:
                self._voice_rt_playback_t0 = t0 = now
            return now - t0 >= self._voice_rt_barge_grace_s
        self._voice_rt_playback_t0 = None
        if not self._voice_rt_full_duplex:
            # The speaker tail can outlive the playback refcount: hold the gate briefly so the
            # echo cannot commit an utterance.
            ended = self._voice_rt_output_ended_at
            if ended is None:
                self._voice_rt_output_ended_at = ended = now
            if now - ended < 0.35:
                return False
        return True

    def _voice_realtime_activity_hold(self) -> bool:
        """True while the user is correctly silent (agent busy / TTS live) —
        those periods never count toward the idle pause."""
        if getattr(self, "_agent_running", False):
            return True
        if not self._voice_tts_done.is_set():
            return True
        from speech.voice.mode import is_audio_output_active
        return is_audio_output_active()

    def _voice_realtime_on_transcript(self, transcript: str, _utterance_id: str = "") -> None:
        """The user's finished utterance: shown, and checked for the stop phrase. The voice
        heard the audio itself and answers or hands off; nothing is submitted here."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        transcript = (transcript or "").strip()
        if not transcript:
            return
        from speech.voice.mode import is_voice_stop_phrase
        if is_voice_stop_phrase(transcript):
            _cprint(f"\n{_DIM}{t('cli.voice.stop_phrase')}{_RST}")
            self._disable_voice_mode()
            return
        self._no_speech_count = 0
        _cprint(f"\n{_DIM}🎙 {transcript}{_RST}")
        if hasattr(self, '_app') and self._app:
            self._app.invalidate()

    def _voice_realtime_on_reply_text(self, text: str) -> None:
        """What the voice said, shown under the user's words."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        _cprint(f"{_ACCENT}🔊{_RST} {_DIM}{text}{_RST}")
        if hasattr(self, '_app') and self._app:
            self._app.invalidate()

    def _voice_realtime_on_speech_stopped(self, _utterance_id: str = "") -> None:
        """Utterance endpointed — audible capture cue while idle-listening."""
        if getattr(self, "_agent_running", False) or not self._voice_tts_done.is_set():
            return
        if self._voice_beeps_enabled():
            from speech.voice.mode import play_beep
            play_beep(frequency=660, count=2)

    def _voice_realtime_on_idle_pause(self) -> None:
        """Session auto-disarmed after prolonged silence (billing guard)."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        with self._voice_lock:
            # Match manual pause: continuous must clear too, or the next
            # completed turn's auto-restart re-arms the mic behind the user.
            self._voice_continuous = False
            self._voice_recording = False
        _label = self._voice_record_key_label()
        _cprint(f"\n{_DIM}{t('cli.voice.realtime.idle_paused', shortcut=_label)}{_RST}")
        if hasattr(self, '_app') and self._app:
            self._app.invalidate()

    def _voice_realtime_on_state(self, state: str, detail: str, generation: Optional[int] = None) -> None:
        """Connection lifecycle notifications from the session threads; *generation* is the call
        the reporting session belongs to (re-checked under the lock before it is torn down)."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        if state == "connected":
            self._voice_rt_reconnect_notified = False
            from speech.voice_mode_transcript import voice_stop_hint
            _hint = t("cli.voice.realtime.ready_hint", shortcut=self._voice_record_key_label())
            _stop_hint = voice_stop_hint()
            if _stop_hint:
                _hint = f"{_hint} {_stop_hint}"
            _cprint(f"\n{_ACCENT}{t('cli.voice.realtime.ready')}{_RST} {_DIM}{_hint}{_RST}")
            if hasattr(self, '_app') and self._app:
                self._app.invalidate()
        elif state == "reconnecting":
            if not self._voice_rt_reconnect_notified:
                self._voice_rt_reconnect_notified = True
                _cprint(f"\n{_DIM}{t('cli.voice.realtime.reconnecting')}{_RST}")
        elif state == "dead":
            with self._voice_rt_lock:
                if generation is not None and generation != getattr(self, "_voice_rt_generation", 0):
                    return  # a call stopped meanwhile: its replacement is not the one that died
                sess, self._voice_rt_session = self._voice_rt_session, None
                self._voice_rt_failed = True
            _cprint(f"\n{_DIM}{t('cli.voice.realtime.unavailable', detail=detail)}{_RST}")
            with self._voice_lock:
                self._voice_recording = False
            if sess is not None:
                self._voice_realtime_print_unsaid(sess)
                sess.stop()  # idempotent; safe from session threads (skips self-join)
            if self._voice_mode and self._voice_continuous:
                spawn_context_thread(
                    self._voice_realtime_fallback_to_classic, name="voice-rt-fallback"
                ).start()

    def _voice_realtime_handle_ctrl_c(self, app) -> bool:
        """Ctrl+C during a live realtime voice chat ends the chat, not Hermes.

        The classic recording branch can't catch this — realtime has no
        AudioRecorder, so ``_voice_recorder`` is None and the press would
        fall through to the interrupt/exit path. The caller runs this only
        after prompt/overlay cancels, so a press aimed at an approval panel
        doesn't tear the call down. True → the press was consumed.
        """
        if not (self._voice_mode and self._voice_realtime_session_alive()):
            return False
        # A running agent turn owns Ctrl+C (interrupt the turn, as the
        # composer hint says); only an idle voice chat is ended by it.
        if getattr(self, "_agent_running", False) and getattr(self, "agent", None):
            return False
        spawn_context_thread(self._disable_voice_mode, name="voice-rt-ctrl-c").start()
        app.invalidate()
        return True

    def _voice_realtime_handle_record_key(self, app) -> bool:
        """Record key while a realtime session lives: pause/resume the
        always-on listener. True → the press was consumed."""
        if not self._voice_realtime_session_alive():
            return False
        sess = self._voice_rt_session
        if self._voice_recording and sess is not None and sess.speaking:
            # Mid-speech: cut the answer (server side too, or the next audio delta resumes it),
            # keep listening. A second press (once quiet) pauses as usual.
            sess.cancel_response()
            app.invalidate()
            return True
        if self._voice_recording:
            spawn_context_thread(self._voice_realtime_pause, name="voice-rt-pause").start()
        else:
            if self._clarify_state or self._sudo_state or self._approval_state or self._slash_confirm_state:
                return True
            if not self._voice_tts_done.is_set():
                logger.info("TTS CUT: record key handler cutting TTS (realtime)")
                from speech.synthesis.streaming import mark_speech_interrupted
                from speech.voice.mode import stop_playback
                mark_speech_interrupted()
                if self._voice_tts_stop is not None:
                    self._voice_tts_stop.set()
                stop_playback()
                self._voice_tts_done.set()
            with self._voice_lock:
                self._voice_continuous = True
            self._voice_realtime_schedule_start("voice-rt-resume")
        app.invalidate()
        return True

    def _voice_realtime_ready(self, reqs: dict) -> bool:
        """True when `/voice on` can run on the realtime backend.

        Realtime transcribes server-side — only local audio I/O is required
        (``reqs`` is the classic ``check_voice_requirements()`` dict). Prints
        the unavailability detail so a misconfigured backend is not silent.
        """
        if not self._voice_realtime_config_enabled():
            return False
        _cprint, _DIM, _ACCENT, _RST = _ui()
        from speech.voice.grok_live_client import check_requirements
        ok, detail = check_requirements(_config_section("voice"))
        if not ok:
            _cprint(f"\n{_DIM}{t('cli.voice.realtime.configured_unavailable', detail=detail)}{_RST}")
            return False
        return bool(reqs.get("audio_available"))

    def _voice_realtime_status_line(self) -> Optional[str]:
        """The ``/voice status`` realtime line, or None when not configured."""
        if not self._voice_realtime_config_enabled():
            return None
        sess = self._voice_rt_session
        if sess is not None and sess.alive:
            state = t(
                "cli.voice.realtime.state_live",
                connection=t("cli.voice.realtime.state_connected" if sess.connected
                             else "cli.voice.realtime.state_connecting"),
                listening=t("cli.voice.realtime.state_listening" if sess.armed
                            else "cli.voice.realtime.state_paused"),
            )
        else:
            state = t("cli.voice.realtime.state_failed" if self._voice_rt_failed
                      else "cli.voice.realtime.state_idle")
        return t("cli.voice.realtime.status_line", state=state, brain=t("cli.voice.realtime.brain_supervisor"))

    # -- hand-offs: the voice chats, Hermes works in the background --

    def _voice_realtime_on_function_call(self, name: str, call_id: str, args_json: str) -> None:
        """A hand-off tool call → the delegation controller."""
        ctrl = self._voice_rt_ctrl
        if ctrl is not None:
            ctrl.on_function_call(name, call_id, args_json)

    def _voice_realtime_on_supervisor_event(self, kind: str, text: str) -> None:
        """Render controller events (consult/steer accepted) in the terminal."""
        _cprint, _DIM, _ACCENT, _RST = _ui()
        _cprint(f"\n{_DIM}🎙→⚕ {kind}: {text}{_RST}")
        if hasattr(self, '_app') and self._app:
            self._app.invalidate()

    def _voice_realtime_owns_turn(self, message) -> bool:
        """True when ``message`` is the running hand-off's turn."""
        ctrl = getattr(self, "_voice_rt_ctrl", None)
        return ctrl is not None and ctrl.owns_turn(message)

    def _voice_realtime_turn_surface(self, message) -> Optional[str]:
        """``"voice-live"`` for the running hand-off's turn, else None. The gateway session gives
        that surface the voice reasoning and the spoken-delegation note, as it does a Desktop
        live-engine delegation (``gateway/session_surface.py``)."""
        ctrl = getattr(self, "_voice_rt_ctrl", None)
        return "voice-live" if ctrl is not None and ctrl.claim_turn(message) else None

    def _voice_realtime_take_reply(self, turn, response: str) -> bool:
        """Report a finished turn to the voice session. True → local TTS stays silent: the voice
        speaks a hand-off's answer, and while it lives it owns the speaker for every turn (typed
        ones included), or its speech and classic TTS would read the same reply twice. An
        interrupted turn (steer) never completes the hand-off."""
        ctrl = getattr(self, "_voice_rt_ctrl", None)
        interrupted = bool(turn.result and turn.result.get("interrupted"))
        if ctrl is not None and ctrl.on_turn_complete(turn.message, response, interrupted=interrupted):
            return True
        return self._voice_realtime_supervisor_active()

    def _voice_realtime_narrate_tool(self, function_name: str) -> None:
        """Throttled silent status note to the voice while a hand-off runs."""
        ctrl = getattr(self, "_voice_rt_ctrl", None)
        if ctrl is not None:
            ctrl.narrate_tool(function_name)
