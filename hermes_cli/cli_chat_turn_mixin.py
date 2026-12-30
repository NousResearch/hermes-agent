"""chat() and its per-turn phases: image routing, staging, agent thread, interrupt monitor, rendering.

Mixin bound onto ``HermesCLI`` via the MRO. cli.py-internal symbols are imported LAZILY
inside each method — importing ``cli`` at module load time would be a cycle.
"""

from __future__ import annotations

import logging
import os
import queue
import sys
import threading
import time

from contextlib import suppress
from functools import cached_property
from pathlib import Path
from rich import box as rich_box
from rich.panel import Panel
from typing import Optional

from agent.i18n import t
from agent.turn_failure_copy import classify_turn_outcome, kept_answer_text

from hermes_cli.cli_abandoned_turn import (
    AbandonedTurn, adopt_turn_state, defer_message, deliver_leftover_steer, stamp_settled_session,
    wait_for_abandoned_turn,
)
from hermes_cli.cli_agent_setup_mixin import _retire_agent
from hermes_cli.cli_stream_output import seal_worker

# Streaming-TTS drain limits. A *total* deadline is the wrong tool: a long reply, or a slow
# engine (Edge ~4 s per sentence over the network, local engines more), legitimately outlives
# any fixed window — and cutting it drops audio mid-sentence and, because streaming TTS prints
# each sentence as it is spoken, the rest of the answer never reaches the screen either.
_TTS_STALL_SECONDS = 60.0            # no speaker output for this long => the engine is wedged
_TTS_DRAIN_CEILING_SECONDS = 1800.0  # absolute backstop for one reply's playback
_TTS_NO_SIGNAL_SECONDS = 600.0       # fallback when playback state can't be observed

_log = logging.getLogger(__name__)


def _await_tts_drain(thread: threading.Thread) -> bool:
    """Wait for streaming TTS to finish playing; True when the worker exited on its own.

    Progress-based, not clock-based: keep waiting while audio is actually coming out of the
    speaker, and give up only after ``_TTS_STALL_SECONDS`` of silence (a wedged provider) or the
    ``_TTS_DRAIN_CEILING_SECONDS`` backstop. If playback state is never observed at all (no
    audio backend to ask), fall back to a generous total deadline so the old behaviour can't
    silently get worse.
    """
    try:
        from speech.voice.mode import is_audio_output_active
    except (ImportError, OSError):  # audio stack missing: keep the historical fixed window
        thread.join(timeout=120)
        return not thread.is_alive()
    started = last_audio = time.monotonic()
    saw_audio = False
    gave_up = ""
    while thread.is_alive():
        now = time.monotonic()
        if now - started > _TTS_DRAIN_CEILING_SECONDS:
            gave_up = "ceiling"
            break
        try:
            playing = bool(is_audio_output_active())
        except Exception:  # health: allow BLE001 -- a broken audio backend must never abort the turn; logged below
            _log.debug("streaming TTS playback probe failed", exc_info=True)
            playing = False
        if playing:
            saw_audio = True
            last_audio = now
        elif saw_audio:
            if now - last_audio > _TTS_STALL_SECONDS:
                gave_up = f"no audio for {_TTS_STALL_SECONDS:.0f}s"
                break
        elif now - started > _TTS_NO_SIGNAL_SECONDS:
            gave_up = "playback state never observable"
            break
        thread.join(timeout=0.25)
    if gave_up:
        # Same wording style as the release path's "TTS CUT" line, so one grep finds both.
        _log.info("Streaming TTS drain gave up after %.0fs (%s); cutting playback",
                  time.monotonic() - started, gave_up)
        return False
    return True


def _program_outcome(result):
    """OSC 7501 (state, msg) for a finished turn. No result = the monitor gave up on a still-running
    agent, so claim no outcome (None reads as idle); a cancelled turn is idle per the spec. A failed or
    cut-off turn that kept answer text is done, as the TUI reports it; ``done`` carries no msg, never the
    reply. A ``failed`` result's text is Hermes's own copy unless it is also ``partial``."""
    if not result:
        return None
    outcome = classify_turn_outcome(result)
    if outcome == "interrupted":
        return ("idle", "")
    if outcome == "unfinished":
        return ("done", "") if kept_answer_text(result) else ("error", str(result.get("error") or ""))
    return ("done", "")



def _media_path_notes(audio, video) -> str:
    """Path notes for clips the model does not take natively (the agent can hand them to a tool)."""
    return "\n".join([*(f"[The user attached an audio file at: {p}]" for p in audio),
                      *(f"[The user attached a video at: {p}]" for p in video)])

class CLIChatTurnMixin:
    """chat() and its per-turn phase helpers."""

    session_id: str

    # Last completed turn's raw agent result. chat() returns only the rendered
    # response string, so one-shot callers that must map an outcome onto a
    # process exit code (see cli._run_single_query_mode) read this instead.
    _last_turn_result = None
    _unsaved_reply = None  # (session_id, storage cause) once a reply of that session was not saved
    # Interrupted turn whose worker outlived the post-interrupt wait (hermes_cli/cli_abandoned_turn.py).
    _abandoned_turn = None

    def _report_program_status(self, state: str, *, kind: str = "", message: str = "") -> None:
        """OSC 7501 Program Status report (idle/working/blocked/done/error) on an interactive terminal only."""
        from hermes_cli.terminal_notify import program_status_sequence
        try:
            seq = program_status_sequence(state, kind=kind, message=message)
        except (TypeError, ValueError, UnicodeError):
            return
        self._write_program_status(seq)

    def _emit_osc_sequence(self, seq: str) -> None:
        """Write an OSC escape sequence via the prompt_toolkit loop when running, else write_tty."""
        if getattr(self, "_terminal_io_broken", False) or not sys.stdout.isatty():
            return
        from hermes_cli.terminal_notify import write_tty
        app = getattr(self, "_app", None)
        if app is None or not getattr(app, "_is_running", False):
            write_tty(seq)
            return
        from hermes_cli.cli_terminal_mixin import _run_on_app_loop, _write_terminal_sequence

        def _emit() -> None:
            try:
                _write_terminal_sequence(app, seq)
            except (OSError, ValueError):
                pass

        _run_on_app_loop(app, _emit)

    def _write_program_status(self, seq: str) -> None:
        if not getattr(self, "program_status_enabled", True):
            return
        self._emit_osc_sequence(seq)

    _program_resume_interactive: bool = False

    @cached_property
    def _program_resume(self):
        from hermes_cli.program_resume import ProgramResumeReporter

        return ProgramResumeReporter(self._write_osc7577)

    def _write_osc7577(self, seq: str) -> None:
        if not getattr(self, "program_resume_enabled", True):
            return
        self._emit_osc_sequence(seq)

    def _resumable_session_id(self) -> str | None:
        """The active session id once the session store holds its row (only then can a restart resume it)."""
        agent = getattr(self, "agent", None)
        sid = (getattr(agent, "session_id", None) if agent is not None else None) or getattr(self, "session_id", None)
        if not sid:
            return None
        sid = str(sid)
        if sid == getattr(self, "_program_resume_saved_sid", None):
            return sid
        from hermes_cli.program_resume import session_saved

        if not session_saved(getattr(self, "_session_db", None), sid):
            return None
        self._program_resume_saved_sid = sid
        return sid

    def _sync_program_resume(self, *, force: bool = False) -> None:
        """Report or update this pane's OSC 7577 resume command (interactive CLI only)."""
        if (
            not self._program_resume_interactive
            or not getattr(self, "program_resume_enabled", True)
            or getattr(self, "_terminal_io_broken", False)
            or not sys.stdout.isatty()
            or not self._program_resume.active
        ):
            return
        from hermes_cli.program_resume import resume_argv

        # Resolved under the reporter's lock: the SIGCONT thread must not report a session switched away from.
        self._program_resume.sync(lambda: resume_argv(self._resumable_session_id(), "cli"), force=force)

    def _clear_program_resume(self) -> None:
        """The user ended Hermes: remove this pane's OSC 7577 record."""
        self._program_resume.clear()

    # (state, msg) of the last finished turn; None = no outcome to show (fresh, early return, lost result).
    _program_turn_outcome: tuple[str, str] | None = None
    _program_status_last = None
    # Set on quit: the record is cleared and nothing may report again (a turn settling during shutdown).
    _program_status_closed = False

    def _clear_program_status(self) -> None:
        """Quit: clear the record this CLI reported. idle/done/error outlive the process under the spec,
        so without this a pane back at its shell keeps listing Hermes as an agent."""
        if self._program_status_closed:
            return
        self._program_status_closed = True
        if self._program_status_last is None:
            return
        self._program_status_last = None
        from hermes_cli.terminal_notify import program_status_clear_sequence
        self._write_program_status(program_status_clear_sequence())

    def _program_prompt_status(self):
        """(kind, msg) for the blocking prompt on screen, or None. Connection cards block only while
        they wait on the user (form, browser link, retry), never while the backend works."""
        approval = getattr(self, "_approval_state", None)
        if approval:
            return "permission", str(approval.get("command") or "")
        clarify = getattr(self, "_clarify_state", None)
        if clarify:
            return "question", str(clarify.get("question") or "")
        confirm = getattr(self, "_slash_confirm_state", None)
        if confirm:  # billing wall, /reset and other slash confirmations; the TUI's `confirm` twin
            return "question", str(confirm.get("title") or "")
        if getattr(self, "_sudo_state", None) or getattr(self, "_secret_state", None):
            return "auth", ""
        connection = getattr(self, "_connection_state", None)
        if connection and connection.get("phase") in {"form", "url", "failed"}:
            return "auth", ""
        return None

    def _sync_program_status(self) -> None:
        """Report what the screen shows: a blocking prompt, else a running turn, else the last turn's
        outcome (idle when none). One owner, called on every modal repaint and turn boundary, so no
        prompt or exit path has to remember its own transition."""
        if self._program_status_closed:
            return
        prompt = self._program_prompt_status()
        if prompt:
            key = ("blocked", prompt[0], prompt[1])
        elif getattr(self, "_agent_running", False):
            key = ("working", "", "")
        else:
            state, message = self._program_turn_outcome or ("idle", "")
            key = (state, "", message)
        if key != self._program_status_last:
            self._program_status_last = key
            self._report_program_status(key[0], kind=key[1], message=key[2])

    def _sync_fallback_chain_with_config(self, agent) -> None:
        """Adopt ``fallback_providers`` edits made while this chat is open (#95066) — the same
        per-turn, fail-closed contract as the Desktop/TUI and messaging gateways: a torn config.yaml
        keeps the last known-good chain instead of reading as "chain removed"."""
        from cli import logger
        try:
            from hermes_cli.config_effective import load_user_config_effective
            from hermes_cli.fallback_config import apply_fallback_chain_to_agent, get_fallback_chain
            self._fallback_model = get_fallback_chain(load_user_config_effective(fail_closed=True))
        except Exception as e:
            logger.debug("fallback chain sync skipped (keeping current chain): %s", e)
            return
        apply_fallback_chain_to_agent(agent, self._fallback_model)

    def chat(self, message, images: list | None = None, voice_input: bool = False) -> Optional[str]:
        """Run one user turn; returns the agent's response, or None on error.

        Input typed while the agent runs goes to ``_interrupt_queue`` (separate from
        ``_pending_input`` so process_loop and the interrupt monitor never compete); an
        interrupting message is re-queued as the next turn. ``voice_input`` gates the
        concise voice-response prefix.

        Args: message: The user's message (str or multimodal content list) images: Optional list of Path
        objects for attached images voice_input: True when the message came from voice transcription (gates
        the concise voice-response prefix, #65827)
        """
        from cli import ChatConsole, _ChatTurn, _DIM, _RST, _accent_hex, _cprint, set_secret_capture_callback
        from agent.completion_notices.rendering import TimelineNotification
        # Single-query and direct chat callers do not go through run().
        set_secret_capture_callback(self._secret_capture_callback)
        # Reset per turn; only a real interrupt flips it, so early returns leave it False.
        self._last_turn_interrupted = False
        self._last_turn_failed = False
        if getattr(self, "_abandoned_turn", None) is not None:
            waited = wait_for_abandoned_turn(self)
            # The TUI still shows a turn running while the wait is up, so anything typed then sits in
            # the interrupt queue: this turn's monitor would take it as an interrupt and stop the
            # message being waited for. It was typed after this message, so it goes next in line.
            self._drain_interrupt_queue_to_pending_input()
            if not waited:
                # The interrupted turn still runs on this same agent: a second run_conversation on it
                # would race the first. Keep the message first in line.
                defer_message(self, message, images, voice_input)
                return None

        if not self._ensure_runtime_credentials():
            return None

        turn_route = self._resolve_turn_agent_config(message)
        if turn_route["signature"] != self._active_agent_route_signature:
            _retire_agent(self)
        # A first-turn agent build shows in the live spinner (the spinner thread repaints it), never
        # as a scrollback line.
        initializing = t("cli.chat.initializing_agent") if self.agent is None else ""
        if initializing:
            self._spinner_text = initializing
        try:
            if not self._init_agent(model_override=turn_route["model"], runtime_override=turn_route["runtime"],
                                    request_overrides=turn_route.get("request_overrides")):
                return None
        finally:
            if initializing and getattr(self, "_spinner_text", "") == initializing:
                self._spinner_text = ""
        agent = self.agent
        if agent is None:
            return None
        self._sync_fallback_chain_with_config(agent)  # chain added after this chat opened reaches this turn
        if hasattr(agent, "set_turn_attachments"):  # gateway-backed: uploads only what the user attached
            agent.set_turn_attachments(images or ())
        message = self._chat_route_images(message, images)

        if isinstance(message, str) and not isinstance(message, TimelineNotification):
            # ``@`` references are expanded once, by the gateway, against this session's cwd.
            # Lone surrogates (rich-text clipboard paste) crash the OpenAI SDK's JSON serialization.
            from agent.message_sanitization import _sanitize_surrogates
            message = _sanitize_surrogates(message)

        self._chat_stage_user_message(agent, message)
        if isinstance(message, TimelineNotification):
            message = str(message)  # UI metadata is on the staged row, never in model content.

        if not getattr(self, "_modern_layout", False):
            ChatConsole().print(f"[{_accent_hex()}]{'─' * 40}[/]")
            _cprint("")

        from agent.notification_presentation import notification_config_snapshot, notification_policy_snapshot
        with notification_policy_snapshot(agent, "cli", notification_config_snapshot()):
            turn = _ChatTurn(message=message)
            from gateway.warning_notifications import diagnostic_turn_muted
            turn.mute_notification_reply = diagnostic_turn_muted(
                agent._pending_cli_user_message.get("display_metadata"), "cli", agent._notification_config)
            try:
                self._reset_stream_state()
                # Not part of _reset_stream_state: must persist across intermediate turn
                # boundaries (tool-calling loops), reset once per user turn.
                self._reasoning_shown_this_turn = False
                self._streamed_text_this_turn = ""
                self._chat_setup_turn_audio(turn, message, voice_input)
                # Per-prompt elapsed timer — frozen when the agent thread finishes.
                self._prompt_start_time = time.time()
                self._prompt_duration = 0.0
                # Daemon: closing the terminal tab (SIGHUP) must not be kept alive by it.
                agent_thread = threading.Thread(
                    target=self._chat_run_agent_then_wake, args=(turn, message), daemon=True)
                agent_thread.start()
                interrupt_msg = self._chat_monitor_agent_thread(turn, agent_thread)
                self._chat_settle_turn(turn)
                stamp_settled_session(self, turn)
                return self._chat_render_turn(turn, agent_thread, interrupt_msg)
            except Exception as e:
                self._program_turn_outcome = ("error", str(e))
                self._sync_program_status()
                _cprint(t("gateway.model.error_prefix", error=e))
                return None
            finally:
                self._chat_release_turn_audio(turn)

    def _chat_release_turn_audio(self, turn):
        """Every exit path: stop the thinking sound, send the TTS sentinel, cut TTS only if abnormal."""
        from cli import logger
        if turn.thinking_started:
            try:
                from speech.voice.mode import stop_thinking_sound
                stop_thinking_sound()
            except Exception:
                pass
        # Safety-net sentinel for exception paths that skipped _chat_settle_turn's; a
        # duplicate is harmless (stream_tts_to_speaker exits on the first None).
        # stop_event only on abnormal exit: after a normal drain it would race the
        # playback worker and cut the final sentence mid-audio.
        if turn.text_queue is not None:
            try:
                turn.text_queue.put_nowait(None)
            except Exception:
                pass
        if turn.stop_event is not None and not turn.tts_normal_exit:
            logger.info("TTS CUT: exception finally block setting stop_event")
            turn.stop_event.set()
        if turn.tts_thread is not None and turn.tts_thread.is_alive():
            turn.tts_thread.join(timeout=5)

    def _chat_route_images(self, message, images):
        """Attach images, audio files and videos natively when the model takes them, else fall back;
        returns the message to send.

        "native" → OpenAI-style content parts (adapters translate per provider). "text" → images are
        pre-described with vision_analyze; audio/video get a path note the agent can hand to a tool.
        Decisions: agent/image_routing.py and agent/media_input.py.
        """
        from cli import _DIM, _RST, _cprint, _split_model_config_default
        if not images:
            return message
        from agent.media_input import split_media_paths
        image_strs, audio, video = split_media_paths(str(p) for p in images)
        images = [Path(p) for p in image_strs]
        text = message if isinstance(message, str) else ""
        modes = {"image": "text", "audio": "text", "video": "text"}
        try:
            from agent.image_routing import decide_image_input_mode
            from agent.media_input import decide_media_input_mode
            from hermes_cli.config import load_config

            _img_model = (_split_model_config_default(self.model)[0]
                          if isinstance(self.model, dict) else str(self.model or ""))
            _img_provider = (_split_model_config_default(self.provider)[1]
                             if isinstance(self.provider, dict) else str(self.provider or ""))
            cfg, requested = load_config(), (self.requested_provider or "").strip()
            modes["image"] = decide_image_input_mode(
                _img_provider.strip(), _img_model.strip(), cfg, requested_provider=requested)
            api_mode = str(getattr(getattr(self, "agent", None), "api_mode", "") or "")
            for kind in ("audio", "video") if (audio or video) else ():
                modes[kind] = decide_media_input_mode(
                    kind, _img_provider.strip(), _img_model.strip(), cfg, requested_provider=requested, api_mode=api_mode)
        except Exception as _img_exc:
            logging.debug("image_routing decision failed, defaulting to text: %s", _img_exc)
        native_audio = audio if modes["audio"] == "native" else []
        native_video = video if modes["video"] == "native" else []
        note_audio = [a for a in audio if a not in native_audio]
        note_video = [v for v in video if v not in native_video]
        native_images = [str(p) for p in images] if modes["image"] == "native" else []
        if images and not native_images and (native_audio or native_video):
            # Text-mode images ride beside native clips as their vision descriptions, never dropped.
            text, images = self._preprocess_images_with_vision(text, images), []  # ty: ignore[missing-attribute]

        if native_images or native_audio or native_video:
            try:
                from agent.media_input import build_native_media_parts
                _parts, _skipped = build_native_media_parts(
                    text, native_images, audio_paths=native_audio, video_paths=native_video,
                    video_audio=modes["audio"] == "native")
                _bad_images = [p for p, _ in _skipped if p in native_images]
                if _bad_images:
                    _cprint(f"  {_DIM}{t('cli.chat.skipped_unreadable_images', count=len(_bad_images))}{_RST}")
                for _path, _reason in _skipped:
                    if _path in native_audio or _path in native_video:
                        _cprint(f"  {_DIM}{t('cli.chat.media_sent_as_path', name=Path(_path).name, reason=_reason)}{_RST}")
                        (note_audio if _path in native_audio else note_video).append(_path)
                if any(p.get("type") != "text" for p in _parts):
                    _sent = [p for p in (*native_images, *native_audio, *native_video) if p not in dict(_skipped)]
                    _names = ", ".join(Path(p).name for p in _sent)
                    _key = ("cli.chat.attaching_images_natively" if not (native_audio or native_video)
                            else "cli.chat.attaching_media_natively")
                    _cprint(f"  {_DIM}{t(_key, count=len(_sent), names=_names)}{_RST}")
                    if note_audio or note_video:
                        _parts[0] = {"type": "text", "text": f"{_media_path_notes(note_audio, note_video)}\n\n{_parts[0]['text']}"}
                    return _parts
                # Nothing could be sent natively: fall back to text enrichment / path notes.
            except Exception as _img_exc:
                logging.warning("native attach failed, falling back to text: %s", _img_exc)
            note_audio, note_video = audio, video
        if note_audio or note_video:
            text = f"{_media_path_notes(note_audio, note_video)}\n\n" + (text or "What's in this attachment?")
        return self._preprocess_images_with_vision(text, images) if images else text

    def _chat_stage_user_message(self, agent, message):
        """Append the staged user dict to the transcript under the agent's persist lock."""
        # Copy before appending: mutating ``agent._session_messages`` in this UI-only step
        # would expose a duplicate-prone snapshot to terminal-close persistence.
        if self.conversation_history is getattr(agent, "_session_messages", None):
            self.conversation_history = list(self.conversation_history)
        # Clear the prior turn's override before exposing the new staged input: a shutdown
        # before the worker prologue would otherwise persist old API-local text as this message.
        import contextlib
        from agent.message_metadata import stamp_message_timestamp

        persist_lock = getattr(agent, "_session_persist_lock", None)
        with persist_lock if persist_lock is not None else contextlib.nullcontext():
            agent._persist_user_message_idx = None
            agent._persist_user_message_override = None
            agent._persist_user_message_timestamp = None
            staged_user_message = stamp_message_timestamp({"role": "user", "content": message})
            from agent.completion_notices.rendering import TimelineNotification
            if isinstance(message, TimelineNotification):
                from session_rules.display_kinds import notice_presentation
                # A watch match's queued title is its whole text (the CLI prints it): store none, so a
                # client derives the one-line title rather than repeating the notice as its label.
                title = {"display_text": message.display_text} if message.display_text != str(message) else {}
                staged_user_message.update(content=str(message), display_kind=message.display_kind,
                                           display_metadata=notice_presentation({
                                               **title, "notification_category": message.notification_category}))
            agent._pending_cli_user_message = staged_user_message
            self.conversation_history.append(staged_user_message)

    def _chat_setup_turn_audio(self, turn, message, voice_input):
        """Arm the full-duplex listener and the streaming-TTS pipeline for this turn (voice mode only)."""
        from cli import _ACCENT, _RST, _STREAM_PAD, _cprint, datetime
        if getattr(turn, "mute_notification_reply", False):
            return
        # Continuous voice mode: arm the mic NOW (utterance-submit), not at TTS playback —
        # it spans generation (speech interrupts the turn) and playback (speech cuts TTS)
        # and disarms itself when the turn is done. See _voice_full_duplex_listener.
        if self._voice_mode and self._voice_continuous:
            self._voice_last_tts_text = ""
            threading.Thread(target=self._voice_full_duplex_listener, daemon=True).start()

        # Streaming TTS: any working provider speaks sentence-by-sentence as tokens arrive.
        # Availability is check_tts_requirements() ALONE: the speaker side picks its own
        # output route per platform (PortAudio stream where usable, tempfile -> afplay on
        # macOS — sounddevice is deliberately never imported for output on Darwin, see
        # tts_tool_speaker._device_usable), so probing it here disabled streaming TTS on
        # macOS via the bare except below (#84046).
        # Supervisor brain owns the speaker: grok-voice speaks its own replies and the
        # consult summaries, so classic TTS stays silent.
        if self._voice_tts and not self._voice_realtime_supervisor_active():  # ty: ignore[missing-attribute]
            try:
                from tools.tts_tool import check_tts_requirements
                from speech.synthesis.speaker import stream_tts_to_speaker
                turn.use_streaming_tts = check_tts_requirements()
            except Exception:
                logging.debug("streaming TTS arm check failed", exc_info=True)

        if turn.use_streaming_tts:
            turn.text_queue = queue.Queue()
            turn.stop_event = threading.Event()

            # display_callback only when token streaming is off: with streaming on,
            # _stream_delta already renders the text and this would print it twice.
            def display_callback(sentence: str):
                if not turn.box_opened and getattr(self, "_modern_layout", False):
                    from hermes_cli.cli_modern_layout import answer_label
                    turn.box_opened = True
                    _cprint(answer_label())
                if not turn.box_opened:
                    turn.box_opened = True
                    label = " ☤ Hermes "
                    if self.show_timestamps:
                        label = f"{label}{datetime.now().strftime(self.timestamp_format)} "
                    w = self._scrollback_box_width(getattr(self.console, "width", 80))
                    fill = w - 2 - self._status_bar_display_width(label)
                    _cprint(f"\n{_ACCENT}╭─{label}{'─' * max(fill - 1, 0)}╮{_RST}")
                _cprint(f"{_STREAM_PAD}{sentence.rstrip()}")

            turn.tts_thread = threading.Thread(
                target=stream_tts_to_speaker, args=(turn.text_queue, turn.stop_event, self._voice_tts_done),
                kwargs={"display_callback": None if self.streaming_enabled else display_callback,
                        "error_callback": self._voice_report_tts_failure},  # ty: ignore[missing-attribute]
                daemon=True,
            )
            turn.tts_thread.start()
            # Barge-in paths (voice key, full-duplex listener) cut playback via this event.
            self._voice_tts_stop = turn.stop_event

            def stream_callback(delta: str):
                turn.text_queue.put(delta)
                # Track what is being spoken so a playback-phase barge capture can be
                # checked against it (echo guard).
                self._voice_last_tts_text = (self._voice_last_tts_text or "") + delta
            turn.stream_callback = stream_callback

        # A spoken turn: auxiliary.voice_chat route + the brief-reply note (agent/voice_turn_route.py).
        turn.voice_input = bool(voice_input and isinstance(message, str))

    def _chat_run_agent_then_wake(self, turn, message):
        """Agent-thread body: run the turn, then wake the monitor with a None so the reply's last line
        prints now, not at the monitor's next poll."""
        try:
            self._chat_run_agent(turn, message)
        finally:
            self._interrupt_queue.put(None)  # ty: ignore[missing-attribute]

    def _chat_run_agent(self, turn, message):
        """Agent-thread body: bind per-thread callbacks/approval key, prepend one-shot notes, run the turn."""
        from cli import (
            _prepend_note_to_message, set_approval_callback, set_secret_capture_callback,
            set_sudo_password_callback,
        )
        from agent.vault_backends.unlock import set_code_prompt_callback, set_save_login_prompt_callback, set_unlock_prompt_callback
        # terminal_tool callbacks are thread-local: run()'s registration is invisible here.
        set_sudo_password_callback(self._sudo_password_callback)
        set_approval_callback(self._approval_callback)
        set_secret_capture_callback(self._secret_capture_callback)
        set_unlock_prompt_callback(self._vault_unlock_callback)
        set_save_login_prompt_callback(self._vault_save_login_callback)
        set_code_prompt_callback(self._vault_code_callback)
        # Bind the approval session key so ``is_current_session_yolo_enabled()`` resolves
        # against the same key ``/yolo`` toggles under (``enable_session_yolo(self.session_id)``).
        try:
            from approval.context import reset_current_session_key, set_current_session_key
            _approval_session_token = set_current_session_key(self.session_id or "default")
        except Exception:
            reset_current_session_key = None  # type: ignore[assignment]
            _approval_session_token = None
        agent_message = message
        self.agent._voice_turn_pending = turn.voice_input
        self.agent._typed_turn_pending = getattr(self, "_typed_turn", False)  # ty: ignore[missing-attribute]
        self.agent._client_surface_pending = (self._voice_realtime_turn_surface(message)  # ty: ignore[missing-attribute]
                                              if getattr(self, "_voice_rt_ctrl", None) is not None else None)
        # One-shot /model and /reload skills notes; _prepend_note_to_message also handles
        # multimodal content-part lists (string concat raised TypeError with an image).
        _taken_notes = {}
        for _note_attr in ("_pending_model_switch_note", "_pending_skills_reload_note"):
            _note = getattr(self, _note_attr, None)
            if _note:
                agent_message = _prepend_note_to_message(agent_message, _note)
                _taken_notes[_note_attr] = _note
                setattr(self, _note_attr, None)
        # Barged mid-speech (VAD or record key)? Tell the model it was cut off.
        from speech.synthesis.streaming import SPEECH_INTERRUPTED_NOTE, take_speech_interrupted
        if take_speech_interrupted():
            agent_message = _prepend_note_to_message(agent_message, SPEECH_INTERRUPTED_NOTE)
        # Notes are API-local: the staged input stays the durable transcript
        # value so a close-path marker follows the same dict instead of a second user row.
        _persist_clean_user_message = message if agent_message != message else None
        _one_turn_model_restore = getattr(self, "_pending_one_turn_model_restore", None)
        self._pending_one_turn_model_restore = None
        # Set only by a dispatcher-spawned `-q` run; a human turn keeps today's call shape.
        from agent.interrupt_compat import _accepts_keyword
        _author = getattr(self, "_single_query_turn_author", None)
        _author_kwargs = ({"turn_author": _author}
                          if _author is not None and _accepts_keyword(self.agent.run_conversation, "turn_author") else {})
        try:
            from agent.notification_presentation import notification_turn
            muted = getattr(turn, "mute_notification_reply", False)
            with notification_turn(self.agent, muted=muted, session_id=self.session_id):
                turn.result = self.agent.run_conversation(
                    user_message=agent_message,
                    conversation_history=self.conversation_history[:-1],
                    stream_callback=None if muted else turn.stream_callback, task_id=self.session_id,
                    persist_user_message=_persist_clean_user_message,
                    **_author_kwargs,
                )
            if getattr(self, "_pending_moa_disable_after_turn", False):
                _restore = getattr(self, "_pending_moa_restore_model", None) or {}
                for _key, _value in _restore.items():
                    if _value is not None:
                        setattr(self, _key, _value)
                _retire_agent(self)
                self._pending_moa_restore_model = None
                self._pending_moa_disable_after_turn = False
        except Exception as exc:
            logging.error("run_conversation raised: %s", exc, exc_info=True)
            _summary = getattr(self.agent, '_summarize_api_error', lambda e: str(e)[:300])(exc)
            from hermes_cli.cli_chat_error_copy import chat_error_response
            turn.result = {
                "final_response": chat_error_response(
                    exc, provider=str(getattr(self.agent, "provider", "") or self.provider or ""),
                    model=str(getattr(self.agent, "model", "") or self.model or "")),
                "messages": [], "api_calls": 0,
                "completed": False, "failed": True, "error": _summary,
            }
        finally:
            _unadmitted = (turn.result or {}).get("admitted") is False
            if _unadmitted:  # refused before the submit: the resend still owes the notes
                for _note_attr, _note in _taken_notes.items():
                    setattr(self, _note_attr, _note)
            if _one_turn_model_restore and (_unadmitted or (turn.result or {}).get("failure_reason") == "session_busy"):
                # The owner admitted nothing: the resend is still the one turn the pick was for.
                self._pending_one_turn_model_restore = _one_turn_model_restore
            elif _one_turn_model_restore:
                self._restore_model_runtime_snapshot(_one_turn_model_restore)
            from hermes_cli.cli_model_switch_mixin import _follow_refused_persistent
            _follow_refused_persistent(self, turn.result)
            # Credit notices paint cleanly above the prompt here, not behind streamed output.
            self._flush_credit_notices()
            # Safety refusal: take the whole refused turn (user row + any tool rounds + the refusal)
            # out of this session's MODEL context so a later /resume isn't re-sent the blocked
            # content and locked, while KEEPING the user's message visible in the chat as a greyed
            # refused notice. The in-memory history (result["messages"]) is already the clean
            # pre-refusal history; this makes the durable model read match it.
            if (turn.result or {}).get("failure_reason") == "content_policy_blocked":
                from agent.agent_init_session import agent_interface
                from agent.turn_failure_copy import CONTENT_REFUSED_NOTICE
                _store, _refused_sid = agent_interface(self.agent), getattr(self.agent, "session_id", None)
                if _store is not None and _refused_sid:
                    try:  # best-effort: a refusal must never crash turn teardown
                        _store.messages.retain_refused_turn_for_display(
                            _refused_sid, notice=CONTENT_REFUSED_NOTICE,
                            boundary_row_id=(turn.result or {}).get("refused_turn_boundary_row_id"))
                    except Exception:
                        logging.getLogger("hermes").warning(
                            "content-policy refusal: could not retain the refused turn for %s", _refused_sid,
                            exc_info=True)
            # A reused thread must never hold stale references to a disposed CLI instance.
            try:
                set_sudo_password_callback(None)
                set_approval_callback(None)
                set_secret_capture_callback(None)
                set_unlock_prompt_callback(None)
                set_save_login_prompt_callback(None)
                set_code_prompt_callback(None)
            except Exception:
                pass
            # Unbind the per-turn key; ``_session_yolo`` state itself persists across turns.
            if _approval_session_token is not None and reset_current_session_key is not None:
                try:
                    reset_current_session_key(_approval_session_token)
                except Exception:
                    pass

    def _chat_monitor_agent_thread(self, turn, agent_thread):
        """Poll the interrupt queue while the agent thread runs; returns the interrupting message (or None)."""
        from cli import _cprint, logger
        # Ambient "thinking" blips in voice mode; skipped per-blip while TTS speaks, the mic
        # records or a barge capture is live. voice.thinking_sound gates it (default on).
        if self._voice_mode:
            try:
                from speech.voice.mode import start_thinking_sound
                turn.thinking_started = start_thinking_sound(should_play=lambda: (
                    self._voice_tts_done.is_set() and not self._voice_recording
                    and not self._voice_barge_capture.is_set()))
            except Exception:
                turn.thinking_started = False

        interrupt_msg = None
        interrupted_agent = self.agent
        while agent_thread.is_alive():
            try:
                interrupt_msg = self._interrupt_queue.get(timeout=0.1)
            except queue.Empty:
                # Flush the StdoutProxy buffer: it otherwise only flushes on input-triggered
                # renderer passes, so on macOS the CLI looks frozen until the user types.
                # Force prompt_toolkit to flush any pending stdout output from the agent thread. (#1624)
                self._invalidate(min_interval=0.15)
                continue
            if not interrupt_msg:
                agent_thread.join(timeout=0.05)  # None = the agent thread's wake as it ends
                continue
            # With a clarify question active, Enter routes to the clarify queue; anything
            # landing here is a race — don't interrupt, park it as the next turn.
            if self._clarify_state or self._clarify_freetext:
                try:
                    self._pending_input.put(interrupt_msg)
                except Exception:
                    pass
                interrupt_msg = None
                continue
            _cprint(f"\n{t('cli.chat.new_message_interrupting')}")
            if turn.stop_event is not None:
                turn.stop_event.set()
            interrupted_agent = self.agent
            interrupted_agent.interrupt(interrupt_msg)
            # Modal prompts gate input until reset — otherwise the CLI freezes after an
            # interrupt until the prompt's own timeout.
            self._clear_active_overlays_for_interrupt()
            break

        if interrupt_msg is not None:
            # After an interrupt the agent may take seconds to clean up (kill
            # subprocess, persist). Poll instead of a blocking join so another
            # interrupt (Ctrl+C sets _should_exit) or a stuck agent can't freeze
            # us; the thread is daemon and dies on process exit regardless.
            for _ in range(50):  # 50 * 0.2s = 10s max
                agent_thread.join(timeout=0.2)
                if not agent_thread.is_alive() or self._should_exit:
                    break
            if agent_thread.is_alive():
                logger.warning(
                    "Agent thread still alive after interrupt "
                    "(thread %s). Daemon thread will be cleaned up "
                    "on exit.",
                    agent_thread.ident,
                )
                self._abandoned_turn = AbandonedTurn(turn, agent_thread, interrupted_agent)
        else:
            agent_thread.join(timeout=30)  # should be done already; guard edge cases
        return interrupt_msg

    def _chat_settle_turn(self, turn):
        """After the agent thread ends: freeze timers, flush streams, drain TTS, sync history/session id."""
        if self._prompt_start_time is not None:
            self._prompt_duration = max(0.0, time.time() - self._prompt_start_time)
            self._prompt_start_time = None
        self._last_turn_finished_at = time.time()  # status bar idle time
        self._last_turn_result = turn.result
        # AsyncOpenAI clients bound to the worker's now-closed loop would crash
        # prompt_toolkit's loop from __del__ on GC.
        try:
            from agent.auxiliary_client import cleanup_stale_async_clients
            cleanup_stale_async_clients()
        except Exception:
            pass
        abandoned = getattr(self, "_abandoned_turn", None)
        if abandoned is not None and abandoned.turn is turn:
            # Never waits for the worker: its box closes now, or when the paint it is in the middle of ends.
            seal_worker(self, abandoned.thread)
        else:
            self._flush_stream()  # ty: ignore[missing-attribute]
        if turn.use_streaming_tts and turn.text_queue is not None:
            turn.text_queue.put(None)  # end-of-text sentinel
            if turn.tts_thread is not None:
                # Inactivity deadline, not a fixed 120 s total: a long answer legitimately takes
                # minutes to speak, and cutting it also cut the printed answer (streaming TTS
                # prints each sentence as it speaks). False => the release path cuts a wedged
                # worker and the rest of the reply is not left hanging.
                turn.tts_normal_exit = _await_tts_drain(turn.tts_thread)
        # Drain the StdoutProxy buffer so tool/status lines render ABOVE the response
        # box; the sleep lets the renderer paint before we draw.
        sys.stdout.flush()
        time.sleep(0.15)
        adopt_turn_state(self, turn, self.agent)

    def _handle_discard_command(self, cmd_original: str):
        """/discard <admission_id>: acknowledge a turn the gateway lost in a restart without replaying
        it (the owner's fenced ``prompt.resolve_unknown``), so prompts may run again."""
        from cli import _cprint
        from hermes_cli.gateway_chat_view import lost_admission
        from hermes_cli.gateway_client import GatewayClientError
        from hermes_cli.gateway_side import connection_for
        admission_id = cmd_original.partition(" ")[2].strip()
        if not admission_id:
            _cprint("  Usage: /discard <admission_id>")
            return
        connection = connection_for(self)
        if connection is None:
            _cprint("  /discard: no gateway session is open")
            return
        try:
            lost = lost_admission(connection.reattach(self.session_id), admission_id)
            connection.call("prompt.resolve_unknown", session_id=self.session_id,
                            admission_id=lost["admission_id"], execution_generation=lost["execution_generation"])
            # The cached pending list the next prompt checks: any other lost turn still refuses it.
            snapshot = connection.reattach(self.session_id)
        except GatewayClientError as exc:
            _cprint(f"  /discard: {exc}")
            return
        left = sum(row["status"] == "unknown" for row in snapshot.get("pending", []))
        _cprint(f"  Discarded {lost['admission_id']}; it was not re-run. "
                + (f"{left} more paused turn{'s' if left > 1 else ''} to /discard first." if left
                   else "You can send messages again."))

    def _chat_render_turn(self, turn, agent_thread, interrupt_msg):
        """Post-turn display: errors, interrupt marker, reasoning/response panels, bell, re-queues.

        Returns the response text.
        """
        from cli import _DIM, _RST, _cprint, _suspend_output_history
        response = turn.result.get("final_response", "") if turn.result else ""
        if getattr(turn, "mute_notification_reply", False):
            pending, _ = self._chat_resolve_interrupt(turn, agent_thread, interrupt_msg, response)
            if pending:
                self._pending_input.put(pending)
            deliver_leftover_steer(self, turn)  # muting hides the reply, never the user's /steer
            return None
        # "failed"/"partial" with an empty final_response: no usable answer.
        if turn.result and (turn.result.get("failed") or turn.result.get("partial")) and not response:
            from hermes_cli.cli_chat_error_copy import chat_error_response
            response = chat_error_response(
                str(turn.result.get("error") or t("cli.chat.unknown_error")),
                provider=str(getattr(self.agent, "provider", "") or self.provider or ""),
                model=str(getattr(self.agent, "model", "") or self.model or ""),
                failure_reason=turn.result.get("failure_reason"))
            # Stop continuous voice on persistent errors (e.g. 429) — else error→record→error loops.
            if self._voice_continuous:
                self._voice_continuous = False
                _cprint(f"\n{_DIM}{t('cli.chat.continuous_voice_stopped')}{_RST}")

        pending_message, _show_interrupt_marker = self._chat_resolve_interrupt(
            turn, agent_thread, interrupt_msg, response)

        self._chat_print_reasoning_box(turn)
        self._chat_print_response_panel(turn, response)

        # History suppressed so the marker is never recorded in _OUTPUT_HISTORY
        # (appending it to `response` duplicated it on redraw).
        if _show_interrupt_marker:
            with _suspend_output_history():
                _cprint(f"\n{_DIM}{t('cli.chat.interrupted_marker')}{_RST}")
        self._chat_note_unsaved(turn)
        # Focus view: "⋯ N tool lines hidden" after the answer; resets the counter.
        try:
            self._emit_focus_recovery_line()
        except Exception:
            pass

        self._program_turn_outcome = _program_outcome(turn.result)
        self._sync_program_status()
        self._ring_bell(context=t("cli.modal.bell_turn_complete"))  # propagates over SSH
        if turn.result and not turn.result.get("completed") and not turn.result.get("interrupted"):
            _api_calls = turn.result.get("api_calls", 0)
            _max_iter = getattr(self.agent, "max_iterations", 500)
            if _api_calls >= _max_iter:
                from gateway.warning_notifications import render_notification
                render_notification(
                    lambda: _cprint(
                        f"\n{_DIM}{t('cli.chat.iteration_budget_reached', used=_api_calls, max=_max_iter)}{_RST}"
                    ),
                    platform="cli", user_config=getattr(self.agent, "_notification_config", None))

        # Batch TTS unless streaming TTS already spoke the response or Grok Voice owns the speaker.
        # No controller (no live call, or a host without the realtime mixin): nothing to take.
        _voice_owns_reply = (getattr(self, "_voice_rt_ctrl", None) is not None
                             and self._voice_realtime_take_reply(turn, response))  # ty: ignore[missing-attribute]
        if self._voice_tts and response and not turn.use_streaming_tts and not _voice_owns_reply:
            self._voice_speak_response_async(response)

        # Re-queue the interrupt message (plus any that arrived meanwhile) as the next
        # prompt. Only reached in busy_input_mode == "interrupt"; "queue" mode routes
        # Enter straight to _pending_input.
        if pending_message:
            all_parts = [pending_message]
            while not self._interrupt_queue.empty():
                try:
                    extra = self._interrupt_queue.get_nowait()
                    if extra:
                        all_parts.append(extra)
                except queue.Empty:
                    break
            # Payloads may be (text, images) tuples when the message carried image
            # attachments (bundled at cli_tui_mixin._tui_on_enter); unpack them here —
            # "\n".join(all_parts) raises TypeError on a tuple and the outer
            # handler swallows it, silently dropping the interrupt (#110737).
            text_parts: list[str] = []
            image_parts: list = []
            for part in all_parts:
                if isinstance(part, tuple):
                    part_text, part_images = part
                    text_parts.append(part_text)
                    image_parts.extend(part_images or [])
                else:
                    text_parts.append(part)
            from hermes_cli.cli_loops_mixin import AutomaticPrompt
            combined = "\n".join(text_parts)
            if any(isinstance(part, AutomaticPrompt) for part in text_parts):
                human = "\n".join(part for part in text_parts if not isinstance(part, AutomaticPrompt))
                combined = AutomaticPrompt(combined, human_text=human)
            payload = (combined, image_parts) if image_parts else combined
            preview = combined[:50] + ("..." if len(combined) > 50 else "")
            if len(all_parts) > 1:
                _cprint(f"\n{t('cli.chat.sending_after_interrupt_multi', count=len(all_parts), preview=preview)}")
            else:
                _cprint(f"\n{t('cli.chat.sending_after_interrupt', preview=preview)}")
            self._pending_input.put(payload)

        deliver_leftover_steer(self, turn)  # a /steer the agent finished before absorbing

        return response

    def _chat_note_unsaved(self, turn):
        """The owner could not save this turn's reply: say so under it, and remember it for the exit
        summary. Sticky for the session: the next turn reloads history from the store, so a later
        save never brings the lost reply back."""
        from cli import _cprint
        result = turn.result or {}
        warning = result.get("storage_warning")
        if result.get("unsaved"):
            self._unsaved_reply = (self.session_id, result["unsaved"])
            warning = warning or result.get("warning")
        if warning:
            _cprint(f"\n⚠ {warning}")
        if result.get("steer_notice"):  # a recovered queued correction a stalled turn had taken
            _cprint(f"\n⚠ {result['steer_notice']}")

    def _chat_resolve_interrupt(self, turn, agent_thread, interrupt_msg, response):
        """Return ``(pending_message, show_marker)``; clears a stale agent interrupt flag.

        The marker is printed separately after the response Panel (history suppressed)
        so a terminal redraw never duplicates it.
        """
        pending_message = None
        _show_interrupt_marker = False
        outcome = classify_turn_outcome(turn.result)
        _interrupted_this_turn = outcome == "interrupted"
        # Post-turn hooks (e.g. goal continuation) skip themselves on a user-cancelled turn.
        self._last_turn_interrupted = _interrupted_this_turn
        # ... and on a failed or cut-off one (a refused turn, a provider error, no result): nothing to judge.
        self._last_turn_failed = outcome == "unfinished"
        if _interrupted_this_turn:
            pending_message = turn.result.get("interrupt_message") or interrupt_msg
            _show_interrupt_marker = bool(response and pending_message)
        elif interrupt_msg:
            # agent.interrupt() fired but the result doesn't acknowledge it (racy): either
            # the thread had passed its last interrupt check so finalize_turn() never saw
            # the flag, or the 10s post-interrupt wait expired and `result` is None. The
            # user's message must NOT be dropped — re-queue it as the next turn.
            pending_message = interrupt_msg
            # An interrupt landing after finalize_turn()'s clear_interrupt() leaves a stale
            # flag that would abort the NEXT turn at its first check. Clear it — but ONLY if
            # the thread exited: on an abandoned thread the flag is what eventually unwinds
            # the wedged tool.
            try:
                if (not agent_thread.is_alive() and self.agent
                        and getattr(self.agent, "_interrupt_requested", False)):
                    self.agent.clear_interrupt()
            except Exception:
                pass
        return pending_message, _show_interrupt_marker

    def _chat_print_reasoning_box(self, turn):
        """Collapsed reasoning box when show_reasoning is on and streaming did not already show it."""
        from cli import _DIM, _RST, _cprint
        # _reasoning_shown_this_turn, not _reasoning_stream_started: the latter resets at
        # intermediate turn boundaries (tool loops) and re-rendered the box after the answer.
        if self.show_reasoning and turn.result and not self._reasoning_shown_this_turn:
            reasoning = turn.result.get("last_reasoning")
            if reasoning and getattr(self, "_modern_layout", False):
                from hermes_cli.cli_modern_layout import thought_rows
                for line in thought_rows(None, reasoning, self.reasoning_full):
                    _cprint(line)
            elif reasoning:
                w = self._scrollback_box_width()
                r_label = f" {t('cli.chat.reasoning_label')} "
                r_top = f"{_DIM}┌─{r_label}{'─' * max(w - 3 - len(r_label), 0)}┐{_RST}"
                r_bot = f"{_DIM}└{'─' * (w - 2)}┘{_RST}"
                # First 10 lines unless the user opted into /reasoning full.
                lines = reasoning.strip().splitlines()
                if len(lines) > 10 and not self.reasoning_full:
                    display_reasoning = "\n".join(lines[:10])
                    display_reasoning += f"\n{_DIM}  {t('cli.chat.reasoning_more_lines', count=len(lines) - 10)}{_RST}"
                else:
                    display_reasoning = reasoning.strip()
                _cprint(f"\n{r_top}\n{_DIM}{display_reasoning}{_RST}\n{r_bot}")

    def _chat_print_response_panel(self, turn, response):
        """Response box (close TTS-drawn box / post-stream transform / Rich Panel), then billing CTA."""
        from cli import ChatConsole, _ACCENT, _RST, _cprint, _post_stream_transform_output
        if response and not (turn.result and turn.result.get("response_previewed", False)):
            is_error_response = turn.result and (turn.result.get("failed") or turn.result.get("partial"))
            # An interrupted reply that streamed before a tool-call boundary reset the segment
            # state is already on screen (#65666). Only suppress when the response IS that text:
            # unstreamed interrupt/status messages and completed replies still get their Panel.
            _interrupted_streamed = bool(
                self._last_turn_interrupted and response.strip()
                and " ".join(response.split()) in " ".join(self._streamed_text_this_turn.split())
            )
            already_streamed = (
                (self._stream_started and self._stream_box_opened) or _interrupted_streamed
                or bool(turn.result and turn.result.get("shown_before_card"))  # its box printed above the job card
            ) and not is_error_response
            modern = getattr(self, "_modern_layout", False)
            # A gateway refusal is Hermes's own copy (quoted user text, a /discard line to copy):
            # markdown stripping or rendering would rewrite the quote and merge the lines.
            mode = ("raw" if turn.result and turn.result.get("failure_reason") == "gateway_connection"
                    else self.final_response_markdown)
            if turn.use_streaming_tts and turn.box_opened and not is_error_response:
                # Text already printed sentence-by-sentence; just close the box.
                if modern:
                    from hermes_cli.cli_modern_layout import closing_separator
                    _cprint(closing_separator(True))
                else:
                    _cprint(f"\n{_ACCENT}╰{'─' * (self._scrollback_box_width() - 2)}╯{_RST}")
            elif already_streamed:
                # _flush_stream() already closed the streamed box; a post-stream transform
                # hook shows a suffix for append-only changes, else the full replacement.
                _post_stream_text = _post_stream_transform_output(response, turn.result)
                if _post_stream_text.strip():
                    _cprint(_post_stream_text)
            else:
                print_reply_box(self, response, mode=mode)

            # Billing CTA pins the single action (Nous → /billing topup, others → billing page) so it
            # stays visible instead of scrolling away inside the response prose.
            _limit = (turn.result or {}).get("usage_limit") if turn.result else None
            if isinstance(_limit, dict):
                # Usage-window plan: what to do next, in commands that always work here. Hermes never
                # switches on its own; the user picks.
                try:
                    from agent.plan_limits import limit_next_steps_from_payload
                    ChatConsole().print(Panel(
                        limit_next_steps_from_payload(_limit, markup=True),
                        title="[#CD7F32 bold]⚡ Limit reached[/]", title_align="left", border_style="#CD7F32",
                        box=rich_box.HORIZONTALS, padding=(1, 4), width=self._scrollback_box_width(),
                    ))
                except Exception:
                    logging.getLogger(__name__).debug("Usage-limit panel rendering failed", exc_info=True)
            elif (turn.result and turn.result.get("failure_reason") == "billing"
                  and not turn.result.get("usage_window_message")):
                # (A window plan's refusal already reads as its own sentence with the way on; an
                # "Out of credits" box under it would contradict it.)
                _bb = turn.result.get("billing_block") or {}
                if _bb.get("is_nous"):
                    _cta_lines = [t("cli.chat.billing_cta_nous")]
                else:
                    _url = _bb.get("billing_url")
                    _cta_lines = [t("cli.chat.billing_cta_provider",
                                    provider=_bb.get("provider_label") or t("cli.chat.your_provider"))
                                  + (f": [bold]{_url}[/]" if _url else ".")]
                _cta_lines.append(t("cli.chat.billing_cta_switch"))
                try:
                    ChatConsole().print(Panel(
                        "\n".join(_cta_lines), title=f"[#CD7F32 bold]{t('cli.chat.out_of_credits_title')}[/]",
                        title_align="left", border_style="#CD7F32", box=rich_box.HORIZONTALS,
                        padding=(1, 4), width=self._scrollback_box_width(),
                    ))
                except Exception:
                    pass


def print_reply_box(cli, response, *, mode=None):
    """The settled reply in the active layout's answer box (``☤ Hermes``): a reply this terminal did
    not stream, its own or one another surface's turn produced (``gateway_tools_notify``)."""
    from cli import ChatConsole, _cprint, _maybe_remap_for_light_mode, _render_final_assistant_content
    mode = cli.final_response_markdown if mode is None else mode
    try:
        from hermes_cli.skin_engine import get_active_skin
        _skin = get_active_skin()
        label = _skin.get_branding("response_label", "☤ Hermes")
        _resp_color = _maybe_remap_for_light_mode(_skin.get_color("response_border", "#CD7F32"))
        _resp_text = _maybe_remap_for_light_mode(_skin.get_color("banner_text", "#FFF8DC"))
    except Exception:
        logging.getLogger(__name__).debug("reply box skin unreadable; default colours", exc_info=True)
        label = "☤ Hermes"
        _resp_color = _maybe_remap_for_light_mode("#CD7F32")
        _resp_text = _maybe_remap_for_light_mode("#FFF8DC")
    if getattr(cli, "_modern_layout", False):
        from hermes_cli.cli_modern_layout import answer_label, closing_separator
        _cprint(answer_label())
        # soft_wrap leaves the row to the terminal (clean copy, ragged edge). With
        # display.answer_wrap: word, prose is broken on word boundaries — raw/strip text
        # through the same selective wrapper as the stream (rich would wrap fenced code
        # and split URLs too), and rendered markdown by rich itself.
        _word = getattr(cli, "_answer_wrap_word", False)
        if _word and mode in ("raw", "strip"):
            from cli import _terminal_width_for_streaming, realign_markdown_tables
            from hermes_cli.cli_modern_layout import wrap_answer_rows
            from agent.markdown_tables import mark_line_breaks
            _strip = mode == "strip"
            _text = "\n".join(wrap_answer_rows(mark_line_breaks(response) if _strip else response, _terminal_width_for_streaming(), strip=_strip))
            if _strip:  # the strip path always re-padded tables; keep that
                _text = realign_markdown_tables(_text, _terminal_width_for_streaming())
            ChatConsole().print(_render_final_assistant_content(_text, mode="raw"),
                                style=_resp_text, soft_wrap=True)
        else:
            ChatConsole().print(_render_final_assistant_content(response, mode=mode),
                                style=_resp_text, soft_wrap=not _word)
        _cprint(closing_separator(True))
        return
    ChatConsole().print(Panel(
        _render_final_assistant_content(response, mode=mode),
        title=f"[{_resp_color} bold]{label}[/]", title_align="left", border_style=_resp_color,
        style=_resp_text, box=rich_box.HORIZONTALS, padding=(1, 0),
        width=cli._scrollback_box_width(),
    ))
