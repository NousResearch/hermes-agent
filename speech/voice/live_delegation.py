"""Hand-offs from a live voice to Hermes, for surfaces that run the voice in Python.

The live voice (``speech.voice.grok_live_client``) calls the shared hand-off tools
(``speech.voice.live_policy.LIVE_TOOLS``: ``ask_hermes`` / ``steer_hermes`` / ``cancel_hermes``);
this controller turns each call into Hermes turns through a surface-supplied ``TurnRunner`` (the
CLI input queue, the Discord gateway pipeline) and speaks Hermes' answer back word for word, as
the engine's persona promises. It is the Python twin of the Desktop renderer's delegation loop
(``apps/desktop/src/lib/voice-live.ts``): the same tool vocabulary, the same rules.

* A tool call is answered at once (``{"status": "working"}``); the voice gets a turn to restate
  the task only when it handed off without a word.
* A finished turn is spoken verbatim (cleaned for speech and cut when long), then the voice gets a
  silent note that the task is done and what it said, so "how far along?" is answered honestly.
* Tool progress reaches the voice as silent status notes, never as spoken lines.

From Jaaneek's supervisor controller in #163685, moved onto the shared hand-off tools.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Protocol

from speech.voice.live_policy import LIVE_TOOLS

logger = logging.getLogger(__name__)

ASK_TOOL, STEER_TOOL, CANCEL_TOOL = (name for name, _description, _args in LIVE_TOOLS)
_TOOL_ARGUMENT = {name: next(iter(args), None) for name, _description, args in LIVE_TOOLS}

# A tracked task whose turn is provably dead (runner idle, queue empty) must be older than this
# before it is dropped; rules out the enqueue → run window.
STALE_TASK_MIN_AGE_S = 30.0
STATUS_NOTE_INTERVAL_S = 12.0
# Spoken replies are cut only once they run well past this (a short list plus a question is
# spoken whole); the cut keeps about SPOKEN_KEEP_WORDS and the question the reply ends on.
SPOKEN_WORD_CAP = 90
SPOKEN_KEEP_WORDS = 60
FULL_ANSWER_POINTER = "The full answer is in the chat."
_SENTENCE = re.compile(r"[^.!?\n]+(?:[.!?]+|\n+|$)")


class TurnRunner(Protocol):
    """The surface's agent-turn seam."""

    def submit(self, task: str) -> bool:
        """Queue ``task`` as a normal agent turn. True if it was accepted."""

    def interrupt(self) -> None:
        """Interrupt the running turn."""

    def is_busy(self) -> bool:
        """True while an agent turn runs."""

    def is_queue_empty(self) -> bool:
        """True when no turn is queued."""

    def withdraw(self, texts: list[str]) -> None:
        """Drop queued, not-yet-started turns submitted with any of ``texts``."""


def spoken_reply(text: str) -> str:
    """Hermes' reply as the voice says it: markdown removed by the spoken-text cleaner, and past
    ``SPOKEN_WORD_CAP`` words cut to its opening sentences plus a pointer to the chat, still
    ending on the question the reply asks the user."""
    # Markdown and non-spoken blocks only: the identifier pass of ``prepare_spoken_text`` drops
    # file names and paths, and a spoken result must keep every fact it states.
    from speech.synthesis.text_normalize import strip_markdown_for_tts, strip_nonspoken_blocks

    spoken = " ".join(strip_markdown_for_tts(strip_nonspoken_blocks(text or "")).split())
    if len(spoken.split()) <= SPOKEN_WORD_CAP:
        return spoken
    sentences = [s.strip() for s in _SENTENCE.findall(spoken) if s.strip()]
    kept: list[str] = []
    for sentence in sentences:
        if len(" ".join(kept).split()) + len(sentence.split()) > SPOKEN_KEEP_WORDS:
            if not kept:  # one run-on sentence (a long list): keep its opening words
                kept.append(" ".join(sentence.split()[:SPOKEN_KEEP_WORDS]).rstrip(",;:") + "…")
            break
        kept.append(sentence)
    tail = [FULL_ANSWER_POINTER]
    if sentences and sentences[-1].endswith("?") and sentences[-1] not in kept:
        tail.append(sentences[-1])
    return " ".join(kept + tail)


def _owns_turn_text(task: str, message: str) -> bool:
    """Equality, or line equality for queued text the surface coalesced (``task\\n\\nsteer``);
    never substring containment (``ls`` must not match ``please list files``)."""
    return message == task or any(line.strip() == task for line in message.splitlines())


@dataclass
class _Task:
    call_id: str
    texts: list[str]  # every text the task ran under: the request, then each steer
    at: float = field(default_factory=time.monotonic)
    cancelled: bool = False
    started: bool = False  # a turn of this task began (``claim_turn``): only then interrupt it


class LiveDelegationController:
    """The hand-off lifecycle between a live voice session and a surface."""

    def __init__(self, session: Any, runner: TurnRunner, *,
                 on_event: Optional[Callable[[str, str], None]] = None):
        self._session = session
        self._runner = runner
        self._on_event = on_event
        self._task: Optional[_Task] = None
        self._last_status = 0.0
        # Calls arrive on the session's receive thread, completions on the surface's turn thread;
        # the lock keeps a failed steer's revert from clobbering a task that replaced it.
        self._lock = threading.Lock()
        self._handlers = {ASK_TOOL: self._on_ask, STEER_TOOL: self._on_steer, CANCEL_TOOL: self._on_cancel}

    @property
    def session(self) -> Any:
        return self._session

    @property
    def consult_active(self) -> bool:
        """True while a handed-off task runs (surfaces keep their own speech off it)."""
        task = self._task
        return task is not None and not task.cancelled

    def reset(self) -> None:
        with self._lock:
            self._task = None

    def fail_active_consult(self, reason: str) -> None:
        """Drop the running task (session restart) and tell the voice it is gone."""
        with self._lock:
            task, self._task = self._task, None
        if task is not None and not task.cancelled and self._session.alive:
            self._session.system_note(f"Status (do not read out): {reason}")

    def _emit(self, kind: str, text: str) -> None:
        if self._on_event is not None:
            try:
                self._on_event(kind, text)
            except Exception:
                logger.debug("live delegation event callback failed", exc_info=True)

    def on_function_call(self, name: str, call_id: str, args_json: str) -> None:
        try:
            args = json.loads(args_json) or {}
        except (ValueError, TypeError):
            args = {}
        handler = self._handlers.get(name)
        if handler is None:
            self._session.send_function_output(call_id, {"error": f"Unknown tool: {name}"})
            return
        argument = _TOOL_ARGUMENT.get(name)
        text = str(args.get(argument) or "").strip() if argument and isinstance(args, dict) else ""
        with self._lock:
            handler(call_id, text)

    def _submit(self, text: str) -> bool:
        try:
            return bool(self._runner.submit(text))
        except Exception:
            logger.debug("live delegation submit failed", exc_info=True)
            return False

    def _on_ask(self, call_id: str, request: str) -> None:
        """Caller holds the lock."""
        if not request:
            self._session.send_function_output(call_id, {"error": "No request provided."})
            return
        self._drop_stale_task()
        if self.consult_active:
            self._session.send_function_output(call_id, {
                "status": "busy",
                "note": "The task already running was NOT replaced and this request was NOT started. "
                        "If it changes the running task call steer_hermes; otherwise wait for it to finish.",
            })
            return
        # Tracked before the submit: the surface may start the turn (and ask owns_turn) at once.
        self._task = _Task(call_id, [request])
        if not self._submit(request):
            self._task = None
            self._session.send_function_output(call_id, {"error": "Could not start that task."})
            return
        # The voice often hands off without a word: give it a turn to restate the task.
        self._session.send_function_output(call_id, {"status": "working"},
                                           respond=not self._session.last_response_spoke)
        self._emit("ask", request)

    def _on_steer(self, call_id: str, message: str) -> None:
        """Interrupt the running turn and continue with the change. Caller holds the lock."""
        if not message:
            self._session.send_function_output(call_id, {"error": "No change provided."})
            return
        task = self._task if self.consult_active else None
        if task is None:
            self._session.send_function_output(call_id, {"error": "No task is running; call ask_hermes to start one."})
            return
        self._emit("steer", message)
        task.texts.append(message)
        task.at = time.monotonic()
        try:
            if task.started and self._runner.is_busy():
                self._runner.interrupt()
        except Exception:  # the steer still queues; the old turn just runs on
            logger.warning("live delegation steer interrupt failed", exc_info=True)
        if not self._submit(message):
            task.texts.pop()
            self._session.send_function_output(call_id, {"error": "Could not apply the change."})
            return
        self._session.send_function_output(call_id, {"status": "steered"})

    def _on_cancel(self, call_id: str, _text: str) -> None:
        """Caller holds the lock. The task's queued turns are withdrawn; a turn of it that already
        runs is interrupted (never an unrelated turn ahead of it in the queue), and the task stays
        tracked (cancelled) so that interrupted turn is swallowed instead of reaching the surface's
        own speech or text."""
        task = self._task if self.consult_active else None
        if task is not None:
            task.cancelled = True
            try:
                self._runner.withdraw(list(task.texts))
                if task.started:
                    self._runner.interrupt()
                else:
                    self._task = None  # nothing of it ran: no interrupted turn will come back
            except Exception:
                logger.warning("live delegation cancel failed", exc_info=True)
            self._emit("cancel", "")
            self._session.send_function_output(call_id, {"status": "cancelled"})
            return
        if self._task is not None and self._task.cancelled:
            # A repeat while the cancelled task's interrupted turn is still draining: confirm the
            # cancel idempotently (interrupting again could kill an unrelated turn).
            self._session.send_function_output(call_id, {"status": "cancelled"})
            return
        # No task this call started (always the case in conversation-only, where ask_hermes is
        # absent): say so honestly instead of confirming a stop that did not happen — the agent
        # may be running work from before the call that this controller does not track.
        self._session.send_function_output(
            call_id, {"status": "no_task", "detail": "no task tracked by this call to cancel"})

    def _drop_stale_task(self) -> None:
        """Caller holds the lock."""
        task = self._task
        if (task is None or self._runner.is_busy() or not self._runner.is_queue_empty()
                or time.monotonic() - task.at < STALE_TASK_MIN_AGE_S):
            return
        self._task = None

    def owns_turn(self, message: Any) -> bool:
        """True when ``message`` is the tracked task's turn (any text it ran under); surfaces keep
        their own TTS silent for it."""
        task = self._task
        if task is None or not isinstance(message, str):
            return False
        return any(_owns_turn_text(text, message) for text in task.texts)

    def claim_turn(self, message: Any) -> bool:
        """``owns_turn`` for a turn that is starting now: from here on a cancel interrupts it."""
        with self._lock:
            task = self._task
            if task is None or not self.owns_turn(message):
                return False
            task.started = True
            return True

    def on_turn_complete(self, message: Any, response: str, *, interrupted: bool = False) -> bool:
        """A turn finished. True → it was the task's turn and is consumed (the surface must not
        speak or post it). An interrupted turn of a live task is the steer's predecessor: its
        partial output is never the result, so the task stays tracked."""
        with self._lock:
            task = self._task
            if task is None or not self.owns_turn(message) or (interrupted and not task.cancelled):
                return False
            self._task = None
        if task.cancelled:
            return True
        if not self._session.alive:
            return False
        spoken = spoken_reply(response) or "That's done."
        if not self._session.speak_verbatim(spoken):
            return False  # the session ended: the surface delivers the answer its own way
        self._session.system_note(
            "Status (do not read out): the task is finished and its result was just said to the user: "
            f"{spoken[:600]}")
        return True

    def narrate_tool(self, function_name: str) -> None:
        """A silent status note while a task runs (rate-limited), so "how's it going?" gets a true
        answer. Never spoken by itself."""
        if not function_name or not self.consult_active or not self._session.alive:
            return
        now = time.monotonic()
        if now - self._last_status < STATUS_NOTE_INTERVAL_S:
            return
        self._last_status = now
        self._session.system_note(
            "Status (do not read out): still working, nothing is finished yet; "
            f"now running {function_name.replace('_', ' ')}.")

    def notify(self, text: str) -> None:
        """Say a blocking prompt aloud (an approval waiting on screen) while a task runs."""
        if self.consult_active:
            self._session.speak_verbatim(text)


__all__ = ["LiveDelegationController", "TurnRunner", "spoken_reply"]
