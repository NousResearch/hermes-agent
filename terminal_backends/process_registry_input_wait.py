"""Wake the owning agent when a PTY background process stops and waits for input.

A background process the agent asked to be woken about (``notify_on_complete`` or live
``watch_patterns``) that stops at ``Overwrite? [y/N]`` never exits, so the exit notice the agent
is relying on never comes and the work stalls silently. Only PTY sessions can take input: pipe
spawns read ``/dev/null`` and sandbox spawns run under ``nohup … </dev/null``, so a prompt there
reads EOF and the process exits on its own. A PTY session that has printed nothing for a while
is therefore either waiting on the user or quietly busy; one notice per quiet stretch lets the
agent answer it with ``process_manage submit`` or leave it alone.

Two thresholds: a last line shaped like a prompt (``[y/N]``, ``password:``, a trailing ``?``)
wakes after :data:`PROMPT_QUIET_SECONDS`; any other quiet stretch after :data:`QUIET_SECONDS`
(TUIs repaint with cursor escapes, so their prompt is not always the last text line). New
output re-arms the notice, so a process that keeps answering and asking costs one wake per
question, never a timer loop. Non-interactive one-shot runs (``-q``/``-z``) do not deliver
it, like heartbeats: their exit linger waits on completions only.

Inspired by Muse Code 1.5.0: "Background commands that go quiet or stop at a prompt such as
(y/n) now wake the agent within 5 minutes".
"""

import queue
import re
import threading

from utils.text import strip_ansi

PROMPT_QUIET_SECONDS = 60
QUIET_SECONDS = 300
_TAIL_CHARS = 1500
_PROMPT_LINE = re.compile(
    r"(\[\s*(y|yes)\s*/\s*(n|no)\s*\]|\(\s*(y|yes)\s*/\s*(n|no)\b[^)]*\)|\byes/no\b"
    r"|password|passphrase|passcode|\bpin\b"
    r"|[?:>\]]\s*$)",
    re.IGNORECASE,
)


def prompt_line(output: str) -> str:
    """The unterminated last line of ``output`` when it reads like a question, else ``""``.

    A prompt leaves the cursor on its own line, so text after the final newline is what is being
    asked; a finished line (``…\\n``) is a log line, not a question. ``\\r`` redraws keep only
    the text after the last carriage return, as a terminal would show it.
    """
    text = strip_ansi(output or "")
    last = text.rsplit("\n", 1)[-1].rsplit("\r", 1)[-1].strip()
    return last if last and _PROMPT_LINE.search(last) else ""


class ProcessInputWaitMixin:
    """Per-tick scan run by ``ProcessRegistry._heartbeat_loop`` (one daemon thread for all
    sessions); ``ProcessRegistry`` supplies the state below."""

    _lock: threading.Lock
    _running: dict
    completion_queue: queue.Queue

    @staticmethod
    def _watch_event_base(session) -> dict:
        raise NotImplementedError

    def _wants_input_wake(self, session) -> bool:
        return (session._pty is not None and not session.exited
                and (session.notify_on_complete or (session.watch_patterns and not session._watch_disabled)))

    def _scan_input_waits(self, now: float) -> None:
        with self._lock:
            candidates = [s for s in self._running.values() if self._wants_input_wake(s)]
        for session in candidates:
            self._maybe_emit_input_wait(session, now)

    def _maybe_emit_input_wait(self, session, now: float) -> None:
        with session._lock:
            total = session.total_output_chars
            # One notice per quiet stretch: re-armed only by output after the last notice.
            if session._input_wait_notified_at_total == total:
                return
            quiet = now - (session._last_output_at or session.started_at or now)
            tail = session.output_buffer[-_TAIL_CHARS:]
            prompt = prompt_line(tail)
            if quiet < (PROMPT_QUIET_SECONDS if prompt else QUIET_SECONDS):
                return
            session._input_wait_notified_at_total = total
        from terminal_backends.process_registry import _redact_process_result  # health: allow PLC0415 -- terminal_backends.process_registry imports this module at its top
        notification = {
            **self._watch_event_base(session),
            # A watch_match so every surface that routes, dedups and renders watch events
            # delivers it unchanged; ``input_wait`` picks the wording.
            "type": "watch_match",
            "input_wait": True,
            "pattern": "waiting for input",
            "prompt": prompt,
            "quiet_seconds": int(quiet),
            "output": strip_ansi(tail).strip(),
            "suppressed": 0,
        }
        _redact_process_result(notification)
        # The question as the agent will see it: read from the redacted tail, never the raw one.
        notification["prompt"] = prompt_line(notification["output"]) if prompt else ""
        self.completion_queue.put(notification)
