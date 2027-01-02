"""Bounded waits on background processes.

``max_wait_timeout`` is how long ``process_manage action=wait`` may block for one call, shared by
:meth:`ProcessRegistry.wait`, which enforces the window, and by the tool's ``deadline_floor``
declaration, which lets the generic tool deadline clear that same window instead of cutting the
wait short (see ``ToolEntry.deadline_floor``). :class:`ProcessLingerMixin` is a one-shot run's wait
for its ``notify_on_complete`` processes.
"""

from contextlib import suppress
import logging
import os
import threading
import time
from typing import Optional

from agent.redaction.cut import seal
from terminal_backends.process_owner import started_in_this_profile
from terminal_backends.process_registry_results import output_tail, plain_output, secret_hider
from tools.context import is_interrupted
from utils.text import ansi_spans, strip_ansi

logger = logging.getLogger("terminal_backends.process_registry")

_MATCH_CHARS = 1000  # output a matched ``until`` wait returns, as the other ``wait`` results do


def max_wait_timeout() -> int:
    """``TERMINAL_TIMEOUT``: the default wait, and the cap on a requested one."""
    try:
        return int(os.getenv("TERMINAL_TIMEOUT", "180"))
    except (ValueError, TypeError):
        return 180


def process_deadline_floor(args: dict) -> float | None:
    """Only ``wait`` blocks; it mirrors :meth:`ProcessRegistry.wait` — the requested window
    clamped by ``TERMINAL_TIMEOUT``, or that default when none was requested."""
    if args.get("action") != "wait":
        return None
    max_timeout = float(max_wait_timeout())
    requested = args.get("timeout")
    if requested is None:
        return max_timeout
    try:
        requested = float(requested)
    except (TypeError, ValueError):
        return max_timeout
    return min(requested, max_timeout) if requested > 0 else None


def until_match(session, until: str) -> str | None:
    """The output to show when *session*, still running, printed *until* (colours ignored) since the last match,
    which this one then replaces; else None. The first wait sees everything still buffered, so a server that was
    already up matches at once; the next wait for the same text needs it printed again. The output is the usual
    tail, or as much from the matched line on when the tail no longer reaches back to the match."""
    with session._lock:
        if session.exited:  # its reader is still draining: ``wait`` reports the exit, not a running process
            return None
        text, dropped = session.output_buffer, session.output_dropped
        base = max(session._until_mark - (session.total_output_chars - len(text)), 0)  # a rolling tail
        found = strip_ansi(text[base:]).find(until)
        if found < 0:
            return None
        at, end = base + found, base + found + len(until)
        for span_start, span_end in ansi_spans(text[base:]):  # back to positions in the raw text
            if base + span_start >= end:
                break
            end += span_end - span_start
            if base + span_start < at:
                at += span_end - span_start
        session._until_mark = session.total_output_chars - len(text) + end
    start, stop = max(len(text) - _MATCH_CHARS, 0), len(text)
    if at < start:
        start = max(text.rfind("\n", 0, at) + 1, at - _MATCH_CHARS // 2)
        stop = max(start + _MATCH_CHARS, end)
    for span_start, span_end in ansi_spans(text):  # half a colour code would be shown as text
        start = span_start if span_start < start < span_end else start
        stop = span_end if span_start < stop < span_end else stop
    return plain_output(session, seal(dropped + text[:start], text[start:stop], text[stop:], secret_hider(session.command)))


def wait_timeout_result(session, effective_timeout: int, timeout_note: str | None, until: str | None) -> dict:
    """``wait``'s result when its window elapsed with the process still running."""
    note = f"Wait window of {effective_timeout}s elapsed — the process is still running. This is not an error."
    if until:
        note += f" {until!r} has not appeared."
    if session.started_at:
        note += f" Uptime: {int(time.time() - session.started_at)}s."
    # Only the caller-facing policy knows whether an exit message can reach this turn.
    if not session.notify_on_complete:
        note += " Poll again later or wait again for the result."
    return {
        "status": "timeout", "command": session.command, "output": output_tail(session, 1000),
        # Not a failure — models re-issued identical waits after misreading this as an error.
        "process_running": True, "timeout_note": f"{timeout_note}. {note}" if timeout_note else note}


class ProcessLingerMixin:
    """``ProcessRegistry``'s bounded wait for pending ``notify_on_complete`` completions; the registry
    supplies the state and hooks declared here."""

    _lock: threading.Lock
    _running: dict
    _finished: dict

    def _reconcile_local_exit(self, session) -> None:
        raise NotImplementedError

    def _refresh_detached_session(self, session):
        raise NotImplementedError

    @staticmethod
    def _oneshot_completion_wait_seconds() -> float:
        raise NotImplementedError

    def wait_for_pending_completions(
        self, task_id: Optional[str] = None, *, timeout: float | None = None, poll_interval: float = 1.0,
        return_when: str = "all",
    ) -> dict:
        """Bounded linger for ``notify_on_complete`` background processes at one-shot exit.
        A one-shot CLI run (``hermes -q/-Q/-z``) exits when its turn ends; a background
        process it spawned still holds a stdout pipe owned by the dying parent and dies of
        SIGPIPE seconds later (Bot Mode handoff replies were the visible casualty). Only
        ``notify_on_complete`` processes carry a completion contract — servers/daemons/
        watchers aren't the parent's to wait for. ``task_id=None`` waits on every tracked
        process; ``timeout=None`` reads ``terminal.oneshot_completion_wait_seconds`` (``<= 0``
        disables). ``return_when="first"`` wakes as soon as any pending process completes
        (used mid-turn so one slow sibling never blocks delivery of a finished one).
        Each pass re-reconciles child state so an orphaned-pipe exit can't wedge
        the linger. Returns ``{"waited", "completed", "timed_out"}`` id lists.

        Bot Mode handoff REPLIES are the visible casualty (#90879): a recipient invoked as ``hermes -p <bot>
        chat -Q --query-file ...`` dispatches its reply via ``message_agent`` / ``bot_relay`` exactly this
        way, then exits, and the reply process is destroyed ~3s later. The sender waits forever for a reply
        that was already killed.
        See #17327.
        """
        if timeout is None:
            timeout = self._oneshot_completion_wait_seconds()
        result: dict = {"waited": [], "completed": [], "timed_out": []}
        with self._lock:
            # `_finished` too: `_move_to_finished` pops a session from `_running` and enqueues its completion
            # only after releasing handles and writing the checkpoint. A parent whose turn ends inside that
            # window would otherwise see nothing pending, drain nothing and exit without the follow-up turn.
            pending = [
                s for store in (self._running, self._finished) for s in store.values()
                if s.notify_on_complete and not s._completion_event.is_set()
                and (task_id is None or (s.owner_task_id == task_id and started_in_this_profile(s)))
            ]
        if not pending or timeout <= 0:
            return result
        result["waited"] = [s.id for s in pending]
        logger.info("One-shot exit lingering (bounded %ss) for %d notify_on_complete background process(es): %s",
                    timeout, len(pending), ", ".join(s.id for s in pending))
        deadline = time.monotonic() + max(float(timeout), 0.0)
        interval = max(float(poll_interval), 0.05)
        interrupted = False
        # "first" watches all pending sessions in one group (waking on ANY exit); "all" waits on each in turn.
        groups = [pending] if return_when == "first" and len(pending) > 1 else [[s] for s in pending]
        step = min(interval, 0.1) if return_when == "first" and len(pending) > 1 else interval
        for group in groups:
            try:
                while not any(s._completion_event.is_set() for s in group):
                    if interrupted or is_interrupted():
                        interrupted = True
                        break
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    # Reconcile first: catches direct-child exits whose reader is blocked on a pipe held
                    # open by a descendant (#17327) and detached/env sessions, so the event actually fires.
                    gone = False
                    for s in group:
                        with suppress(Exception):
                            self._reconcile_local_exit(s)
                            if self._refresh_detached_session(s) is None and len(group) == 1:
                                gone = True
                    if gone or any(s._completion_event.is_set() for s in group):
                        break
                    group[0]._completion_event.wait(min(remaining, step))
            except KeyboardInterrupt:
                interrupted = True
        result["completed"] = [s.id for s in pending if s._completion_event.is_set()]
        remaining_ids = [s.id for s in pending if not s._completion_event.is_set()]
        if return_when == "first" and result["completed"]:
            if remaining_ids:
                result["still_running"] = remaining_ids
        else:
            result["timed_out"] = remaining_ids
        if result["timed_out"]:
            logger.warning("One-shot exit linger timed out after %ss with %d background process(es) still running: %s — they may be killed when this process exits.",
                           timeout, len(result["timed_out"]), ", ".join(result["timed_out"]))
        return result
