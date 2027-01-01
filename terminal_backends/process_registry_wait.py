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
from typing import Callable, Optional

from terminal_backends.process_owner import started_in_this_profile
from tools.context import is_interrupted

logger = logging.getLogger("terminal_backends.process_registry")

# A command that fails this soon after its start (port taken, missing module, bad flag) never did its job:
# the agent is told without having asked for a notice.
START_FAILURE_SECONDS = 5.0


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


class ProcessLingerMixin:
    """``ProcessRegistry``'s bounded wait for pending ``notify_on_complete`` completions; the registry
    supplies the state and hooks declared here."""

    _lock: threading.Lock
    _running: dict
    _finished: dict
    _completion_consumed: set

    def _reconcile_local_exit(self, session) -> None:
        raise NotImplementedError

    def _refresh_detached_session(self, session):
        raise NotImplementedError

    @staticmethod
    def _oneshot_completion_wait_seconds() -> float:
        raise NotImplementedError

    @staticmethod
    def _exit_snapshot(session, status: str) -> dict:
        raise NotImplementedError

    def _completion_notice(self, session) -> dict:
        raise NotImplementedError

    def watch_start(self, session, notice: Callable[[], object] | None) -> dict | None:
        """The exit snapshot of a fresh local spawn that has already failed, consumed like a ``wait`` result so
        nothing reports it twice; else ``None`` at once, and an exit with an error within
        ``START_FAILURE_SECONDS`` is marked ``start_failed`` and calls ``notice`` from the thread that saw it."""
        with self._lock:
            if session is not (self._running.get(session.id) or self._finished.get(session.id)):
                return None  # not tracked here: nothing will see it exit
        if session._completion_event.is_set() and session.exit_code not in (0, None):
            self._completion_consumed.add(session.id)
            return self._exit_snapshot(session, "exited")
        session._start_notice = notice or (lambda: None)
        if session.exited:  # before the hook was there to see it
            self._note_start_failure(session)
        return None

    def _note_start_failure(self, session) -> None:
        with self._lock:
            notice, session._start_notice = session._start_notice, None
        if (notice is None or session.completion_reason != "exited" or session.exit_code in (0, None)
                or time.time() - session.started_at > START_FAILURE_SECONDS):
            return
        session.start_failed = True
        try:
            notice()
        except Exception:
            logger.warning("Could not arm the start-failure notice of %s", session.id, exc_info=True)

    def unread_start_failures(self, owner_task_id: str, since: float) -> list:
        """Failed starts ``owner_task_id`` made after ``since`` whose exit the agent has not been given."""
        with self._lock:
            return [s for s in self._finished.values()
                    if s.start_failed and s.owner_task_id == owner_task_id and s.started_at >= since
                    and s._completion_event.is_set() and s.id not in self._completion_consumed
                    and started_in_this_profile(s)]

    def take_start_failure(self, session) -> dict:
        """The completion notice of ``session``, consumed: no queue, watcher or later turn repeats it."""
        self._completion_consumed.add(session.id)
        return self._completion_notice(session)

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
