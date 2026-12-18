"""Order tool dispatch and UI callbacks across worker abandonment."""

from __future__ import annotations

import logging
import threading
from typing import Callable


logger = logging.getLogger(__name__)


class _StartOrderGate:
    """Serialize worker dispatch by submit order (prompts appear in call order); ``abandon()``
    releases every parked worker so none dispatches a tool the turn already gave up on."""

    def __init__(self, timeout: float) -> None:
        self._condition = threading.Condition()
        self._next_order = 0
        self._timeout = timeout
        self.abandoned = threading.Event()

    def abandon(self) -> None:
        self.abandoned.set()
        with self._condition:
            self._condition.notify_all()

    def begin_in_order(self, order: int, callback=None, *, tool_name: str = "") -> bool:
        """Wait for ``order``, run ``callback``, advance. Returns False if abandoned."""
        with self._condition:
            # Bounded wait so one wedged dispatch can't starve later-ordered workers; on
            # expiry proceed out of order (interleaved prompts beat starvation). ``>=`` (not
            # ``==``) releases every skipped worker at once; abandoned short-circuits.
            in_order = self._condition.wait_for(
                lambda: self._next_order >= order or self.abandoned.is_set(), timeout=self._timeout,
            )
            if self.abandoned.is_set():
                return False  # the turn already synthesized this result; don't advance
            if not in_order:
                logger.warning(
                    "start-order gate timed out for %s (order=%d next=%d); proceeding out of order",
                    tool_name or "tool", order, self._next_order,
                )
        # Start callbacks include UI bridges and filesystem checkpoints. They may
        # block: holding the condition here prevents BOTH bounded gate waits and
        # abandon() from acquiring it, defeating the executor's deadline.
        try:
            if callback is not None:
                callback()
        finally:
            with self._condition:
                self._next_order = max(self._next_order, order + 1)
                self._condition.notify_all()
        # Abandonment may have won while preflight was running. Its resumption
        # must not authorize a tool whose result the owner has already settled.
        return not self.abandoned.is_set()


class _ToolLifecycle:
    """Order stable-ID callbacks without making the owner wait for a blocked start.

    A UI start can block before publishing (e.g. reading an edit snapshot). If
    the owner settles meanwhile, that callback must finish before completion
    cleans up its state. Completion also prevents a not-yet-entered late start.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._starting = False
        self._completed = False
        self._pending_complete: Callable[[], None] | None = None

    def start(self, callback: Callable[[], None]) -> None:
        with self._lock:
            if self._completed:
                return
            self._starting = True
        try:
            callback()
        finally:
            with self._lock:
                self._starting = False
                complete, self._pending_complete = self._pending_complete, None
            if complete is not None:
                complete()

    def complete(self, callback: Callable[[], None]) -> None:
        with self._lock:
            # One start/completion pair per call: the first completion owns cleanup.
            if self._completed:
                return
            self._completed = True
            if self._starting:
                self._pending_complete = callback
                return
        callback()
