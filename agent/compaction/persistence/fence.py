"""Deterministic commit-boundary fence for ``agent/compaction/``.

Fences timeout cancellation and host unwinds against post-summary session mutation: cancellation
either wins before mutation starts or waits for an already-started commit to finish completely.
"""

from __future__ import annotations

import sys
import threading
import time
from typing import Any, Callable, Optional

from agent.compaction.persistence.deadline import CompressionClock


class CompressionCommitFence:
    """Fence timeout cancellation against post-summary session mutation.

    The sync worker thread cannot be killed; the fence makes the commit boundary deterministic:
    cancellation wins before mutation starts, or waits for an already-started commit to finish
    completely.
    """

    def __init__(
        self,
        total_ceiling_seconds: float | None = None,
        *,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self._monotonic = monotonic or (lambda: time.monotonic())
        self._lock = threading.Lock()
        self._cancelled = False
        self._commit_started = False
        # Lock-free commit-phase marker: readable without self._lock so hosts can observe a hung commit.
        self._commit_phase = threading.Event()
        # Lock-free admission revocation on any host unwind so future commits are refused without blocking.
        self._admission_revoked = False
        # Holder-qualified durable-lock release hook (no ABA on a replacement holder).
        self._lock_release_guard = threading.Lock()
        self._cancelled_lock_release: Optional[Callable[[], None]] = None
        self._cancelled_lock_release_requested = False
        self.clock = CompressionClock(self._monotonic)
        self._last_progress = self._monotonic()
        self._progress_observed = False
        self._deadline: float | None = None
        self._hard_deadline: float | None = None
        self._retain_cancelled_lock_until_worker_done = False
        self._commit_watermark_fenced = False
        if total_ceiling_seconds is not None:
            self.set_total_ceiling_seconds(total_ceiling_seconds)

    def set_total_ceiling_seconds(self, seconds: float) -> None:
        """Arm the wall-clock deadline shared by the host and worker."""
        seconds = float(seconds)
        if seconds <= 0:
            raise ValueError("total compression ceiling must be positive")
        self._deadline = self._capped(self._monotonic() + seconds)

    def set_precommit_deadline_monotonic(self, deadline: float) -> None:
        """Arm one absolute pre-commit deadline shared across route attempts (primary + stall retry)."""
        deadline = float(deadline)
        if deadline <= 0:
            raise ValueError("compression deadline must be positive")
        self._deadline = self._capped(deadline)

    def cap_deadline_monotonic(self, hard_deadline: float | None) -> None:
        """Outer limit (``context_hard_ceiling_seconds``) that no arm or prompt-reading extension passes."""
        with self._lock:
            self._hard_deadline = hard_deadline
            self._deadline = None if self._deadline is None else self._capped(self._deadline)

    def _capped(self, deadline: float) -> float:
        return deadline if self._hard_deadline is None else min(deadline, self._hard_deadline)

    def extend_deadline(self, seconds: float) -> bool:
        """Push the armed deadline back by *seconds*. A cancelled attempt or passed deadline stays final."""
        if seconds <= 0 or not self._lock.acquire(blocking=False):
            return False
        try:
            alive = self._deadline is not None and not self.deadline_exceeded and not self.is_cancelled
            if alive:
                self._deadline = self._capped(self._deadline + seconds)
            return alive
        finally:
            self._lock.release()

    def touch_progress(self) -> None:
        """Record forward progress (a streamed token); a bare float store is atomic, so no lock."""
        self._last_progress = self._monotonic() - self.clock.credit()
        self._progress_observed = True

    @property
    def progress_observed(self) -> bool:
        """Whether semantic provider progress was reported for this attempt."""
        return self._progress_observed

    @property
    def deadline_exceeded(self) -> bool:
        deadline = self.deadline_monotonic
        return deadline is not None and self._monotonic() >= deadline

    @property
    def deadline_monotonic(self) -> float | None:
        """Live absolute deadline, including prompt reading and loopback suspend credit."""
        return None if self._deadline is None else self._deadline + self.clock.credit()

    def seconds_since_progress(self) -> float:
        """Seconds since the worker last reported forward progress."""
        return max(0.0, self._monotonic() - self.clock.credit() - self._last_progress)

    def cancel_before_commit(self, cancel_event: Any = None) -> bool:
        """Cancel a pending commit (``True``), or block until an active commit finishes (``False``)."""
        with self._lock:
            if not self._commit_started:
                self._cancelled = True
            if cancel_event is not None:
                cancel_event.set()
            return not self._commit_started

    def try_cancel_before_commit(self) -> Optional[bool]:
        """Non-blocking :meth:`cancel_before_commit`; ``None`` while an active commit owns the fence."""
        if not self._lock.acquire(blocking=False):
            return None
        try:
            if not self._commit_started:
                self._cancelled = True
            return not self._commit_started
        finally:
            self._lock.release()

    def begin_commit(self, cancel_event: Any = None) -> bool:
        """Atomically admit commit unless a hard cancellation already won."""
        self._lock.acquire()
        if self.is_cancelled or self._admission_revoked or (cancel_event is not None and bool(cancel_event.is_set())):
            self._cancelled = True
            self._lock.release()
            if self._admission_revoked:
                self.release_cancelled_compression_lock()
            return False
        self._commit_started = True
        self._commit_phase.set()
        return True

    def finish_commit(self) -> None:
        """Leave a commit boundary entered by :meth:`begin_commit`."""
        self._commit_phase.clear()
        self._lock.release()
        if self._admission_revoked:
            self.release_cancelled_compression_lock()

    @property
    def commit_in_flight(self) -> bool:
        """Lock-free read: an admitted commit is in progress."""
        return self._commit_phase.is_set()

    @property
    def is_cancelled(self) -> bool:
        """True after cancellation won before the commit boundary."""
        return self._cancelled or self._admission_revoked or self.deadline_exceeded

    def retain_compression_lock_until_worker_done(self) -> None:
        """Prevent a timed-out live worker from overlapping a retry."""
        self._retain_cancelled_lock_until_worker_done = True

    def mark_commit_watermark_fenced(self) -> None:
        """Record a watermark-bounded commit (later rows survive as tail)."""
        self._commit_watermark_fenced = True

    @property
    def commit_watermark_fenced(self) -> bool:
        """Lock-free read: the worker's commit is watermark-bounded."""
        return self._commit_watermark_fenced

    def allow_cancelled_lock_release(self) -> None:
        """Undo :meth:`retain_compression_lock_until_worker_done` once a bounded join proved the worker exited."""
        self._retain_cancelled_lock_until_worker_done = False

    def revoke_commit_admission(self) -> None:
        """Revoke FUTURE commit admission without blocking on the fence lock."""
        self._admission_revoked = True
        if self._lock.acquire(blocking=False):
            try:
                self.release_cancelled_compression_lock()
            finally:
                self._lock.release()

    def begin_lock_setup(self) -> bool:
        """Hold the fence across lock acquisition + release-hook publication so a timeout cannot win between."""
        self._lock.acquire()
        if self.is_cancelled or self._admission_revoked:
            self._lock.release()
            return False
        return True

    def finish_lock_setup(self) -> None:
        """Leave a lock setup boundary entered by :meth:`begin_lock_setup`."""
        self._lock.release()

    def register_cancelled_lock_release(self, release: Callable[[], None]) -> bool:
        """Publish the worker's holder-qualified release; if cleanup was already requested, run it and return True."""
        with self._lock_release_guard:
            self._cancelled_lock_release = release
            requested = self._cancelled_lock_release_requested
        if requested:
            release()
        return requested

    def clear_cancelled_lock_release(self, release: Callable[[], None]) -> None:
        """Forget ``release`` after the worker's normal cleanup finishes."""
        with self._lock_release_guard:
            if self._cancelled_lock_release is release:
                self._cancelled_lock_release = None

    def release_cancelled_compression_lock(self) -> None:
        """After cancellation won: release the worker's lock (a request ahead of hook publication is retained)."""
        if self._retain_cancelled_lock_until_worker_done:
            return
        with self._lock_release_guard:
            self._cancelled_lock_release_requested = True
            release = self._cancelled_lock_release
        if release is not None:
            release()


# Reuse the pre-update class when an open process loaded the old module path before ``hermes update``
# so ``isinstance(..., CompressionCommitFence)`` in newly loaded code still accepts its live fences.
_prior_fence = sys.modules.get("agent.compaction.conversation_compression_fence")
_prior_fence_cls = _prior_fence.__dict__.get("CompressionCommitFence") if _prior_fence is not None else None
if isinstance(_prior_fence_cls, type):
    CompressionCommitFence = _prior_fence_cls  # type: ignore[misc]
