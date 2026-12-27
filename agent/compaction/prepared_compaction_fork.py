"""Read-only prepared-compaction borrowing for detached same-model forks.

A ``build_cache_parity_fork`` agent (background review, ``/refine``, ``/btw``, plugin
session fork) replays its parent's transcript prefix with compression detached
(``session_db=None, session_id=""``) so cooldown and streak counters never land on the
parent's row (#93057 / #38727). Without borrowing, the fork gets a fresh empty
``PreparedCompaction`` and re-summarizes inline even when the parent already holds (or is
currently running) a prepared summary for the same prefix (#176597).

``ForkPreparedCompaction`` snapshots the parent's completed summary or running pass under
the parent's lock at fork construction and can also peek the parent's same state object
read-only when a pass starts after the fork was built (``turn_finalizer`` runs
``maybe_prepare(..., origin="turn-end")`` after spawning the review thread). It never
mutates the parent's state, never cancels the parent's running pass, never touches
``state.db``, and never emits rows into ``hermes.prepared_compaction.count`` (the owning
parent retains the pass's 1-to-1 lifecycle).
"""
from __future__ import annotations

import logging
import time
import weakref
from dataclasses import replace
from typing import Any, Optional

from agent.compaction.prepared_compaction import (
    _WAIT_POLL_SECONDS,
    PreparedCompaction,
    PreparedSummary,
    _Miss,
    _PendingPass,
    _mismatch,
    _no_shrink,
)

logger = logging.getLogger(__name__)


def _weak_or_none(obj: Any) -> Optional[weakref.ref[Any]]:
    try:
        return weakref.ref(obj)
    except TypeError:
        return None


def _entry_supports_borrow(entry: Any) -> bool:
    """True when *entry* carries the ``borrowed`` field (false for a pre-update ``PreparedSummary``)."""
    return hasattr(entry, "borrowed")


def _pending_supports_borrow(pending: Any) -> bool:
    """True when *pending* supports fork waiter hooks and ``published`` (false for a pre-update ``_PendingPass``)."""
    return (
        callable(getattr(pending, "add_waiter", None))
        and callable(getattr(pending, "remove_waiter", None))
        and hasattr(pending, "published")
    )


class ForkPreparedCompaction(PreparedCompaction):
    """Read-only prepared-summary state installed on a detached same-model fork."""

    def __init__(
        self,
        parent_compressor: Any,
        parent_state: PreparedCompaction,
        parent_session_id: str,
        fork_compressor: Any,
    ) -> None:
        super().__init__()
        with parent_state._lock:
            entry, pending = parent_state._entry, parent_state._pending
        self._snapshot_entry: Optional[PreparedSummary] = (
            entry if entry is not None and entry.session_id == parent_session_id else None
        )
        self._snapshot_pending: Optional[_PendingPass] = (
            pending
            if (
                self._snapshot_entry is None
                and pending is not None
                and pending.window.session_id == parent_session_id
                and not pending.cancelled.is_set()
            )
            else None
        )
        self._parent_cc_ref = _weak_or_none(parent_compressor)
        self._parent_state_ref = _weak_or_none(parent_state)
        self._fork_cc_ref = _weak_or_none(fork_compressor)
        self._parent_session_id = parent_session_id

    def _clear_borrowed(self) -> None:
        with self._lock:
            self._snapshot_entry = None
            self._snapshot_pending = None
            self._parent_cc_ref = None
            self._parent_state_ref = None

    def restore(self, compressor: Any) -> None:
        # Detached forks never touch state.db.
        return

    def discard(self, reason: str, code: str = "session_boundary") -> None:
        self._clear_borrowed()

    def save(self, compressor: Any, reason: str, code: str) -> None:
        self._clear_borrowed()

    def forget(self, compressor: Any) -> None:
        self._clear_borrowed()

    def stop_for_provider_context(self) -> None:
        self._clear_borrowed()

    def _tail_cut_fits(self, messages: list[dict[str, Any]], start: int, end: int) -> bool:
        fork_cc = self._fork_cc_ref() if self._fork_cc_ref is not None else None
        tail_cut_fn = getattr(fork_cc, "_user_leading_tail_cut", None)
        return not callable(tail_cut_fn) or tail_cut_fn(messages, start, end) == end

    def _resolve_candidate(self) -> tuple[Optional[PreparedSummary], Optional[_PendingPass]]:
        """Consume the fork's borrow handles once and return ``(entry, pending)`` read-only."""
        with self._lock:
            entry, pending = self._snapshot_entry, self._snapshot_pending
            parent_cc = self._parent_cc_ref() if self._parent_cc_ref is not None else None
            parent_state = self._parent_state_ref() if self._parent_state_ref is not None else None
            self._snapshot_entry = self._snapshot_pending = None
            self._parent_cc_ref = self._parent_state_ref = None

        if entry is not None:
            return entry, None
        if pending is not None and (pending.done.is_set() or pending.cancelled.is_set()):
            published = getattr(pending, "published", None)
            if published is not None:
                return published, None
            pending = None

        # Peek the live parent only if it still owns the same PreparedCompaction object
        # (hand_over replaces it with a fresh empty instance, /new discards its contents).
        live_state = getattr(parent_cc, "prepared_compaction", None) if parent_cc is not None else None
        if isinstance(live_state, PreparedCompaction) and live_state is parent_state:
            with live_state._lock:
                live_entry, live_pending = live_state._entry, live_state._pending
            if live_entry is not None and live_entry.session_id == self._parent_session_id:
                return live_entry, None
            if (
                pending is None
                and live_pending is not None
                and live_pending.window.session_id == self._parent_session_id
                and not live_pending.cancelled.is_set()
            ):
                pending = live_pending

        if pending is not None and pending.done.is_set():
            return getattr(pending, "published", None), None
        return None, pending

    def _await_borrowed(
        self, pending: _PendingPass, session_id: str,
    ) -> tuple[Optional[PreparedSummary], Optional[_Miss]]:
        """Wait read-only for the parent's running pass without ever cancelling it.

        Forwards streaming progress and local prompt-reading extensions to this fork's host
        hooks via ``pending.add_waiter``. If this fork is interrupted (e.g. a new live turn
        preempting a background review), raises ``AuxiliaryExplicitCancellation`` promptly so
        the fork exits without running a fallback inline summary and without touching the
        parent's pass.
        """
        from agent.auxiliary_client import (
            AuxiliaryExplicitCancellation,
            _aux_progress,
            _capture_aux_cancel_check,
            _captured_aux_cancel_requested,
            _current_aux_stream_deadline,
            _effective_aux_timeout,
        )
        from agent.local_prompt_progress import current_prompt_reading_hook

        waiter_token = pending.add_waiter(getattr(_aux_progress, "hook", None), current_prompt_reading_hook())
        cancel_check = _capture_aux_cancel_check()
        fallback = time.monotonic() + float(_effective_aux_timeout("compression", None))
        logger.info(
            "prepared compaction: fork waiting for parent pass session=%s window=%d-%d",
            self._parent_session_id or session_id, pending.window.compress_start, pending.window.compress_end,
        )
        try:
            if cancel_check is not None and _captured_aux_cancel_requested(cancel_check):
                raise AuxiliaryExplicitCancellation()
            while not pending.done.wait(
                max(0.0, min(_WAIT_POLL_SECONDS, (_current_aux_stream_deadline() or fallback) - time.monotonic())),
            ):
                if cancel_check is not None and _captured_aux_cancel_requested(cancel_check):
                    raise AuxiliaryExplicitCancellation()
                if pending.cancelled.is_set() and pending.published is None:
                    return None, _Miss("discarded_while_waiting", "parent running pass discarded")
                if time.monotonic() >= (_current_aux_stream_deadline() or fallback):
                    return None, _Miss("wait_timeout", "parent running pass did not finish in time")
            if cancel_check is not None and _captured_aux_cancel_requested(cancel_check):
                raise AuxiliaryExplicitCancellation()
        finally:
            pending.remove_waiter(waiter_token)

        # Read pending.published directly: a concurrent parent take() may already have consumed
        # parent._entry and set pending.cancelled in its finally after a successful publish.
        published = getattr(pending, "published", None)
        if published is None or not _entry_supports_borrow(published) or published.identities != pending.window.identities:
            return None, _Miss("pass_failed_while_waiting", "parent running pass failed")
        return replace(published, session_id=session_id, restored=False, borrowed=True), None

    def take(
        self, messages: list[dict[str, Any]], session_id: str, start: int, *, eligible: bool,
    ) -> Optional[PreparedSummary]:
        entry, pending = self._resolve_candidate()
        if not eligible:
            return None

        waited: Optional[float] = None
        reason: Optional[_Miss] = None
        if entry is not None:
            if not _entry_supports_borrow(entry):
                reason = _Miss("incompatible_entry", "parent prepared summary predates fork borrowing")
                entry = None
            else:
                rebound = replace(entry, session_id=session_id, restored=False, borrowed=True)
                reason = _mismatch(rebound, messages, session_id, start)
                if reason is None and not self._tail_cut_fits(messages, start, rebound.compress_end):
                    reason = _Miss("shape_changed", "prepared cut would leave exempt tool rounds before a user turn")
                entry = rebound
        elif pending is not None:
            if not _pending_supports_borrow(pending):
                reason = _Miss("incompatible_pending", "parent running pass predates fork borrowing")
            else:
                rebound_window = replace(pending.window, session_id=session_id)
                reason = _mismatch(rebound_window, messages, session_id, start)
                if reason is None and not self._tail_cut_fits(messages, start, rebound_window.compress_end):
                    reason = _Miss("shape_changed", "running pass cut would leave exempt tool rounds before a user turn")
                if reason is None:
                    wait_started = time.monotonic()
                    with pending.clock.share_with_waiter():
                        entry, reason = self._await_borrowed(pending, session_id)
                    waited = time.monotonic() - wait_started
        else:
            return None

        if reason is None and entry is not None:
            reason = _no_shrink(entry, messages, start)
        if reason is not None or entry is None:
            logger.info(
                "prepared compaction: borrowed splice miss session=%s reason=%s",
                self._parent_session_id or session_id, reason,
            )
            return None
        logger.info(
            "prepared compaction: borrowed splice hit session=%s window=%d-%d",
            self._parent_session_id or session_id, entry.compress_start, entry.compress_end,
        )
        return replace(entry, waited=waited)


def share_for_fork(source: Any, target: Any) -> None:
    """Install a read-only ``ForkPreparedCompaction`` on detached same-model fork *target*
    pointing at live parent *source*'s prepared state. No-op unless both compressors have
    ``PreparedCompaction`` enabled and the parent compressor is bound to a non-empty session id."""
    live = getattr(source, "context_compressor", None)
    fork = getattr(target, "context_compressor", None)
    if live is None or fork is None:
        return
    parent_state = getattr(live, "prepared_compaction", None)
    fork_state = getattr(fork, "prepared_compaction", None)
    if not isinstance(parent_state, PreparedCompaction) or not isinstance(fork_state, PreparedCompaction):
        return
    parent_session_id = getattr(live, "_session_id", "") or ""
    if not isinstance(parent_session_id, str) or not parent_session_id:
        return
    fork.prepared_compaction = ForkPreparedCompaction(live, parent_state, parent_session_id, fork)
