"""Preserve a previously admitted resident automatic review on a clean local /new.

No new provider request, queued job, fresh parent or authorization is created here.
This process-local lease only delays eviction of the old resident's resources until
its already-owned automatic review worker acknowledges its complete postlude.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import time

from gateway.config import Platform

logger = logging.getLogger(__name__)
_MAX_PRESERVED_PER_AUTHORITY = 4


def preserved_review(live):
    return getattr(getattr(live, 'review', None), '_preserved_resident', None)


def cancel_preserved_review(live):
    lease = preserved_review(live)
    if lease is not None:
        lease.cancel()


class ResidentReviewHandoff:
    def __init__(self, authority, ref, live, agent, workers):
        self.authority, self.ref, self.live = authority, ref, live
        self.agent, self.workers = agent, workers
        self.done = threading.Event()
        self._cancel_lock = threading.Lock()
        self._cancelled = False

    def cancel(self):
        with self._cancel_lock:
            if self.done.is_set() or self._cancelled:
                return
            self._cancelled = True
        from agent.review_lifecycle import cancel_owned_reviews
        cancel_owned_reviews(self.agent)

    def cancel_and_wait(self):
        self.cancel()
        deadline = time.monotonic() + 2.0
        for run in self.workers:
            run.request_done.wait(max(0.0, deadline - time.monotonic()))

    def abandon(self):
        self.cancel()
        self.done.set()
        if preserved_review(self.live) is self:
            del self.live.review._preserved_resident

    def launch_release(self, runner, target, args, session_key):
        """Own cleanup under the old profile even while the new chat proceeds."""
        import asyncio
        from gateway.session_runtime_workers import track_owner_thread, untrack_owner_thread
        from gateway.session_retirement import retire_after_review
        from agent.review_lifecycle import DEFAULT_SHUTDOWN_TIMEOUT_S
        loop = asyncio.get_running_loop()
        budget = min(DEFAULT_SHUTDOWN_TIMEOUT_S, max(0.0, float(
            getattr(self.agent, '_review_shutdown_timeout_s', DEFAULT_SHUTDOWN_TIMEOUT_S))))
        deadline = time.monotonic() + budget

        def finished():
            if preserved_review(self.live) is self:
                del self.live.review._preserved_resident
            retire_after_review(self.authority, self.ref, self.live)

        def release():
            try:
                for run in self.workers:
                    if not run.worker_done.wait(max(0.0, deadline - time.monotonic())):
                        self.cancel()
                        break
                runner._run_release_in_profile_scope(target, args, session_key)
            finally:
                self.done.set()
                with contextlib.suppress(RuntimeError):
                    loop.call_soon_threadsafe(finished)

        for run in self.workers:
            track_owner_thread(self.authority, run.worker_thread)
        thread = threading.Thread(target=release, daemon=True, name='resident-review-release')
        track_owner_thread(self.authority, thread)
        try:
            thread.start()
        except BaseException:
            untrack_owner_thread(self.authority, thread)
            self.abandon()
            raise


def preserve_resident_review(authority, session_id, live, target):
    """The owner loop has committed a clean /new. The old exact resident may still
    have provider-admitted automatic work. No lookup of the successor is permitted."""
    if (getattr(live.source, 'platform', None) != Platform.LOCAL or
            authority.sessions.get(session_id) is not live or preserved_review(live) is not None):
        return None
    if sum(1 for current in authority.sessions.values()
           if (lease := preserved_review(current)) is not None and not lease.done.is_set()) >= _MAX_PRESERVED_PER_AUTHORITY:
        return None
    from gateway.session_contract import SessionRef
    from gateway.session_persistence import authority_persistence
    from persistence.core.errors import AuthorityRefusal
    from agent.agent_init_session import agent_interface
    from agent.review_lifecycle import seal_admitted_automatic_reviews
    ref = SessionRef(authority.profile_id, session_id)
    try:
        authority._require_admission_open()
        agent = authority.agent(ref)
        if agent is None or getattr(agent, 'session_id', None) != target:
            return None
        store = agent_interface(agent)
        if store is None or store.scope != authority_persistence(authority).scope:
            return None
        workers = seal_admitted_automatic_reviews(agent, session_id=target, scope=store.scope)
    except (AuthorityRefusal, AttributeError, TypeError):
        return None
    if workers:
        lease = ResidentReviewHandoff(authority, ref, live, agent, workers)
    else:
        # A queued review has not started an inference or written a tool effect.
        # Move only its original exact slot, never a dispatching/retry item.
        from agent.review_idle_queue import QUEUE
        from gateway.session_queued_review import QueuedReviewHandoff
        lease = QueuedReviewHandoff(authority, ref, live, agent)
        lock = getattr(agent, "_background_review_lock", None)
        with lock if lock is not None else contextlib.nullcontext():
            moved = (not getattr(agent, "_background_review_closing", False)
                     and not getattr(agent, "_background_review_workers", ())
                     and QUEUE.transfer_pending(agent, target, store.scope, lease))
            # The old resident will be evicted. No pending or selected queue
            # entry may subsequently open a provider on its closing runtime.
            agent._background_review_closing = True
        if not moved:
            from agent.review_lifecycle import cancel_owned_reviews
            if QUEUE.has_pending_for(agent):
                logger.info("Queued review cancelled at /new: no valid transferable owner intent")
            cancel_owned_reviews(agent)
            return None
    live.review._preserved_resident = lease
    return lease
