"""Ownership of automatic review work, including queue-to-worker and request-to-postlude gaps."""
from __future__ import annotations

import logging
import math
import time
from contextlib import nullcontext
from typing import Any

logger = logging.getLogger(__name__)
DEFAULT_SHUTDOWN_TIMEOUT_S = 120.0


def shutdown_timeout(task_cfg: dict | None = None) -> float:
    if task_cfg is None:
        from agent.background_review import _background_review_task_config
        task_cfg = _background_review_task_config()
    try:
        value = float(task_cfg.get("shutdown_timeout_s", DEFAULT_SHUTDOWN_TIMEOUT_S))
    except (TypeError, ValueError):
        return DEFAULT_SHUTDOWN_TIMEOUT_S
    return min(600.0, max(0.0, value)) if math.isfinite(value) else DEFAULT_SHUTDOWN_TIMEOUT_S


def _lock(agent: Any):
    return getattr(agent, "_background_review_lock", None) or nullcontext()


def _pending_locked(agent: Any) -> bool:
    from agent.review_idle_queue import QUEUE
    return (any(not run.worker_done.is_set() for run in getattr(agent, "_background_review_workers", ()))
            or QUEUE.has_pending_for(agent))


def has_pending_review(agent: Any) -> bool:
    if agent is None:
        return False
    with _lock(agent):
        return _pending_locked(agent)


def publish_review_status(agent: Any) -> None:
    callback = getattr(agent, "_background_review_status_callback", None)
    if not callable(callback):
        return
    try:
        with _lock(agent):
            event = {"pending": _pending_locked(agent), "revision": time.monotonic_ns(),
                     "shutdown_timeout_s": getattr(agent, "_review_shutdown_timeout_s", DEFAULT_SHUTDOWN_TIMEOUT_S)}
        callback(event)
    except Exception:
        logger.debug("Could not publish background review lifecycle", exc_info=True)


def bind_host_review_status(agent, sid: str, current_session) -> None:
    """An old worker cannot clear a successor agent's parent mirror."""
    import weakref
    try:
        ref = weakref.ref(agent)
    except TypeError:
        ref = lambda: agent

    def send(event):
        current = current_session()
        if current is None or current.get("agent") is not ref():
            return
        transport = current.get("transport")
        if transport is not None:
            transport.write({"jsonrpc": "2.0", "method": "compute_host.review_status",
                             "params": {"session_id": sid, **event}})
    agent._background_review_status_callback = send


def finish_review_worker(agent: Any, run: Any) -> None:
    from agent.background_review import finish_background_review_run
    finish_background_review_run(agent, run)
    with _lock(agent):
        getattr(agent, "_background_review_workers", set()).discard(run)
        run.worker_done.set()
    publish_review_status(agent)


def cancel_owned_reviews(agent: Any) -> None:
    """Fence queued/startup automatic work before closing resources; don't wait on provider."""
    from agent.background_review import _interrupt_background_review
    from agent.review_idle_queue import QUEUE
    with _lock(agent):
        agent._background_review_closing = True
        workers = tuple(getattr(agent, "_background_review_workers", ()))
    QUEUE.discard_for(agent)
    for run in workers:
        child = run.cancel()
        if child is not None:
            _interrupt_background_review(child, message="review owner closing", tool_reason="review owner closing")
    publish_review_status(agent)


def drain_background_reviews(agent: Any, *, timeout: float | None = None) -> bool:
    """Wait for receipts and teardown without converting idle deferral into immediate inference."""
    if agent is None:
        return True
    budget = shutdown_timeout() if timeout is None else max(0.0, float(timeout))
    deadline = time.monotonic() + budget
    while has_pending_review(agent):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            logger.warning("Background review exit timeout (session=%s, timeout=%.1fs); cancelling unfinished work",
                           getattr(agent, "session_id", ""), budget)
            cancel_owned_reviews(agent)
            return False
        with _lock(agent):
            run = next(iter(getattr(agent, "_background_review_workers", ())), None)
        if run is not None:
            run.worker_done.wait(min(remaining, 0.1))
        else:
            time.sleep(min(remaining, 0.1))
    return True


def seal_admitted_automatic_reviews(agent: Any, *, session_id: str, scope: Any):
    """Stop admitting new review work while preserving only already-started automatic
    workers. Never transfer an idle-queue item or a provider phase that has not begun.
    A reset does not retry an uncertain effect."""
    from agent.review_idle_queue import QUEUE
    with _lock(agent):
        if getattr(agent, "_background_review_closing", False):
            return ()
        workers = tuple(run for run in getattr(agent, "_background_review_workers", ())
                        if not run.worker_done.is_set())
        if not workers or any(not run.automatic or not run.request_started
                              or run.cancel_requested.is_set() or run.worker_thread is None
                              or getattr(run.receipt_owner, 'session_id', None) != session_id
                              or getattr(run.receipt_owner, 'scope', None) != scope
                              for run in workers):
            return ()
        agent._background_review_closing = True
    QUEUE.discard_for(agent)
    return workers
