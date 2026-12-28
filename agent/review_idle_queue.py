"""Idle deferral for background reviews on the managed local runtime.

On the managed llama-server the post-turn review fork monopolizes the GPU the next prompt
needs and the next live turn cancels it (decode cost paid, learning lost). Reviews bound for
the managed endpoint are therefore queued and dispatched when the machine is quiet
(``auxiliary.background_review.defer``: ``auto`` = exactly that case, ``never`` = old behavior;
explicit /refine never defers). One slot per session, newest snapshot wins (a review replays
the whole conversation, so coalescing is dedup, not loss); aged-out items (defer_max_age_s,
default 30 min) dispatch regardless of idleness; in-memory best-effort like the immediate
fork. Idle truth is the supervisor's /slots held for a settle window.
The queue limits automatic review snapshots, not plugin jobs whose completion
handles have their own launch and cancellation ownership.
"""

from __future__ import annotations

import contextvars
import json
import logging
import sys
import threading
import time
import urllib.request
import weakref
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

_IDLE_SETTLE_S = 15.0  # quiet window: two back-to-back prompts must not look idle, a coffee break must
_POLL_INTERVAL_S = 5.0  # poll cadence while non-empty; the thread parks when empty
_MAX_AGE_DEFAULT_S = 30.0 * 60.0  # dispatch regardless of idleness past this age
_PENDING_SNAPSHOT_BYTES_MAX = 8 * 1024 * 1024
_PENDING_REVIEWS_MAX = 16


def profile_queue_key(session_id: str, origin: str = "automatic") -> str:
    """Namespace a process-wide queue by its profile, owner and producer."""
    from hermes_constants import hermes_home_key
    return json.dumps((hermes_home_key(), origin, session_id), ensure_ascii=False)


def defer_mode(task_cfg: Optional[dict[str, Any]]) -> str:
    """'auto' (default) or 'never' from auxiliary.background_review.defer."""
    raw = str((task_cfg or {}).get("defer", "auto")).strip().lower()
    return raw if raw in ("auto", "never") else "auto"


def defer_max_age_s(task_cfg: Optional[dict[str, Any]]) -> float:
    try:
        value = float((task_cfg or {}).get("defer_max_age_s", _MAX_AGE_DEFAULT_S))
    except (TypeError, ValueError):
        return _MAX_AGE_DEFAULT_S
    return value if value > 0 else _MAX_AGE_DEFAULT_S


def review_targets_managed_local(agent: Any, task_cfg: Optional[dict[str, Any]]) -> bool:
    """Would this review fork decode on the llama-server WE manage? Exact netloc match against the
    supervisor state file; any failure reads False (immediate spawn is the safe default). The cheap
    TTL-cached netloc probe runs FIRST so cloud-only installs skip runtime resolution on the turn's tail."""
    try:
        from agent.auxiliary_managed_local import _is_managed_local_endpoint, _managed_local_netloc

        if not _managed_local_netloc():
            return False
        from agent.background_review import _resolve_review_runtime

        runtime = _resolve_review_runtime(agent, task_cfg)
        return _is_managed_local_endpoint(runtime.get("base_url"))
    except Exception:
        return False


def _retained_snapshot_bytes(value: Any, *, stop_after: Optional[int] = None) -> int:
    """Approximate the reachable JSON-shaped review snapshot without copying it."""
    total = 0
    seen: set[int] = set()
    stack = [value]
    while stack:
        current = stack.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen.add(identity)
        total += sys.getsizeof(current)
        if stop_after is not None and total > stop_after:
            return total
        if isinstance(current, dict):
            stack.extend(current.keys())
            stack.extend(current.values())
        elif isinstance(current, (list, tuple, set, frozenset)):
            stack.extend(current)
    return total


def _agent_ref(agent: Any) -> Callable[[], Any]:
    try:
        return weakref.ref(agent)
    except TypeError:
        # Legacy non-weak-referenceable test doubles.
        return lambda: agent


@dataclass(slots=True)
class _PendingReview:
    agent_ref: Callable[[], Any]
    session_key: str
    kwargs: dict[str, Any]
    enqueued_at: float
    context: contextvars.Context
    # Other review-shaped work under the same idle rules (a plugin session fork): run this instead
    # of the agent's review spawn. ``kwargs["task_cfg"]`` still drives the age-out.
    dispatch: Optional[Callable[[], None]] = None
    snapshot_bytes: int = 0
    claim_refunds: list[Callable[[], None]] = field(default_factory=list)
    intent: Any = None
    handoff: Any = None

    def parent(self) -> Any:
        return self.agent_ref()


class ReviewIdleQueue:
    """Session-coalescing queue + idle-gated dispatcher thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingReview] = {}
        self._dispatching: dict[int, _PendingReview] = {}
        self._wake = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._live_turns = 0
        self._quiet_since: Optional[float] = None
        # Test seams — replaced by unit tests, never in production.
        self._now: Callable[[], float] = time.monotonic
        self._server_idle: Callable[[], bool] = _managed_server_idle

    def note_turn_started(self) -> None:
        with self._lock:
            self._live_turns += 1
            self._quiet_since = None

    def note_turn_finished(self) -> None:
        with self._lock:
            self._live_turns = max(0, self._live_turns - 1)
            if self._live_turns == 0:
                self._quiet_since = self._now()
        self._wake.set()

    def _enforce_review_bounds_locked(self) -> list[_PendingReview]:
        # Plugin forks have their own completion handle/fencing lifecycle. Never
        # silently evict one to put pressure on best-effort automatic reviews.
        reviews = [item for item in self._pending.values() if item.dispatch is None]
        total = sum(item.snapshot_bytes for item in reviews)
        evicted = []
        while len(reviews) > _PENDING_REVIEWS_MAX or total > _PENDING_SNAPSHOT_BYTES_MAX:
            oldest = min(reviews, key=lambda item: item.enqueued_at)
            del self._pending[oldest.session_key]
            reviews = [item for item in reviews if item is not oldest]
            total -= oldest.snapshot_bytes
            evicted.append(oldest)
        return evicted

    def enqueue(self, agent: Any, session_key: str, kwargs: dict[str, Any],
                dispatch: Optional[Callable[[], None]] = None) -> bool:
        """Coalesce every session's reviews while bounding best-effort review snapshots.

        A preempted review merges scope and retry count without reinstating its older
        snapshot. Plugin dispatch jobs retain their existing ownership and are not evicted.
        """
        # Size incoming data outside the queue lock. A requeue can merge with
        # a newer queued review without reinstating its older snapshot.
        from agent.review_signals import current_skill_review_refund
        if dispatch is None:
            from agent.review_lifecycle import shutdown_timeout
            agent._review_shutdown_timeout_s = shutdown_timeout(kwargs.get("task_cfg"))
        claim = current_skill_review_refund() if dispatch is None else None
        stored = dict(kwargs)
        superseded = None
        size = (_retained_snapshot_bytes(stored.get("messages_snapshot", ()),
                                         stop_after=_PENDING_SNAPSHOT_BYTES_MAX)
                if dispatch is None else 0)
        from agent.review_queue_intent import capture_queued_intent
        intent = capture_queued_intent(agent, kwargs) if dispatch is None and size <= _PENDING_SNAPSHOT_BYTES_MAX else None
        with self._lock:
            if dispatch is None and getattr(agent, "_background_review_closing", False) is True:
                return False
            existing = self._pending.get(session_key)
            enqueued_at = existing.enqueued_at if existing is not None else self._now()
            keep_existing = (existing is not None and existing.dispatch is None and existing.handoff is None
                             and dispatch is None and bool(stored.get("_requeue_attempts")))
            if keep_existing:
                item = existing
            else:
                if size > _PENDING_SNAPSHOT_BYTES_MAX:
                    logger.warning("Deferred background review dropped: snapshot>%d bytes", _PENDING_SNAPSHOT_BYTES_MAX)
                    return False
                # Preserve the plugin dispatch ownership; its completion handle
                # cannot be dropped simply because a parent weakref expires.
                parent = _agent_ref(agent) if dispatch is None else lambda: agent
                ctx = contextvars.copy_context()
                if dispatch is None:
                    from agent.review_summary import REVIEW_OWNER, capture_owner
                    if ctx.get(REVIEW_OWNER) is None:
                        ctx.run(REVIEW_OWNER.set, capture_owner(agent))
                item = _PendingReview(parent, session_key, stored, enqueued_at, ctx, dispatch, size, intent=intent)
            if existing is not None and existing.dispatch is None and existing.handoff is None and dispatch is None:
                both = (existing.kwargs, stored)
                item = replace(item, claim_refunds=list(existing.claim_refunds), kwargs={
                    **item.kwargs, "_requeue_attempts": max(kw.get("_requeue_attempts", 0) for kw in both),
                    **{scope: any(kw.get(scope) for kw in both) for scope in ("review_memory", "review_skills")}})
            if item.intent is not None:
                item.intent = (None if item.kwargs.get("_requeue_attempts") else replace(item.intent,
                              review_memory=bool(item.kwargs.get("review_memory")),
                              review_skills=bool(item.kwargs.get("review_skills"))))
            if claim is not None:
                item.claim_refunds.append(claim)
            if existing is not None and existing.dispatch is None and (dispatch is not None or existing.handoff is not None):
                superseded = existing
            self._pending[session_key] = item
            evicted = self._enforce_review_bounds_locked()
            retained = self._pending.get(session_key) is item
            queued = len(self._pending)
        if queued:
            self._ensure_thread()
            self._wake.set()
        if superseded is not None:
            self._refund_claims(superseded)
        if evicted:
            logger.warning("Deferred background review queue pressure: evicted %d oldest review(s)", len(evicted))
            for removed in evicted:
                self._refund_claims(removed)
                if (parent := removed.parent()) is not None:
                    from agent.review_lifecycle import publish_review_status
                    publish_review_status(parent)
        if retained:
            logger.info("Background review deferred (session=%s, queued=%d)", session_key[-12:], queued)
            if dispatch is None:
                from agent.review_lifecycle import publish_review_status
                publish_review_status(agent)
        return retained

    def pending_snapshot_bytes(self) -> int:
        with self._lock:
            return sum(item.snapshot_bytes for item in self._pending.values() if item.dispatch is None)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)

    def has_pending_for(self, agent: Any) -> bool:
        with self._lock:
            return any(item.dispatch is None and item.parent() is agent
                       for item in (*self._pending.values(), *self._dispatching.values()))

    @staticmethod
    def _refund_claims(item: _PendingReview) -> None:
        if item.handoff is not None:
            item.handoff.drop()
        refunds, item.claim_refunds = item.claim_refunds, []
        for refund in refunds:
            try:
                # A different profile's enqueue may have evicted this item.
                item.context.copy().run(refund)
            except Exception:
                logger.warning("Deferred review cadence refund failed", exc_info=True)

    def transfer_pending(self, agent, session_id, scope, handoff) -> bool:
        """Atomically replace exactly one still-queued automatic item. Drop the
        old parent, callback context, raw settings and full snapshot in place;
        retain the original age/queue slot and cadence claims."""
        with self._lock:
            if any(item.parent() is agent for item in self._dispatching.values()):
                return False
            matches = [item for item in self._pending.values()
                       if item.dispatch is None and item.handoff is None and item.parent() is agent]
            if len(matches) != 1:
                return False
            item = matches[0]
            intent = item.intent
            age = defer_max_age_s(item.kwargs.get("task_cfg"))
            if (intent is None or intent.session_id != session_id or intent.scope != scope or
                    intent.gateway_key != getattr(agent, "_gateway_session_key", None) or
                    item.kwargs.get("_requeue_attempts") or age > _MAX_AGE_DEFAULT_S):
                return False
            handoff.bind(intent, item.claim_refunds)
            self._pending[item.session_key] = replace(item, agent_ref=lambda: None,
                kwargs={"task_cfg": {"defer_max_age_s": age}},
                context=contextvars.Context(), snapshot_bytes=0, claim_refunds=[], handoff=handoff)
            return True

    def discard_handoff(self, handoff) -> None:
        discarded = []
        with self._lock:
            for key, item in list(self._pending.items()):
                if item.handoff is handoff:
                    discarded.append(self._pending.pop(key))
        for item in discarded:
            self._refund_claims(item)

    def discard_for(self, agent: Any) -> None:
        """Fence this parent's queued automatic reviews; plugin handles own cancellation."""
        discarded = []
        with self._lock:
            for key, item in list(self._pending.items()):
                if item.dispatch is None and item.parent() is agent:
                    discarded.append(self._pending.pop(key))
        for item in discarded:
            self._refund_claims(item)

    def discard(self, session_key: str, dispatch: Callable[[], None]) -> None:
        """Drop the session's pending item when it is still ``dispatch``'s (a fenced plugin fork);
        a newer item that replaced it stays queued."""
        with self._lock:
            item = self._pending.get(session_key)
            if item is not None and item.dispatch is dispatch:
                del self._pending[session_key]

    def _ensure_thread(self) -> None:
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, daemon=True, name="bg-review-idle-queue")
                self._thread.start()

    def quiet_period(self) -> tuple[float, Optional[float]]:
        """Process-wide quiet clock: (seconds since the last live turn ended, the stamp that quiet period began
        at). ``(0.0, None)`` while any turn runs or before the first turn ends."""
        with self._lock:
            if self._live_turns > 0 or self._quiet_since is None:
                return 0.0, None
            return self._now() - self._quiet_since, self._quiet_since

    def _quiet_for(self) -> float:
        """Seconds this process has been turn-free (0 while a turn runs)."""
        return self.quiet_period()[0]

    def _pop_dispatchable(self) -> Optional[_PendingReview]:
        """Oldest aged-out item, else the oldest item once quiet+idle hold."""
        with self._lock:
            if not self._pending:
                return None
            now = self._now()
            aged = [p for p in self._pending.values()
                    if now - p.enqueued_at >= defer_max_age_s(p.kwargs.get("task_cfg"))]
            candidate = min(aged, key=lambda p: p.enqueued_at) if aged else None
        if candidate is None and (self._quiet_for() < _IDLE_SETTLE_S or not self._server_idle()):
            return None
        with self._lock:
            if candidate is None:
                if not self._pending:
                    return None
                candidate = min(self._pending.values(), key=lambda p: p.enqueued_at)
            picked = self._pending.pop(candidate.session_key, None)
            if picked is not None and picked.dispatch is None:
                self._dispatching[id(picked)] = picked
            return picked

    def _run(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                if not self._pending:
                    self._wake.clear()
                    continue
            item = None
            try:
                item = self._pop_dispatchable()
                if item is not None:
                    # The shared dispatcher has no caller profile. Enter the item's context
                    # before reading config AND spawning the context-propagating review worker.
                    item.context.run(self._dispatch, item)
            except Exception:
                logger.warning("Deferred review dispatch failed", exc_info=True)
            if item is None:
                time.sleep(_POLL_INTERVAL_S)

    def _dispatch(self, item: _PendingReview) -> None:
        agent = item.parent()
        accepted = False
        try:
            if item.dispatch is not None:
                item.dispatch()
                return
            if item.handoff is not None:
                accepted = item.handoff.dispatch()
                return
            if (agent is None or getattr(agent, "_background_review_closing", False) is True
                    or not self._still_enabled(item)):
                return
            from agent.review_summary import REVIEW_OWNER, review_owner_matches
            owner = REVIEW_OWNER.get()
            if owner is not None and not review_owner_matches(owner, agent):
                return
            logger.info("Dispatching deferred background review (session=%s, waited=%.0fs, queued=%d)",
                        item.session_key[-12:], self._now() - item.enqueued_at, self.pending_count())
            accepted = agent._spawn_background_review_now(**item.kwargs) is not False
        finally:
            if item.dispatch is None and not accepted:
                self._refund_claims(item)
            with self._lock:
                self._dispatching.pop(id(item), None)
            if item.dispatch is None and agent is not None:
                from agent.review_lifecycle import publish_review_status
                publish_review_status(agent)

    @staticmethod
    def _still_enabled(item: _PendingReview) -> bool:
        """Re-check the enabled gate at DISPATCH time (disabling reviews while queued must stick). Fail-open."""
        try:
            from agent.background_review import load_background_review_settings

            return load_background_review_settings()[0]
        except Exception:
            return True


def _managed_server_idle() -> bool:
    """No processing slot on any loaded model of the managed router; unreachable/no state file reads idle."""
    try:
        from hermes_cli.local_runtime.supervisor import state_path
        from urllib.parse import quote

        state = json.loads(state_path().read_text(encoding="utf-8-sig"))
        base = str(state.get("base_url", "")).rsplit("/v1", 1)[0]
        headers = {"Authorization": f"Bearer {state.get('api_key', '')}"}
        if not base:
            return True

        def _get(path: str) -> Any:
            with urllib.request.urlopen(urllib.request.Request(f"{base}{path}", headers=headers), timeout=3) as r:
                return json.loads(r.read())

        loaded = [m["id"] for m in _get("/models").get("data", [])
                  if (m.get("status") or {}).get("value") in ("loaded", "ready")]
        return not any(
            # autoload=false: a model unloaded since the /models read must not load again for a status read.
            s.get("is_processing") for mid in loaded
            for s in _get(f"/slots?model={quote(mid)}&autoload=false") if isinstance(s, dict)
        )
    except Exception:
        return True


# Module singleton — one queue per process, like the load-progress watcher.
QUEUE = ReviewIdleQueue()
