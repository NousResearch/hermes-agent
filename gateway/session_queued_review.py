"""One process-local transfer of an already admitted, never-started automatic
review. Its queue slot remains the original one; its execution uses the original
session's canonical owner policy, not the resident's stale credential context.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
import time
import uuid

logger = logging.getLogger(__name__)


class QueuedReviewHandoff:
    def __init__(self, authority, ref, live, agent):
        self.authority, self.ref, self.live = authority, ref, live
        self.agent = agent  # used only for the existing cache eviction identity
        self.loop = asyncio.get_running_loop()
        self.intent = None
        self.refunds = []
        self.done = threading.Event()
        self._lock = threading.Lock()
        self._cancelled = False
        self.run = None
        self.reason = "pending"
        self._ready = False

    def bind(self, intent, refunds):
        # Called while the queue owns the old slot, before publication.
        self.intent, self.refunds = intent, list(refunds)

    def launch_release(self, runner, target, args, session_key):
        # The old resident is not the executor. Release it normally now.
        self._ready = True
        self.agent = None
        runner._spawn_release_thread(target, args, "agent-evict-queued-review",
                                     inline_fallback=True, session_key=session_key)

    def abandon(self):
        self.cancel()
        self.agent = None

    def _finished(self, *, refund):
        with self._lock:
            if self.done.is_set():
                return
            refunds, self.refunds = self.refunds, []
            self.done.set()
            if refund and self.reason == "pending":
                self.reason = "not_admitted"
        if refund:
            logger.info("Queued automatic review cancelled before inference: %s", self.reason)
            for fn in refunds:
                try:
                    fn()  # typed cadence refund already holds exact store scope
                except Exception:
                    logger.warning("Queued review claim refund failed", exc_info=True)
        with contextlib.suppress(RuntimeError):
            self.loop.call_soon_threadsafe(self._retire)

    def _retire(self):
        from gateway.session_review_handoff import preserved_review
        from gateway.session_retirement import retire_after_review
        if preserved_review(self.live) is self:
            del self.live.review._preserved_resident
        retire_after_review(self.authority, self.ref, self.live)

    def _cancel_run(self, run):
        if run is not None:
            from agent.background_review import _interrupt_background_review
            child = run.cancel()
            if child is not None:
                _interrupt_background_review(child, message="queued review owner cancelled",
                                             tool_reason="queued review owner cancelled")

    def drop(self):
        """Queue pressure, refusal or cancelled before a worker was admitted."""
        with self._lock:
            self._cancelled = True
            if self.reason == "pending":
                self.reason = "cancelled"
            run = self.run
        self._cancel_run(run)
        if run is None:
            self._finished(refund=True)

    def cancel(self):
        self.drop()
        from agent.review_idle_queue import QUEUE
        QUEUE.discard_handoff(self)

    def cancel_and_wait(self):
        self.cancel()
        with self._lock:
            run = self.run
        if run is not None:
            run.request_done.wait(2.0)

    def dispatch(self):
        """Queue dispatcher only; owner loop atomically claims its own side run."""
        with self._lock:
            if self._cancelled or self.done.is_set():
                return False
        try:
            future = asyncio.run_coroutine_threadsafe(self._start(), self.loop)
            return bool(future.result(timeout=10))
        except Exception:
            self.cancel()
            return False

    def _valid(self):
        from gateway.session_review_handoff import preserved_review
        authority = self.authority
        if (self._cancelled or self.done.is_set() or not self._ready or
                authority.sessions.get(self.ref.session_id) is not self.live or
                preserved_review(self.live) is not self or self.live.route != self.intent.gateway_key):
            return False
        authority._require_admission_open()
        return True

    async def _start(self):
        from agent.background_review import prepare_background_review_run
        from gateway.session_policy import policy_for_source
        from gateway.session_persistence import authority_persistence
        from gateway.session_tui_side import _spawn
        from persistence.core.errors import AuthorityRefusal
        try:
            if not self._valid():
                return False
            if authority_persistence(self.authority).scope != self.intent.scope:
                return False
            policy = policy_for_source(self.authority.runner, self.live.source)
            if (policy is None or policy.credential_ref is not None or policy.config_secret_ref is not None
                    or policy.safe_mode or policy.ignore_user_config):
                return False
            with self._lock:
                if self._cancelled or self.done.is_set() or self.run is not None:
                    return False
                run = prepare_background_review_run(self.live.review, automatic=True)
                if run is None:
                    return False
                self.run = run
        except (AuthorityRefusal, AttributeError, TypeError):
            return False
        task_id = f"queued_review_{uuid.uuid4().hex[:8]}"
        holder = [None]
        try:
            _spawn(self.authority, self.ref, task_id, "review.summary",
                   lambda: self._work(policy, task_id, holder, run), holder=holder)
            return True
        except Exception:
            from agent.review_lifecycle import finish_review_worker
            finish_review_worker(self.live.review, run)
            self._finished(refund=True)
            return False

    def _history(self, store):
        sid = self.intent.session_id
        row = store.sessions.get(sid)
        if row is None or row.archived or row.source == "bot_room":
            return None
        if store.lineage.resolve_resume_target(sid) != sid:
            return None
        if store.messages.conversation_revision(sid, include_lineage=True) != self.intent.revision:
            return None
        from agent.review_queue_intent import snapshot_digest
        history = [row.as_openai_message() for row in store.messages.read_resume_conversations(sid).model]
        if (snapshot_digest(history) != self.intent.snapshot or
                store.messages.conversation_revision(sid, include_lineage=True) != self.intent.revision):
            return None
        return history or None

    def _work(self, policy, task_id, holder, run):
        from agent.background_review import spawn_background_review_thread
        from agent.review_idle_queue import review_targets_managed_local
        from agent.review_lifecycle import finish_review_worker
        from agent.review_queue_intent import matches_fresh_agent
        from agent.review_summary import capture_owner
        from agent.turn_finalizer import _clone_background_review_messages
        from gateway.session_persistence import authority_persistence
        from gateway.session_policy import policy_for_source
        from gateway.session_tui_side import _side_agent, _side_scope
        from hermes_cli.config import load_config_readonly
        from tools.context import host_feature_enabled
        from utils import is_truthy_value
        fresh = None
        try:
            with _side_scope(self.authority, policy, task_id):
                # Strict current settings check: unlike the ordinary legacy queue,
                # a failed read is not authorization for a transferred review.
                from hermes_constants import hermes_home_key
                if (hermes_home_key() != hermes_home_key(self.intent.scope.profile_dir)
                        or not self._valid() or not host_feature_enabled("background_review")):
                    self.reason = "owner_or_feature_revoked"
                    return ""
                current = load_config_readonly()
                auxiliary = current.get("auxiliary")
                cfg = auxiliary.get("background_review") if isinstance(auxiliary, dict) else None
                if not isinstance(cfg, dict) or not is_truthy_value(cfg.get("enabled"), default=True):
                    self.reason = "disabled"
                    return ""
                store = authority_persistence(self.authority)
                if store.scope != self.intent.scope:
                    self.reason = "owner_changed"
                    return ""
                history = self._history(store)
                if history is None:
                    self.reason = "revision_changed_or_deleted"
                    return ""
                fresh = holder[0] = _side_agent(self.authority, policy, self.live, task_id,
                    session_id=self.intent.session_id, skip_memory=True)
                fresh._end_session_on_close = False
                fresh._print_fn = lambda *_a, **_kw: None
                if (not self._valid() or policy_for_source(self.authority.runner, self.live.source) is not policy
                        or not matches_fresh_agent(self.intent, fresh, cfg)
                        or not review_targets_managed_local(fresh, cfg)):
                    self.reason = "route_or_permissions_changed"
                    return ""

                def publish(event):
                    if (self.authority.sessions.get(self.ref.session_id) is self.live and
                            event.get("stored_session_id") == self.intent.session_id):
                        self.live.event_stream.publish(self.ref.session_id, event, event_type="review.summary")

                fresh.background_review_event_callback = publish
                run.receipt_owner = capture_owner(fresh)
                if (run.receipt_owner.scope != self.intent.scope or
                        run.receipt_owner.session_id != self.intent.session_id or
                        not self._valid()):
                    self.reason = "receipt_owner_changed"
                    return ""
                review, _ = spawn_background_review_thread(fresh, _clone_background_review_messages(history),
                    review_memory=self.intent.review_memory, review_skills=self.intent.review_skills,
                    task_cfg=cfg, review_run=run, explicit=False)
                review()
                if run.request_started:
                    self.reason = "started"
        except Exception:
            if self.reason == "pending":
                self.reason = "validation_or_worker_failed"
            logger.warning("Queued automatic review refused or failed", exc_info=True)
        finally:
            if fresh is not None:
                with contextlib.suppress(Exception):
                    fresh.release_clients()
            finish_review_worker(self.live.review, run)
            # If no provider-capable request began, its cadence claim is still owed.
            # Ambiguous effects are never retried or refunded.
            self._finished(refund=not run.request_started)
        return ""
