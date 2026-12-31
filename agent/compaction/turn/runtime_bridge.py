"""Host-side compaction bridge: the agent's compaction session, the ``_compress_context`` facade and worker compression APIs.

One module that no release or canary shipped, so a process that outlived ``hermes update`` and still
holds older compaction modules never gets a stale copy of it through an old path's shim. Importing it
loads only the standard library (``AIAgent`` and ``RuntimeSessionStore`` take their mixins from here at
start): every first-party dependency is imported inside the method that uses it.
"""

from __future__ import annotations

import contextlib
import copy
import functools
import logging
import threading
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import RLock

    from agent.compaction.policy import CompactionPolicy
    from agent.compaction.session import CompactionSession

# Same logger name as the origin module so log records / caplog filters are unchanged.
logger = logging.getLogger("run_agent")
_runtime_session_logger = logging.getLogger(__name__)


# The ``CompactionSession`` that decides for an agent's context engine. Every ``ContextEngine`` owns
# its session (``ContextEngine.compaction_session``): the default ``ContextCompressor`` builds it from
# its ``CompactionPolicy`` and adopts its durable latches; a plugin engine's window is rebuilt from its
# ``context_length`` and ``threshold_tokens`` (``engine_policy``). Owning it on the engine ties it to
# the engine's lifetime (a swapped engine starts clean) and leaves the agent with no extra state.
# ``AIAgent.compaction_session`` resolves through ``agent_compaction_session``.


def engine_policy(engine: Any) -> CompactionPolicy:
    """``CompactionPolicy`` for an engine without one: its window, and its trigger when it set one."""
    from agent.compaction.policy import CompactionPolicy
    policy = CompactionPolicy.from_config(None, int(engine.context_length or 0))
    threshold = int(engine.threshold_tokens or 0)
    return replace(policy, threshold=threshold) if threshold > 0 else policy


def agent_compaction_session(agent: Any) -> CompactionSession:
    """The session that decides for ``agent.compaction.context_compressor``, synced to its current window.

    An engine outside the ``ContextEngine`` contract has nowhere to keep latches, so it gets a
    one-shot session over its declared window (enough for stateless window clamping). The turn's
    decisions read it through ``agent.compaction.turn.admission.decision_session``, which also syncs
    the agent's ``compression.enabled``."""
    from agent.context_engine.contract import ContextEngine
    from agent.compaction.session import CompactionSession
    engine = agent.context_compressor
    if isinstance(engine, ContextEngine):
        return engine.compaction_session
    return CompactionSession(engine_policy(engine))


def reset_engine_compaction_session(engine: Any) -> None:
    """Session boundary: clear the engine's ``compaction_session`` (no-op outside the contract)."""
    from agent.context_engine.contract import ContextEngine
    if isinstance(engine, ContextEngine):
        engine.reset_compaction_session()


# Carry automation at a compression boundary without opening worker storage.


def carry_compression_automation(agent, old_session_id):
    # In-process state, not a sidecar: the bot-to-bot chain moves on every store (#137027).
    from agent.prompt_cache_lifecycle.miss import follow_session_rotation
    from agent.bot_chain import carry_chain
    carry_chain(old_session_id, agent.session_id)
    from agent.prompt_cache_lifecycle import carry_missed_route
    carry_missed_route(old_session_id, agent.session_id)  # a keep-alive miss ends warming for the conversation
    from agent.prompt_cache_lifecycle.tier import carry_cache_tier
    carry_cache_tier(old_session_id, agent.session_id)  # and a 5m -> 1h upgrade stays
    follow_session_rotation(agent, old_session_id)  # and the chat's miss history, for an agent rebuilt at once
    from agent.runtime_session_store import RuntimeSessionStore
    if isinstance(agent._session_db, RuntimeSessionStore):
        # The owner moved these exact sidecars atomically with child publication.
        return
    from agent.compaction.conversation_compression import _swallow
    with _swallow('Could not migrate goal on compression: %s'):
        from hermes_cli.goals import migrate_goal_to_session
        migrate_goal_to_session(old_session_id, agent.session_id, reason='compression')
    with _swallow('Could not migrate heartbeat on compression: %s'):
        from hermes_cli.heartbeat import migrate_heartbeat_to_session
        migrate_heartbeat_to_session(old_session_id, agent.session_id)
    with _swallow('Could not migrate loop on compression: %s'):
        from hermes_cli.loops import migrate_loop_to_session
        migrate_loop_to_session(old_session_id, agent.session_id, reason='compression')


# Host-side ``AIAgent._compress_context`` wrapper: publishes the commit fence ``hard_interrupt()``
# reads, runs the compressor on a snapshot under the progress timeout, mirrors
# ``_DB_PERSISTED_MARKER`` stamps back onto the live lists and rebinds the session context. Extracted
# from ``run_agent.py``; every method resolves through ``AIAgent``'s MRO unchanged.


class _CommitFenceRegistration:
    """One ``_compress_context`` attempt's entry on the agent's commit-fence stack.

    The fence slot is a stack, not a save/restore cell: overlapping attempts register in
    order but may complete in any order, so each attempt removes only its own entry and the
    published slot always tracks the newest *live* attempt. The stall-fallback retry swaps
    ``fence`` in place so the slot update stays tied to the owning registration.
    """

    __slots__ = ("fence",)

    def __init__(self, fence) -> None:
        self.fence = fence


def _timeout_fallback_prompt(agent, system_message: str) -> str:
    """Cached prompt, else a fresh build, else the raw ``system_message`` (never raises).
    Resolved lazily by the timeout wrapper: an eager rebuild would raise before compress_context runs when
    ``_cached_system_prompt`` is unset and the builder fails."""
    # Only the cached-prompt capability matters here (a CLI agent has no gateway session fields): reusing it
    # keeps the prompt byte-stable when no compression committed.
    if cached := getattr(agent, "_cached_system_prompt", None):
        return cached
    try:
        return agent._build_system_prompt(system_message)
    except Exception:
        logger.debug("compress_context timeout fallback prompt rebuild failed; using raw system_message", exc_info=True)
        return system_message or ""


def _report_compression_timeout(
    agent, *, idle: float, waited: float, since_progress: float, total_ceiling: float, total_exhausted: bool,
    progress_observed: bool, persist_activity: bool = True,
) -> None:
    """Host-side timeout bookkeeping: log, activity stamp, cooldown ladder, user warning."""
    from agent.session_activity import ActivityProvenance
    from agent.compaction.persistence.locks import mark_context_compression_timed_out
    mark_context_compression_timed_out(agent)
    if total_exhausted:
        logger.warning(
            "Context compression reached its total ceiling after %.1fs (progress observed=%s); continuing without compression",
            waited, progress_observed,
        )
    else:
        logger.warning(
            "Context compression made no progress for %.1fs (total wait %.1fs, ceiling %.1fs); continuing without compression",
            since_progress, waited, total_ceiling,
        )
    from agent.compaction.protocols import ActivitySink, WarningSink
    if isinstance(agent, ActivitySink):
        try:
            agent._touch_activity(
                "context compression timed out", provenance=ActivityProvenance.AGENT_COMPRESSION_TIMEOUT,
                **({} if persist_activity else {"persist": False}),
            )
        except Exception:
            logger.debug("compress_context timeout activity touch failed", exc_info=True)
    # Same timeout cooldown ladder as summary-LLM timeouts: avoid re-burning the full idle budget every turn.
    # A single optional capability: an engine that publishes only this method keeps the ladder.
    record = getattr(getattr(agent, "context_compressor", None), "record_timeout_failure", None)
    if callable(record):
        try:
            if total_exhausted:
                record("host compress_context total ceiling exhausted", failure_kind="ceiling_exhausted")
            else:
                record("host compress_context timeout (no summary progress)", failure_kind="stalled")
        except Exception:
            logger.debug("failed to record compress_context timeout cooldown", exc_info=True)
    if not isinstance(agent, WarningSink):
        return
    if total_exhausted:
        progress = " after summary output was observed" if progress_observed else ""
        agent._emit_warning(
            "⚠ Context compression reached its total ceiling "
            f"after {waited:.1f}s{progress}. No messages were "
            "dropped — continuing without compression. Run /compress to retry or /new for a clean session."
        )
    else:
        agent._emit_warning(
            f"⚠ Context compression timed out after {idle:.1f}s with no output from the summary "
            "model. No messages were dropped — continuing without compression. Run /compress to retry, /new "
            "for a clean session, or check auxiliary.compression."
        )


def _warn_commit_overrun(agent, waited: float, ceiling: float) -> None:
    """Commit-phase ceiling breach: the SessionDB mutation must complete, so only surface it."""
    from agent.compaction.protocols import WarningSink
    if isinstance(agent, WarningSink):
        agent._emit_warning(
            f"⚠ Context compression commit is taking unusually long ({waited:.0f}s, ceiling {ceiling:.0f}s). "
            "Waiting for it to finish safely — if this persists, check SessionDB health (disk / lock contention)."
        )


def _sync_persisted_markers(target_messages, source_messages) -> None:
    """Mirror ``_DB_PERSISTED_MARKER`` stamps from the worker's snapshot onto a live list.
    Matched by scoped identity; timestamp-less repeated content is ambiguous, so every scoped match is
    stamped. Imported UNCONDITIONALLY: a silent fallback literal would split the stamping key from the flush's
    and resurrect the duplicate-row bug."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.compaction.transcript_anchors import _stamp_scoped_twins
    if not isinstance(target_messages, list) or not isinstance(source_messages, list):
        return
    for source_message in source_messages:
        if isinstance(source_message, dict) and source_message.get(_DB_PERSISTED_MARKER):
            _stamp_scoped_twins(target_messages, source_message)


def _run_under_progress_timeout(
    agent, run, messages, system_message, *, active_fence, registration, fence_registration_lock,
    idle_timeout, total_ceiling, approx_tokens=None, persist_activity: bool = True, hard_deadline=None,
):
    """Run ``run(fence, target_messages=snapshot)`` on the pool under the progress-aware timeout.
    The pooled worker must NEVER share the caller's live transcript — a late engine after a host timeout could
    rewrite it. It deep-snapshots on the worker and publishes only via an ADMITTED commit; a no-op/abort
    returns the snapshot unchanged, so the ORIGINAL list is handed back to keep identity semantics."""
    from agent.compaction.conversation_compression import (
        CompressionCommitFence, request_exceeds_model_window, run_compress_context_with_progress_timeout,
    )

    def _snapshot_worker(fence=None, *, same_turn_fallback_recovery=False):
        # #76354 review F3: the pooled worker must NEVER share the caller's live transcript. Plugin/legacy
        # context engines are allowed to mutate their input list in place; after a host timeout the worker
        # stays alive, so a shared list would let a late engine rewrite the live conversation (roles,
        # ordering, persisted content) behind the caller's back. Deep-snapshot here, on the worker thread,
        # so the caller's list object is never touched by pooled code. Results are published to
        # caller-visible state only via the returned value of an ADMITTED commit (the host discards results
        # on timeout/cancel); durable SessionDB mutation is already gated behind the commit fence inside
        # compress_context.
        from agent.turn_identity_projection import WorkerSnapshot

        snapshot = WorkerSnapshot(copy.deepcopy(messages))
        result_msgs, result_prompt = run(
            fence, target_messages=snapshot, same_turn_fallback_recovery=same_turn_fallback_recovery
        )
        if result_msgs is not snapshot:
            return result_msgs, result_prompt
        # Rows are written only inside an admitted commit, which the host waits for: a rotation that aborted
        # after flushing the parent leaves their identity on the snapshot, and the live list must not write them again.
        from agent.transcript_repair import carry_flushed_identity
        carry_flushed_identity(messages, snapshot)
        return messages, result_prompt

    # The stall-fallback retry is the same recovery attempt as the stalled primary, but the cancelled primary
    # worker records its stall_interrupted cooldown while unwinding — racing the retry's automatic gate
    # (#112387). The retry therefore bypasses ONLY the summary-failure cooldown (never clears it; the
    # structural breakers stay in force), exactly like provider-proven overflow recovery.
    _same_turn_fallback_worker = functools.partial(_snapshot_worker, same_turn_fallback_recovery=True)

    timeout_cause = {"total_exhausted": False, "progress_observed": False}

    def _on_timeout_cause(total_exhausted, progress_observed):
        timeout_cause.update(total_exhausted=total_exhausted, progress_observed=progress_observed)

    def _on_timeout(idle, waited, since_progress):
        _report_compression_timeout(
            agent, idle=idle, waited=waited, since_progress=since_progress, total_ceiling=total_ceiling,
            persist_activity=persist_activity, **timeout_cause,
        )

    def _publish_new_fence():
        # The stall-fallback retry needs a fence the aborted attempt cannot veto; publish
        # it on the slot hard_interrupt() reads, but only while this attempt still owns the
        # top registration. A later attempt's live fence must not be clobbered.
        retry_fence = CompressionCommitFence()
        with fence_registration_lock:
            registration.fence = retry_fence
            stack = vars(agent).get("_compression_commit_fence_stack") or ()
            if stack and stack[-1] is registration:
                agent._active_compression_commit_fence = retry_fence
        return retry_fence

    return run_compress_context_with_progress_timeout(
        worker=_snapshot_worker, messages=messages,
        system_prompt_fallback=lambda: _timeout_fallback_prompt(agent, system_message),
        idle_timeout_seconds=idle_timeout, total_ceiling_seconds=total_ceiling, on_timeout=_on_timeout,
        on_timeout_cause=_on_timeout_cause,
        on_commit_overrun=lambda waited, ceiling: _warn_commit_overrun(agent, waited, ceiling), fence=active_fence,
        telemetry_agent=agent, new_fence=_publish_new_fence, fallback_worker=_same_turn_fallback_worker,
        request_exceeds_window=request_exceeds_model_window(agent, approx_tokens) is True,
        hard_deadline_monotonic=hard_deadline,
    )


def _mirror_result_onto_live_lists(agent, result, messages, *, direct_path: bool) -> None:
    """Mirror persisted-marker stamps from the result list onto the live list(s)."""
    if not (isinstance(result, tuple) and result and isinstance(result[0], list)):
        return
    result_messages = result[0]
    # Direct-path callers bypass the snapshot worker but still need the post-publish mirror.
    if direct_path or result_messages is not messages:
        _sync_persisted_markers(messages, result_messages)
    session_messages = vars(agent).get("_session_messages")
    if isinstance(session_messages, list) and session_messages is not messages:
        # Durable-parent adoption can leave `_session_messages` on the pre-adoption list.
        _sync_persisted_markers(session_messages, result_messages)
    if result_messages is not messages:
        # The token-estimate memo pins message strings; bodies the summary replaced can never hit again,
        # and close() only sees the compressed history.
        from agent.model_metadata_token_memo import forget_message_token_memo
        with contextlib.suppress(Exception):
            forget_message_token_memo(messages, keep=result_messages, owner=agent, retire=False)


def _rebind_caller_session_context(agent) -> None:
    """Propagate a rotated session id to the CALLER's thread/ContextVar (idempotent otherwise).
    The worker thread rotated hermes_logging's thread-local id; post-compression tools must resolve
    HERMES_SESSION_ID to the child id."""
    with contextlib.suppress(Exception):
        from hermes_logging import set_session_context
        set_session_context(agent.session_id)
    try:
        from gateway.session_context import set_current_session_id
        if agent.session_id:
            set_current_session_id(agent.session_id)
    except Exception:
        logger.debug("post-compression session ContextVar rebind failed", exc_info=True)


class CompressionFacadeMixin:
    """``_compress_context`` and ``compaction_session`` (see the section comment above)."""

    if TYPE_CHECKING:
        # AIAgent owns it (run_agent.py); declared so the folded methods type-check on the mixin.
        def _conversation_root_id(self) -> str | None: ...

    @property
    def compaction_session(self):
        """The ``CompactionSession`` deciding automatic compaction for this agent's context engine,
        synced to the engine's current window and the agent's ``compression.enabled``."""
        from agent.compaction.turn.admission import decision_session
        return decision_session(self)

    def _compress_context(
        self, messages: list, system_message: str, *, approx_tokens: int | None = None, task_id: str = "default",
        focus_topic: str | None = None, force: bool = False, bypass_cooldown: bool = False,
        defer_context_engine_notification: bool = False, commit_fence=None, verbatim_tail: list | None = None,
        trigger: str | None = None, snapshot_is_current=None, overflow_reason: str | None = None,
    ) -> tuple:
        """Forwarder — see ``agent.compaction.conversation_compression.compress_context``.
        ``force=True`` (manual /compress) bypasses the summary-failure cooldown; ``bypass_cooldown=True``
        (provider-proven overflow recovery) runs one real attempt while the cooldown stays armed.

        ``force=True`` is passed by the manual ``/compress`` slash command so users can bypass the
        summary-failure cooldown after an auto-compress abort. Auto-compress callers use the default
        ``force=False``. See #100661.
        """
        # Per-attempt timeout signal for turn-start preflight and in-loop consumers: a stalled
        # compression must not be mistaken for a structural no-op. Thread-local + per-agent lock.
        # A stalled compression must not be mistaken for a structural no-op and followed by the oversized
        # provider request it was meant to prevent. The typed helper upgrades the simple attribute to
        # thread-local state guarded by a per-agent lock so overlapping automatic/manual entrypoints cannot
        # clobber each other's outcome (#98741).
        from agent.session_activity import compaction_persists_session_activity
        from agent.compaction.conversation_compression import (
            CompressionCommitFence, compress_context, reset_context_compression_timeout_outcome,
            resolve_context_compression_timeouts,
        )
        from agent.compaction.persistence.locks import resolve_context_compression_hard_ceiling
        reset_context_compression_timeout_outcome(self)
        # The opt-in hard cap counts from the request, so lease waits and preparation spend it too.
        hard_ceiling = resolve_context_compression_hard_ceiling() if commit_fence is None else 0.0
        hard_deadline = time.monotonic() + hard_ceiling if hard_ceiling > 0 else None
        from agent.portal_tags import (
            get_affinity_scope, get_conversation_context, reset_affinity_scope, reset_conversation_context,
            set_affinity_scope, set_conversation_context,
        )
        from agent.prompt_cache_scope import declared_conversation_scope_safe
        # Out-of-turn compaction (/compact, gateway /compress, partial head compression) runs outside
        # run_conversation's ambient scope; publish the root as a fallback so the summarizer's call carries
        # the conversation tag. No-op for in-turn callers. Same for the ROUTING scope when declared.
        token = None
        if get_conversation_context() is None:
            root = self._conversation_root_id()
            if root:
                token = set_conversation_context(root)
        # Initialized alongside `token`: the turn-lease timeout/interrupt early returns leave the try block
        # before set_affinity_scope() runs, and the finally reads this name unconditionally
        # (UnboundLocalError otherwise — the 4 red cross-process lease tests on PR #97158).
        affinity_token = None
        if get_affinity_scope() is None:
            declared = declared_conversation_scope_safe(self)
            if declared:
                affinity_token = set_affinity_scope(declared)
        # Every compression has a fence; hard_interrupt() uses this exact instance to serialize cancel
        # admission against begin_commit(). Publication is serialized so overlapping automatic/manual
        # entrypoints cannot replace the fence of the attempt currently committing.
        active_fence = commit_fence or CompressionCommitFence()
        fence_registration_lock = vars(self).setdefault("_compression_commit_fence_lock", threading.RLock())
        registration = _CommitFenceRegistration(active_fence)
        from agent.message_metadata import data_use_requirement
        from tools.connectors.data_use import bind_session_data_use
        try:
            with fence_registration_lock:
                fence_stack = vars(self).setdefault("_compression_commit_fence_stack", [])
                fence_stack.append(registration)
                self._active_compression_commit_fence = active_fence

            def _run(fence=None, target_messages=None, same_turn_fallback_recovery=False):
                target = target_messages if target_messages is not None else messages
                # Out-of-turn compaction (/compress, gateway hygiene) has no turn floor; its summary call needs one.
                with bind_session_data_use(data_use_requirement(target)):
                    return compress_context(
                        self, target, system_message,
                        approx_tokens=approx_tokens, task_id=task_id, focus_topic=focus_topic, force=force,
                        bypass_cooldown=bypass_cooldown or same_turn_fallback_recovery,
                        defer_context_engine_notification=(defer_context_engine_notification), commit_fence=fence,
                        verbatim_tail=verbatim_tail, trigger=trigger, snapshot_is_current=snapshot_is_current,
                        overflow_reason=overflow_reason,
                    )

            # Callers that already own a progress-aware wait (gateway session
            # hygiene) pass commit_fence and must not be double-wrapped.
            direct_path = commit_fence is not None
            if not direct_path:
                idle_timeout, total_ceiling = resolve_context_compression_timeouts()
                if idle_timeout <= 0 and hard_deadline is not None:
                    # Keep the explicit hard ceiling active even when the idle watchdog is disabled,
                    # without introducing a shorter idle timeout than the hard ceiling itself.
                    idle_timeout = hard_ceiling
                    total_ceiling = hard_ceiling
                direct_path = idle_timeout <= 0 and hard_deadline is None
            if direct_path:
                result = _run(active_fence)
            else:
                result = _run_under_progress_timeout(
                    self, _run, messages, system_message,
                    active_fence=active_fence, registration=registration,
                    fence_registration_lock=fence_registration_lock,
                    idle_timeout=idle_timeout, total_ceiling=total_ceiling, approx_tokens=approx_tokens,
                    persist_activity=compaction_persists_session_activity(self, trigger),
                    hard_deadline=hard_deadline,
                )
            _mirror_result_onto_live_lists(self, result, messages, direct_path=direct_path)
            _rebind_caller_session_context(self)
            return result
        finally:
            # Remove only THIS attempt's registration. Completion order is not registration
            # order: restoring a saved "previous" fence would resurrect a dead fence over a
            # live newer attempt (and popping the slot outright would delete that attempt's
            # fence mid-run). The slot always tracks the newest live registration.
            with fence_registration_lock:
                # Re-read rather than reuse the try-block local: an early exception before
                # the append would otherwise raise NameError here and mask the real failure.
                fence_stack = vars(self).get("_compression_commit_fence_stack") or []
                for idx in range(len(fence_stack) - 1, -1, -1):
                    if fence_stack[idx] is registration:
                        del fence_stack[idx]
                        break
                if fence_stack:
                    self._active_compression_commit_fence = fence_stack[-1].fence
                else:
                    vars(self).pop("_active_compression_commit_fence", None)
            # Restore whatever the caller had, so a compaction never leaks its tag into the surrounding scope.
            if token is not None:
                reset_conversation_context(token)
            if affinity_token is not None:
                reset_affinity_scope(affinity_token)


# Concrete worker compression APIs; scope and receipts stay in RuntimeSessionStore.


def _handoff_rows(messages):
    """Project live compaction dicts onto the owner's closed handoff fields.

    Proactive prune hands over the live list, whose dicts carry worker-local
    bookkeeping (``_db_persisted``, a tool row's wire ``name``, risk tags)
    that SessionDB's insert simply never reads. The owner's boundary stays closed; sending those keys
    would fail the receipt and leave the journal stuck pending, refusing every later write.
    """
    from persistence.workers.vocabulary import HANDOFF_MESSAGE_FIELDS
    return [{k: v for k, v in m.items() if k in HANDOFF_MESSAGE_FIELDS} if isinstance(m, dict) else m
            for m in messages]


# What the owner's held-row compare (held_row_mismatches) reads from a row that carries its stored
# digest: the row is addressed by _row_id or message_uid and compared by the digest alone.
_CAS_DIGEST_FIELDS = ('role', '_row_id', 'message_uid', '_db_persisted', '_db_row_snapshot')


def _held_cas_row(message):
    """One held row for ``held_for_cas``. A row with a stored-row digest travels as its identity and
    digest only, since the owner compares nothing else for it; sending its body too doubled a
    prune's receipt and could push it past the journal cap (#150588). A persisted row without a
    digest keeps its handoff body, which is what the owner compares then. Unpersisted rows are
    dropped by the caller: the owner skips them."""
    from persistence.workers.vocabulary import HANDOFF_MESSAGE_FIELDS
    if isinstance(message.get('_db_row_snapshot'), str):
        return {k: message[k] for k in _CAS_DIGEST_FIELDS if k in message}
    return {k: v for k, v in message.items() if k in HANDOFF_MESSAGE_FIELDS or k == '_db_persisted'}


class RuntimeSessionCompressionMixin:
    # The worker's local context version (the prompt-cache clock's compaction witness), bumped per archive.
    context_rewrites: int = 0

    if TYPE_CHECKING:
        # RuntimeSessionStore owns the transport, journal lock and receipt operations.
        compression_breaker: bool
        compaction_prompt: bool
        rpc: Callable[..., dict]
        scope: dict[str, Any]
        journal: dict[str, Any]
        lock: RLock

        def _session(self, session_id): ...
        def _apply(self, operation, payload) -> dict: ...
        def update_system_prompt(self, session_id, system_prompt): ...
        def owner_takes_compression_count(self) -> bool: ...

    def _append_compression_messages(self, session_id, messages, compression_lock_holder,
                                     turn_lease_holder, turn_lease_ttl_seconds):
        self._session(session_id)
        result = self._apply('compression.append', dict(messages=messages,
            compression_lock_holder=compression_lock_holder, turn_lease_holder=turn_lease_holder,
            turn_lease_ttl_seconds=turn_lease_ttl_seconds))
        from agent.runtime_session_store import apply_row_annotations
        apply_row_annotations(messages, result['annotations'])
        return result['count']

    def get_session(self, session_id):
        if session_id != self.scope['session_id']:
            from agent.runtime_session_store import WorkerPersistenceError
            ids = self._apply('compression.lineage', {'target': self.scope['session_id']})['readable_ids']
            if session_id not in ids:
                raise WorkerPersistenceError('permission_denied')
        return self._apply('compression.context', {'target': session_id})['session']

    def get_compression_lineage(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['lineage']

    def get_conversation_root(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['root']

    def get_tool_rotation_root(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['tool_root']

    def get_compression_tip(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['tip']

    def resolve_resume_session_id(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})['resume']

    def declared_scope_identity(self, session_id):
        return tuple(self._apply('compression.lineage', {'target': session_id})['identity'])

    def is_explicit_fork_child(self, session_id):
        return self.declared_scope_identity(session_id)[0]

    def latest_conversation_boundary(self, session_key, source):
        return self._apply('compression.boundary', {'session_key': session_key, 'source': source})['value']

    def get_messages_as_conversation(self, session_id, include_ancestors=False, include_inactive=False,
                                     repair_alternation=False, include_row_ids=False, include_compacted=False):
        return self._apply('compression.history', dict(target=session_id, include_ancestors=include_ancestors,
            include_inactive=include_inactive, repair_alternation=repair_alternation,
            include_row_ids=include_row_ids, include_compacted=include_compacted))['messages']

    def get_active_message_watermark(self, session_id):
        self._session(session_id)
        return self._apply('compression.watermark', {})['value']

    def owner_takes_compaction_prompt(self):
        """Whether the owner serving now advertised ``system_prompt`` in ``compression.archive``. A successor
        that reattached to a detached worker was never asked, so it counts as one that did not."""
        return self.compaction_prompt and getattr(self.rpc, 'successor_epoch', None) in (None, self.scope.get('epoch'))

    def _store_prompt_after_commit(self, session_id, system_prompt):
        """An older owner's second write. The transcript is already durable, so a failure here must not
        reach the caller as an aborted compaction; the store still keeps its own failure and journal."""
        try:
            self.update_system_prompt(session_id, system_prompt)
        except Exception:  # health: allow BLE001 -- the compaction itself committed
            _runtime_session_logger.warning('Compaction of %s committed but its system prompt was not stored', session_id, exc_info=True)

    def archive_and_compact(self, session_id, compacted_messages, model_config_patch=None,
                            watermark=None, lock_holder=None, tail_count=0, carried_messages=None,
                            covered_ids=None, unresolved_held=None, held_for_cas=None, system_prompt=None):
        self._session(session_id)
        # A carried message names an exact durable original (its _row_id) to rewind rather than
        # archive (#118900); the owner resolves identities against its own store. Held-row
        # coverage travels the same way: the owner proves it inside the commit transaction.
        carried = [dict(m) for m in carried_messages or [] if isinstance(m, dict)]
        unresolved = None if unresolved_held is None else [dict(m) for m in unresolved_held if isinstance(m, dict)]
        # The lease-less staleness fence (#124102): the owner re-verifies the caller's held rows
        # inside its commit transaction. The projection keeps the closed handoff fields plus the
        # persistence marker the CAS compare reads; anything else stays worker-local.
        cas = None if held_for_cas is None else [
            _held_cas_row(m) for m in held_for_cas if isinstance(m, dict) and m.get('_db_persisted')]
        payload = dict(messages=_handoff_rows(compacted_messages),
            model_config_patch=model_config_patch, watermark=watermark, lock_holder=lock_holder,
            tail_count=tail_count, carried_messages=carried, covered_ids=covered_ids,
            unresolved_held=unresolved, held_for_cas=cas)
        with self.lock:  # no adoption between reading the capability and journaling the entry it allows
            atomic = system_prompt is not None and self.owner_takes_compaction_prompt()
            if atomic:
                payload['system_prompt'] = system_prompt
            result = self._apply('compression.archive', payload)
            if system_prompt is not None and not atomic:
                self._store_prompt_after_commit(session_id, system_prompt)
        from agent.compaction.persistence.store import post_commit_annotations
        from agent.runtime_session_store import apply_row_annotations
        with post_commit_annotations():
            apply_row_annotations(compacted_messages, result['annotations'])
        # The worker's local context version (the prompt-cache clock's compaction witness): every
        # in-place rewrite archives through here, a prune included.
        self.context_rewrites += 1
        return result['value']

    def publish_compression_child(self, *, parent_session_id, child_session_id, source, messages,
            model=None, model_config=None, system_prompt=None, cwd=None, profile_name=None,
            compression_lock_holder=None, require_compression_lease=True, require_lease_refresh=False,
            lease_ttl_seconds=300.0, watermark=None, watermark_ceiling=None,
            excluded_tail_ids=None, excluded_tail_uids=None):
        self._session(parent_session_id)
        result = self._apply('compression.publish', dict(child_session_id=child_session_id, source=source,
            messages=_handoff_rows(messages), model=model, model_config=model_config, system_prompt=system_prompt,
            cwd=cwd, profile_name=profile_name, compression_lock_holder=compression_lock_holder,
            require_compression_lease=require_compression_lease, require_lease_refresh=require_lease_refresh,
            lease_ttl_seconds=lease_ttl_seconds, watermark=watermark, watermark_ceiling=watermark_ceiling,
            **({'excluded_tail_ids': list(excluded_tail_ids)} if excluded_tail_ids is not None else {}),
            **({'excluded_tail_uids': list(excluded_tail_uids)} if excluded_tail_uids is not None else {})))
        from agent.runtime_session_store import apply_row_annotations
        apply_row_annotations(messages, result['annotations'])

    def _compression_receipt_journal(self, candidate, result):
        assignment = result.get('worker_assignment')
        if assignment:
            from agent.runtime_session_store import WorkerPersistenceError
            if assignment['parent'] != self.scope['session_id']:
                raise WorkerPersistenceError('outbox_scope_mismatch')
            candidate = dict(candidate, scope=dict(self.scope, session_id=assignment['session_id']))
        return candidate

    def try_acquire_compression_lock(self, session_id, holder, ttl_seconds=300.0):
        self._session(session_id)
        return self._apply('compression.lock.acquire', {'holder': holder, 'ttl_seconds': ttl_seconds})['value']

    def refresh_compression_lock(self, session_id, holder, ttl_seconds=300.0):
        self._session(session_id)
        return self._apply('compression.lock.renew', {'holder': holder, 'ttl_seconds': ttl_seconds})['value']

    def reopen_orphaned_compression_session(self, session_id):
        self._session(session_id)
        return self._apply('compression.reopen', {})['value']

    def release_compression_lock(self, session_id, holder):
        self._apply('compression.cleanup', {'target': session_id, 'holder': holder})

    def get_compression_lock_holder(self, session_id):
        self._session(session_id)
        return self._apply('compression.lock.holder', {})['value']

    def record_compression_failure_cooldown(self, session_id, cooldown_until, error=None):
        self._session(session_id)
        self._apply('compression.cooldown.record', {'cooldown_until': cooldown_until, 'error': error})

    def restore_compression_failure_cooldown_row(self, session_id, snapshot):
        self._session(session_id)
        self._apply('compression.cooldown.restore', {'snapshot': snapshot})

    def clear_compression_failure_cooldown(self, session_id):
        self._session(session_id)
        self._apply('compression.cooldown.clear', {})

    def set_compression_fallback_streak(self, session_id, streak):
        self._session(session_id)
        self._apply('compression.fallback', {'value': max(0, int(streak))})

    def owner_takes_compression_breaker(self):
        return self.compression_breaker and getattr(self.rpc, 'successor_epoch', None) in (None, self.scope.get('epoch'))

    def _breaker_receipt(self, session_id, action, **payload):
        from agent.runtime_session_store import WorkerRPCRefused
        with self.lock:
            self._session(session_id)
            # An unsupported verb in the retry journal would block even execution.finish.
            if not self.owner_takes_compression_breaker():
                raise WorkerRPCRefused('compression_breaker_unsupported')
            return self._apply('compression.breaker.' + action, payload)['value']

    def get_compression_breaker_state(self, session_id):
        return self._breaker_receipt(session_id, 'get')

    def set_compression_breaker_state(self, session_id, *, ineffective_count, fallback_streak, recovery_at,
                                      expected_probe_token):
        return self._breaker_receipt(session_id, 'set', ineffective_count=ineffective_count,
            fallback_streak=fallback_streak, recovery_at=recovery_at, expected_probe_token=expected_probe_token)

    def claim_compression_recovery_probe(self, session_id, *, now, recovery_seconds, bypass_deadline=False, preview=False):
        return self._breaker_receipt(session_id, 'claim', now=now, recovery_seconds=recovery_seconds,
                                     bypass_deadline=bypass_deadline, preview=preview)

    def validate_compression_recovery_probe(self, session_id, *, probe_token, now):
        return self._breaker_receipt(session_id, 'validate', probe_token=probe_token, now=now)

    def release_compression_recovery_probe(self, session_id, *, probe_token, now):
        return self._breaker_receipt(session_id, 'release', probe_token=probe_token, now=now)

    def set_compression_ineffective_count(self, session_id, count):
        self._session(session_id)
        self._apply('compression.ineffective', {'value': max(0, int(count))})

    def set_compression_count(self, session_id, count):
        self._session(session_id)
        if not self.owner_takes_compression_count():
            # An older owner refuses the verb, and a refused journal entry would block every later write. Refused
            # here instead: nothing left the process, and the compressor keeps the count in memory.
            from agent.runtime_session_store import WorkerRPCRefused
            raise WorkerRPCRefused('compression_count_unsupported')
        self._apply('compression.count', {'value': max(0, int(count))})

    def set_compression_recovery_deadline(self, session_id, deadline):
        self._session(session_id)
        try:
            value = max(0.0, float(deadline or 0.0))
        except (TypeError, ValueError):
            value = 0.0
        self._apply('compression.recovery', {'value': value or None})
