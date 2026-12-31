"""Host-side compaction bridge: the agent's compaction session, the ``_compress_context`` facade and worker compression APIs.

One module that no release or canary shipped, so a process that outlived ``hermes update`` and still
holds older compaction modules never gets a stale copy of it through an old path's shim. Importing it
loads only the standard library (``AIAgent`` and ``RuntimeSessionStore`` take their mixins from here at
start): every first-party dependency is imported inside the method that uses it. ``compress_call`` holds the
mechanics of one ``_compress_context`` call; the names it took from here still resolve here.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable
    from threading import RLock

    from agent.compaction.policy import CompactionPolicy
    from agent.compaction.session import CompactionSession

_IN_COMPRESS_CALL = frozenset({
    "_CommitFenceRegistration", "_mirror_result_onto_live_lists", "_rebind_caller_session_context",
    "_run_under_progress_timeout", "_sync_persisted_markers", "_warn_commit_overrun",
})


def __getattr__(name: str) -> Any:
    if name not in _IN_COMPRESS_CALL:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from agent.compaction.turn import compress_call

    return vars(compress_call)[name]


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
    from agent.compaction.persistence.locks import mark_context_compression_timed_out
    from agent.compaction.protocols import ActivitySink, WarningSink
    from agent.session_activity import ActivityProvenance

    mark_context_compression_timed_out(agent)
    if total_exhausted:
        logger.warning(
            "Context compression reached its total ceiling after %.1fs (progress observed=%s); continuing without compression",
            waited, progress_observed,
        )
        failure, kind = "host compress_context total ceiling exhausted", "ceiling_exhausted"
        notice = (
            f"⚠ Context compression reached its total ceiling after {waited:.1f}s"
            f"{' after summary output was observed' if progress_observed else ''}. No messages were "
            "dropped — continuing without compression. Run /compress to retry or /new for a clean session."
        )
    else:
        logger.warning(
            "Context compression made no progress for %.1fs (total wait %.1fs, ceiling %.1fs); continuing without compression",
            since_progress, waited, total_ceiling,
        )
        failure, kind = "host compress_context timeout (no summary progress)", "stalled"
        notice = (
            f"⚠ Context compression timed out after {idle:.1f}s with no output from the summary "
            "model. No messages were dropped — continuing without compression. Run /compress to retry, /new "
            "for a clean session, or check auxiliary.compression."
        )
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
    # The cancelled worker may still be unwinding (it is never joined on an idle stall), so its pre-attempt
    # rollback can land after this record; the attempt-ownership owner keeps the record through that rollback.
    compressor = getattr(agent, "context_compressor", None)
    if callable(getattr(compressor, "record_timeout_failure", None)):
        from agent.compaction.attempt import _record_host_timeout_failure
        try:
            _record_host_timeout_failure(compressor, failure, kind)
        except Exception:
            logger.debug("failed to record compress_context timeout cooldown", exc_info=True)
    if isinstance(agent, WarningSink):
        agent._emit_warning(notice)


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
        ``force=True`` (manual /compress) bypasses the summary-failure cooldown (#100661); ``bypass_cooldown=True``
        (provider-proven overflow recovery) runs one real attempt while the cooldown stays armed. A caller that
        already owns a progress-aware wait (gateway session hygiene) passes ``commit_fence`` and is not wrapped
        in a second one."""
        from agent.compaction.conversation_compression import (
            CompressionCommitFence, compress_context, reset_context_compression_timeout_outcome,
        )
        from agent.compaction.persistence.locks import resolve_context_compression_hard_ceiling
        from agent.compaction.turn.compress_call import (
            _mirror_result_onto_live_lists, _rebind_caller_session_context, _run_under_progress_timeout, ambient_scopes,
            progress_timeouts, published_fence,
        )
        from agent.message_metadata import data_use_requirement
        from agent.session_activity import compaction_persists_session_activity
        from tools.connectors.data_use import bind_session_data_use

        # A stalled compression must not be mistaken for a structural no-op and followed by the oversized provider
        # request it was meant to prevent. Thread-local + per-agent lock, so overlapping automatic/manual
        # entrypoints cannot clobber each other's outcome (#98741).
        reset_context_compression_timeout_outcome(self)
        # The opt-in hard cap counts from the request, so lease waits and preparation spend it too.
        hard_ceiling = resolve_context_compression_hard_ceiling() if commit_fence is None else 0.0
        hard_deadline = time.monotonic() + hard_ceiling if hard_ceiling > 0 else None

        def _run(fence=None, target_messages=None, same_turn_fallback_recovery=False):
            target = target_messages if target_messages is not None else messages
            # Out-of-turn compaction (/compress, gateway hygiene) has no turn floor; its summary call needs one.
            with bind_session_data_use(data_use_requirement(target)):
                return compress_context(
                    self, target, system_message,
                    approx_tokens=approx_tokens, task_id=task_id, focus_topic=focus_topic, force=force,
                    bypass_cooldown=bypass_cooldown or same_turn_fallback_recovery,
                    defer_context_engine_notification=defer_context_engine_notification, commit_fence=fence,
                    verbatim_tail=verbatim_tail, trigger=trigger, snapshot_is_current=snapshot_is_current,
                    overflow_reason=overflow_reason,
                )

        fence = commit_fence or CompressionCommitFence()
        with ambient_scopes(self), published_fence(self, fence) as (registration, lock):
            timeouts = progress_timeouts(hard_ceiling) if commit_fence is None else None
            if timeouts is None:
                result = _run(fence)
            else:
                result = _run_under_progress_timeout(
                    self, _run, messages, system_message, active_fence=fence, registration=registration,
                    fence_registration_lock=lock, idle_timeout=timeouts[0], total_ceiling=timeouts[1],
                    approx_tokens=approx_tokens, persist_activity=compaction_persists_session_activity(self, trigger),
                    hard_deadline=hard_deadline,
                )
            _mirror_result_onto_live_lists(self, result, messages, direct_path=timeouts is None)
            _rebind_caller_session_context(self)
            return result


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
        compaction_prompt: bool
        rpc: Callable[..., dict]
        scope: dict[str, Any]
        journal: dict[str, Any]
        lock: RLock

        def _session(self, session_id): ...
        def _apply(self, operation, payload) -> dict: ...
        def update_system_prompt(self, session_id, system_prompt): ...
        def owner_takes_compression_count(self) -> bool: ...

    def _on_session(self, session_id, operation, **payload):
        """Apply *operation* after checking *session_id* is this worker's own session."""
        self._session(session_id)
        return self._apply(operation, payload)

    def _lineage(self, session_id):
        return self._apply('compression.lineage', {'target': session_id})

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
            ids = self._lineage(self.scope['session_id'])['readable_ids']
            if session_id not in ids:
                raise WorkerPersistenceError('permission_denied')
        return self._apply('compression.context', {'target': session_id})['session']

    def get_compression_lineage(self, session_id):
        return self._lineage(session_id)['lineage']

    def get_conversation_root(self, session_id):
        return self._lineage(session_id)['root']

    def get_tool_rotation_root(self, session_id):
        return self._lineage(session_id)['tool_root']

    def get_compression_tip(self, session_id):
        return self._lineage(session_id)['tip']

    def resolve_resume_session_id(self, session_id):
        return self._lineage(session_id)['resume']

    def declared_scope_identity(self, session_id):
        return tuple(self._lineage(session_id)['identity'])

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
        return self._on_session(session_id, 'compression.watermark')['value']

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
        return self._on_session(session_id, 'compression.lock.acquire', holder=holder, ttl_seconds=ttl_seconds)['value']

    def refresh_compression_lock(self, session_id, holder, ttl_seconds=300.0):
        return self._on_session(session_id, 'compression.lock.renew', holder=holder, ttl_seconds=ttl_seconds)['value']

    def reopen_orphaned_compression_session(self, session_id):
        return self._on_session(session_id, 'compression.reopen')['value']

    def release_compression_lock(self, session_id, holder):
        self._apply('compression.cleanup', {'target': session_id, 'holder': holder})

    def get_compression_lock_holder(self, session_id):
        return self._on_session(session_id, 'compression.lock.holder')['value']

    def record_compression_failure_cooldown(self, session_id, cooldown_until, error=None):
        self._on_session(session_id, 'compression.cooldown.record', cooldown_until=cooldown_until, error=error)

    def restore_compression_failure_cooldown_row(self, session_id, snapshot):
        self._on_session(session_id, 'compression.cooldown.restore', snapshot=snapshot)

    def clear_compression_failure_cooldown(self, session_id):
        self._on_session(session_id, 'compression.cooldown.clear')

    def set_compression_fallback_streak(self, session_id, streak):
        self._on_session(session_id, 'compression.fallback', value=max(0, int(streak)))

    def set_compression_ineffective_count(self, session_id, count):
        self._on_session(session_id, 'compression.ineffective', value=max(0, int(count)))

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
