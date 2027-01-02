"""One ``AIAgent._compress_context`` call: its commit fence and ambient scopes, the pooled worker under the progress
timeout, and carrying the result back onto the caller's lists and context."""

from __future__ import annotations

import contextlib
import copy
import functools
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

logger = logging.getLogger("run_agent")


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


@contextmanager
def published_fence(agent: Any, fence: Any) -> Iterator[tuple[_CommitFenceRegistration, Any]]:
    """Publish *fence* on the slot ``hard_interrupt()`` reads to serialize cancel admission against
    ``begin_commit()``; yields its registration and the lock that guards the stack. On exit only THIS attempt's
    registration goes: completion order is not registration order, so restoring a saved "previous" fence would
    resurrect a dead one over a live newer attempt. The slot always tracks the newest live registration."""
    lock = vars(agent).setdefault("_compression_commit_fence_lock", threading.RLock())
    registration = _CommitFenceRegistration(fence)
    with lock:
        stack = vars(agent).setdefault("_compression_commit_fence_stack", [])
        stack.append(registration)
        agent._active_compression_commit_fence = fence
    try:
        yield registration, lock
    finally:
        with lock:
            stack = vars(agent).get("_compression_commit_fence_stack") or []
            stack[:] = [entry for entry in stack if entry is not registration]
            if stack:
                agent._active_compression_commit_fence = stack[-1].fence
            else:
                vars(agent).pop("_active_compression_commit_fence", None)


@contextmanager
def ambient_scopes(agent: Any) -> Iterator[None]:
    """Out-of-turn compaction (/compact, gateway /compress, partial head compression) runs outside
    run_conversation's ambient scope: publish the conversation root, and the routing scope when declared, so the
    summarizer's call carries them. No-op for in-turn callers; the caller's own scopes are restored on exit."""
    from agent.portal_tags import (
        get_affinity_scope, get_conversation_context, reset_affinity_scope, reset_conversation_context,
        set_affinity_scope, set_conversation_context,
    )
    from agent.prompt_cache_scope import declared_conversation_scope_safe

    with contextlib.ExitStack() as restore:
        if get_conversation_context() is None and (root := agent._conversation_root_id()):
            restore.callback(reset_conversation_context, set_conversation_context(root))
        if get_affinity_scope() is None and (declared := declared_conversation_scope_safe(agent)):
            restore.callback(reset_affinity_scope, set_affinity_scope(declared))
        yield


def progress_timeouts(hard_ceiling: float) -> tuple[float, float] | None:
    """``(idle, total)`` seconds the host waits for a pooled pass; None runs it on the caller's thread. An explicit
    hard ceiling stays active even when the idle watchdog is disabled, without a shorter idle timeout."""
    from agent.compaction.conversation_compression import resolve_context_compression_timeouts

    idle, total = resolve_context_compression_timeouts()
    if idle > 0:
        return idle, total
    return (hard_ceiling, hard_ceiling) if hard_ceiling > 0 else None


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
    from agent.compaction.turn.runtime_bridge import _report_compression_timeout, _timeout_fallback_prompt

    def _snapshot_worker(fence=None, *, same_turn_fallback_recovery=False):
        # Engines may mutate their input list in place (#76354 review F3). Durable writes are gated behind the
        # commit fence inside compress_context; the host discards a result that arrives after its timeout.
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
