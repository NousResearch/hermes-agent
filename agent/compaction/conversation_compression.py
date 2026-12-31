"""Context compression: feasibility probe, warning replay, compress, image fix.

Thread-safety contract for extension points: with ``compression.context_timeout_seconds > 0`` (default) the
whole pass, context engines and memory providers included, runs on a pooled daemon thread. Calls may arrive
on any pooled thread (never rely on thread-affinity/locals); the message list is a private deep snapshot
(in-place mutation is invisible to the live conversation unless the pass commits); state is published ONLY
on an admitted :class:`CompressionCommitFence` commit (work still running after a host timeout is discarded);
one pass per session at a time (durable lock) but sessions run concurrently, so shared engines must be thread-safe.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import contextvars
import copy
import dataclasses
import inspect
import json
import logging
import math
import os
import sys
import time
import uuid
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

from agent.anthropic_thinking_replay import retire_thinking_at_compaction
from agent.auxiliary_client import AuxiliaryExplicitCancellation
from agent.compaction.summary import accepts_keyword_argument
from agent.context_engine import CompactionProgressText, automatic_compaction_status_message, sanitize_memory_context
from agent.context_engine.host import (
    CompactionLifecycle, DeferredEngineNotice, start_engine_attempt,
)
from agent.context_engine.contract import ContextEngine
from agent.compaction.modes.native import _compress_context_via_codex_app_server
from agent.compaction.modes.native import has_new_native_compaction_checkpoint, wrap_compress_with_native_manual
from agent.tool_guardrails import _reset_read_dedup_caches
from agent.turn_identity_projection import compress_keeping_turn, publish_selected_candidate, record_selection
from agent.compaction.persistence.locks import (
    CompressionCommitFence, _CompressionActivityHeartbeat, _CompressionLease, _release_compression_lock,
    _resolve_lock_api, lease_bound, request_exceeds_model_window, resolve_context_compression_timeouts,
)
from agent.compaction.host_defaults import pending_engine_notice
from agent.compaction.protocols import AttemptOwner, CooldownEngine, NoticeSink, PreparedEngine
from agent.compaction.ui.telemetry import CompressionTelemetryMixin
from agent.compaction.attempt import (
    DurableStateMixin, _snapshot_compressor_attempt_state, _COMPRESSOR_ATTEMPT_GENERATION,
    _claim_compressor_attempt, _compressor_attempt_serial_lock, _mark_compressor_working_attempt, _raise_if_stale_attempt,
    _working_attempt_is_current, _install_compression_cancelled_check, _clear_compression_cancelled_check_if_owner,
    _restore_compressor_attempt_state,
)
from agent.compaction._feasibility import (
    _direct_messages_for_pre_compress_memory, check_compression_model_feasibility, lazy_compression_feasibility_check,
    replay_compression_warning,
)
from agent.compaction.transcript_anchors import (
    _is_real_user_message, _replace_message_content, _pruned_skill_reload_notice, _ensure_compressed_has_user_turn,
    _ensure_compressed_keeps_last_assistant_reply,
)
from agent.compaction._scaffolding import (
    _message_text, _strip_stale_todo_snapshot, _strip_stale_todo_snapshot_from_row, _todo_snapshot_is_only_content,
    close_todo_snapshot, strip_stale_todo_snapshot_from_merge_prefix,
)
from agent.compaction.ui.telemetry import (
    _emit_aborted_attempt_telemetry, _emit_blocked_attempt_telemetry, _emit_bypassed_attempt_telemetry,
    _emit_compression_attempt_telemetry, _record_committed_attempt_effect, _snapshot_compression_effect_input,
)
from agent.compaction.ui.display import CompressionOutcome, compression_aborted_warning
from agent.memory_delta import drop_superseded_notes
from agent.memory_provider import PRE_COMPRESS_CHECKPOINT_API_VERSION
from storage_user_copy import error_type_name
from agent.model_metadata import estimate_messages_tokens_rough, estimate_request_tokens_rough
from agent.turn_surface_tools import rebind_turn_tools, request_tools
from agent.prompt_refresh import refresh_if_seeded
from agent.system_prompt import RequestState
from agent.session_activity import ActivityProvenance, compaction_persists_session_activity
from process_identity import holder_namespace_token
from agent.compaction.persistence.store import (
    UNREAD_ROWS_BLOCK, _active_watermark, _capture_authoritative_cooldown_under_lease, _checkpoint_blocked,
    _checkpoint_incapable, _cover_unseen_rows, forget_replaced_usage, held_history_predates_commit, held_watermark,
    release_to_committed_history,
)
# Rolling-update shims: the previous release's modules import these from this hub at call time (e.g. its
# ``runtime_bridge._sync_persisted_markers``), and a process updated in place may hold those modules while
# loading this one. Current callers import them from their owners. Retire with the other update shims.
from agent.compaction.attempt import _COMPRESSOR_COOLDOWN_STATE_FIELDS, _caller_attempt_is_current
from agent.compaction.transcript_anchors import (
    _PRUNED_SKILL_RELOAD_NOTICE_HEADER, _stamp_scoped_twins, conversation_history_after_compression,
)

logger = logging.getLogger(__name__)


@contextlib.contextmanager
def _swallow(message: str, *, exc_info: bool = False):
    """Run a best-effort block; on Exception log ``message`` at DEBUG and continue."""
    try:
        yield
    except Exception as exc:
        logger.debug(message, exc_info=True) if exc_info else logger.debug(message, exc)


# Terminal outcomes from host/hygiene timeout or cooldown writers. Detached heartbeat workers must not clobber these
# (timeout unobservable). Seeing one latches the heartbeat silent so a later UNKNOWN rewrite can't re-arm a zombie.
_TERMINAL_COMPRESSION_PROVENANCES = frozenset(
    {ActivityProvenance.AGENT_COMPRESSION_TIMEOUT, ActivityProvenance.AGENT_COMPRESSION_COOLDOWN}
)

# Split failures are usually transient lease/DB conditions, so use the FIRST
# timeout-ladder rung (60s), not the 600s summary-provider cooldown.
# Cooldown armed when a compaction commit fails (session_split_failed, #97948 symptom B).
_SPLIT_FAILURE_COOLDOWN_SECONDS = 60

COMPACTION_STATUS_MARKER = "Compacting context"
COMPACTION_STATUS = CompactionProgressText(
    f"🗜️ {COMPACTION_STATUS_MARKER} — summarizing earlier conversation so I can continue..."
)
# Heartbeat re-emitted during a long compression so remote transports' idle-turn watchdogs (#98371) see progress.
COMPACTION_HEARTBEAT_STATUS = CompactionProgressText(
    f"🗜️ {COMPACTION_STATUS_MARKER} — still summarizing earlier conversation so I can continue..."
)

COMPACTION_DONE_STATUS = "✓ Context compaction complete — continuing turn..."


def _strip_marker_for_comparison(msgs: Any) -> Any:
    """Copy ``msgs`` with the ``_db_persisted`` marker removed for no-op comparison.
    Live dicts carry the marker while ``compress()`` output is swept, so a raw ``==`` would misclassify an
    identical no-op copy as progress. Non-list inputs and non-dict entries pass through unchanged."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    if not isinstance(msgs, list):
        return msgs
    return [{k: v for k, v in m.items() if k != _DB_PERSISTED_MARKER} if isinstance(m, dict) else m for m in msgs]


def _builtin_compressor(compressor: Any) -> Any:
    """``compressor`` when it is the built-in ``ContextCompressor`` (whose attempt verdict fields are declared), else None."""
    from agent.compaction.context_compressor import ContextCompressor
    return compressor if isinstance(compressor, ContextCompressor) else None


def _restore_compression_count(compressor: Any, snapshot: dict) -> None:
    """Undo compress()'s count of an attempt whose session commit failed, so a later durable write (the next
    commit, or a rebind) does not store a compaction that never happened."""
    builtin = _builtin_compressor(compressor)
    if builtin is not None and isinstance(snapshot.get("compression_count"), int):
        builtin.compression_count = snapshot["compression_count"]


def _persist_compression_count(compressor: Any, *, committed: bool = True) -> None:
    """Store the built-in compressor's committed-compaction count on its bound row, so a resumed or rebuilt
    agent restores it instead of counting from 0 (#146153). Nothing is stored for an attempt whose session
    commit failed; other engines keep their own counters."""
    builtin = _builtin_compressor(compressor)
    if committed and builtin is not None:
        builtin.record_committed_compaction_count()


def _last_summary_error(compressor: Any) -> Optional[str]:
    """The built-in compressor's last summary failure; other engines report none."""
    builtin = _builtin_compressor(compressor)
    return builtin._last_summary_error if builtin is not None else None


def _hard_cancel_event(agent: Any) -> Optional[threading.Event]:
    """The agent's hard-stop event, or None when it has none (an agent built without init)."""
    event = agent._hard_interrupt_requested
    return event if isinstance(event, threading.Event) else None


def _emit_compaction_done(agent: Any) -> None:
    """Emit the structured terminal edge for a started compaction."""
    status_callback = agent.status_callback if isinstance(agent, NoticeSink) else None
    if not status_callback:
        return
    with _swallow('status_callback error in compaction completion', exc_info=True):
        status_callback("compacted", COMPACTION_DONE_STATUS)


# Every ROUTINE compression status line lives here: suppressed on chat platforms
# by _TELEGRAM_NOISY_STATUS_RE (gateway/run.py); update that regex + telegram
# noise test when rewording. Failure notices and /compress feedback: NOT here.
PRE_API_COMPRESSION_STATUS_TEMPLATE = (
    "📦 Pre-API compression: ~{tokens:,} tokens near the context/output limit. Compacting before the next model call."
)
PREFLIGHT_COMPRESSION_STATUS_TEMPLATE = (
    "📦 Preflight compression: ~{tokens:,} tokens >= {threshold:,} threshold. This may take a moment."
)
IDLE_COMPACTION_STATUS_TEMPLATE = (
    "💤 Resumed after {idle_seconds}s idle — compacting ~{tokens:,} tokens before continuing."
)
COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE = (
    "🗜️ Context too large (~{tokens:,} tokens) — compressing ({attempt}/{cap})..."
)
COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE = "🗜️ Compressed {before} → {after} messages, retrying..."
COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE = "🗜️ Compressed ~{before:,} → ~{after:,} tokens, retrying..."
COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE = (
    "🗜️ Context reduced to {new_ctx:,} tokens (was {old_ctx:,}), retrying..."
)
# No-op refusal (nothing dropped): chat surfaces suppress it; manual /compress feedback words it differently.
COMPRESSION_REFUSED_WOULD_GROW_WARNING = ("⚠️ Compression refused: the generated summary would have GROWN the conversation "
                                          "instead of shrinking it. No messages were dropped — conversation continues unchanged.")

# FAILURE-CLASS notice — a deliberate carve-out from routine-compression silence (#16775 class): the context
# is over the compression threshold but compression is blocked (summary-LLM cooldown / anti-thrash breaker),
# so the session will keep growing until the hard provider token limit kills it. DMs keep it (the owner can act);
# shared chats drop it in gateway/run_status_filter.py (#101003). Never add it to the noise regex
# (_TELEGRAM_NOISY_STATUS_RE) or ROUTINE_COMPRESSION_STATUS_SAMPLES; tests/gateway/test_run_status_filter.py pins it.
CONTEXT_OVERFLOW_BLOCKED_WARNING_TEMPLATE = (
    "⚠ Context is over the compression threshold (~{tokens:,} tokens >= {threshold:,}) "
    "but compression is currently blocked ({reason}). The model may stop responding. Run /new to start a fresh "
    "session or /compress to retry immediately."
)

# Formatted from the same constants the emission sites use, so noise-filter tests exercise the ACTUAL wording.
ROUTINE_COMPRESSION_STATUS_SAMPLES = (
    COMPACTION_STATUS, COMPACTION_HEARTBEAT_STATUS, COMPACTION_DONE_STATUS,
    PRE_API_COMPRESSION_STATUS_TEMPLATE.format(tokens=123456),
    PREFLIGHT_COMPRESSION_STATUS_TEMPLATE.format(tokens=120000, threshold=100000),
    IDLE_COMPACTION_STATUS_TEMPLATE.format(idle_seconds=3600, tokens=120000),
    COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE.format(tokens=250000, attempt=1, cap=3),
    COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE.format(before=30, after=12),
    COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE.format(before=250000, after=120000),
    COMPRESSION_RETRY_CONTEXT_REDUCED_STATUS_TEMPLATE.format(new_ctx=120000, old_ctx=250000),
)


def is_compaction_progress_status(text: object) -> bool:
    """True for a status its producer marked as compaction in progress; gateways re-tag it ``kind="compacting"``.
    Decided by the mark, never the wording: warnings and failure notices mention compression too."""
    return isinstance(text, CompactionProgressText) and bool(text.strip())


def compaction_status_kind(kind: str, text: object) -> str:
    """The ``status.update`` kind a viewer gets: a marked lifecycle line is ``compacting`` (#97239).
    Pass the producer's object; ``str()``/``strip()`` copies have lost the mark."""
    return "compacting" if kind == "lifecycle" and is_compaction_progress_status(text) else str(kind)


def _refresh_agent_tool_definitions(agent, undo: Optional[dict] = None) -> bool:
    """Rebuild agent.tools at the compaction commit boundary (the only moment config reaches a forever-session's
    frozen tool schemas; the prompt cache is already invalid). Returns True when tools were added."""
    from agent.tool_snapshot import refresh_agent_mcp_tools
    added = refresh_agent_mcp_tools(agent, content_aware=True, undo=undo)
    if added:
        logger.info("Compaction tool refresh added tools: %s", sorted(added))
    return bool(added)


# Host-side timeout orchestration and context-engine helpers live in sibling modules; re-exported here.
from agent.compaction.persistence.locks import (
    STALL_INTERRUPTED_FAILURE_CLASS, _COMPRESS_EXECUTOR_MAX_WORKERS, _join_cancelled_worker,
    _get_compress_timeout_executor, compression_attempt_stalled, _stall_source_fingerprint,
    _record_stall_interrupted_backoff, resolve_compression_fallback_route, _retry_compression_on_fallback_chain,
    _run_pinned_compression_retry, _await_worker_within_budget, _await_in_flight_commit, _cancel_or_join_worker,
    run_compress_context_with_progress_timeout, reset_context_compression_timeout_outcome,
    mark_context_compression_timed_out, context_compression_timed_out,
)
from agent.compaction._engine_bindings import (
    context_engine_persistence, context_engine_session_db, close_context_engine_session_db,
    _notify_context_engine_compression_complete, _queue_context_engine_compression_notification,
    finalize_context_engine_compression_notification,
)
from agent.compaction.persistence.recovery import (
    _adopt_if_parent_rotated, _adopt_live_compression_child, _hand_off_session_segment, _reopen_orphaned_parent,
    _session_was_rotated_by_compression, recover_rotated_compression_session,
)


# The executor queue is unbounded and a queued job would run stale, so admission is capped at the worker
# count (fail fast, continue uncompressed). Slots free via done-callback; a never-returning worker loses one.
# Bounded admission for the shared compress-timeout pool (#76354 review F6). The stdlib executor queue is
# unbounded: with all four workers wedged in hung summaries, a fifth compression would queue silently, wait
# out its whole timeout without ever starting, and remain eligible to run as a stale job whenever a worker
# recovered. Admission is therefore capped at the worker count — when every worker slot is occupied (running
# OR admitted-not-started) submission FAILS FAST and the caller continues without compression. Recovery
# contract when all workers are wedged: new compressions fail fast (no queue growth, conversation continues
# uncompressed, a warning is logged each attempt); wedged workers are fence-cancelled so they cannot publish
# anything when they eventually return, and each recovery frees its admission slot via the future
# done-callback, restoring normal service. If a worker NEVER returns, its slot is lost for the process
# lifetime — bounded, observable degradation instead of an unbounded stale-job queue.
_compress_admission_lock = threading.Lock()
_compress_admitted_count = 0


# This module's path before the move into agent/compaction.
_PRIOR_PATH = "agent.conversation_compression"


def _prior_admission_owner() -> Any:
    """The pre-update copy of this module (``agent.conversation_compression``) when it owns the admission slots.

    A process that loaded that path before ``hermes update`` keeps its module object and admission count while
    code loaded after the update imports this path; both must share one cap on the shared executor. A shim that
    is still executing is in ``sys.modules`` too but owns nothing yet, so it is skipped.
    """
    prior = sys.modules.get(_PRIOR_PATH)
    if prior is None or prior is sys.modules.get(__name__):
        return None
    owned = prior.__dict__
    names = ("_try_admit_compression_job", "_release_compression_admission")
    return prior if all(callable(owned.get(name)) for name in names) else None


# Resolved once, at import: afterwards the old name may be this very module (the shim swaps it in).
_PRIOR_ADMISSION_OWNER = _prior_admission_owner()


def _try_admit_compression_job() -> bool:
    """Reserve one bounded compression-pool admission slot (F6)."""
    global _compress_admitted_count
    if _PRIOR_ADMISSION_OWNER is not None:
        return _PRIOR_ADMISSION_OWNER._try_admit_compression_job()
    with _compress_admission_lock:
        if _compress_admitted_count >= _COMPRESS_EXECUTOR_MAX_WORKERS:
            return False
        _compress_admitted_count += 1
        return True


def _release_compression_admission(_future=None) -> None:
    """Free an admission slot (future done-callback or failed submit)."""
    global _compress_admitted_count
    if _PRIOR_ADMISSION_OWNER is not None:
        _PRIOR_ADMISSION_OWNER._release_compression_admission(_future)
        return
    with _compress_admission_lock:
        if _compress_admitted_count > 0:
            _compress_admitted_count -= 1


def _refresh_persisted_compression_guards(compressor: Any, *, include_cooldown: bool = True) -> None:
    """Refresh durable automatic-compression guards on a built-in compressor."""
    from agent.compaction.context_compressor import ContextCompressor
    refreshes: list[tuple[str, Callable[[], Any]]] = []
    if include_cooldown and isinstance(compressor, CooldownEngine):
        refreshes.append((
            "get_active_compression_failure_cooldown",
            lambda: compressor.get_active_compression_failure_cooldown(refresh=True),
        ))
    if isinstance(compressor, ContextCompressor):
        refreshes.append(("_load_breaker_state", compressor._load_breaker_state))
    elif isinstance(compressor, DurableStateMixin):
        refreshes.append(("_load_fallback_compression_streak", compressor._load_fallback_compression_streak))
    for method_name, refresh in refreshes:
        try:
            refresh()
        except Exception as exc:
            logger.debug("compression guard refresh failed (%s): %s", method_name, exc)


def _register_probe_release(
    fence: Optional[CompressionCommitFence], release: Callable[[], None] | None,
) -> None:
    # A fence loaded before a Hermes update has no probe hook.
    register = getattr(type(fence), "register_cancelled_recovery_probe_release", None)
    if release is not None and register is not None:
        register(fence, release)


def _capture_probe_release(builtin: Any, attempt: _Attempt) -> None:
    if attempt.probe_token or builtin is None or not builtin._owns_anti_thrash_probe:
        return
    token = builtin._anti_thrash_probe_token
    if not token or token == getattr(builtin, "_registered_recovery_probe_token", ""):
        return
    # Even on a shared compressor, this token belongs to the first attempt
    # that admitted it. A lock sit-out must never release the holder's probe.
    builtin._registered_recovery_probe_token = attempt.probe_token = token

    def release() -> None:
        with _compressor_attempt_serial_lock(builtin):
            builtin.release_anti_thrash_recovery_probe(probe_token=token)

    attempt.probe_release = release


def _clear_probe_release(fence: Optional[CompressionCommitFence], release: Callable[[], None] | None) -> None:
    if fence is not None and release is not None:
        clear = getattr(type(fence), "clear_cancelled_recovery_probe_release", None)
        if clear is not None:
            clear(fence, release)


def _existing_system_prompt(agent: Any, system_message: Optional[str]) -> str:
    """Cached system prompt, or a fresh build when nothing is cached (abort paths)."""
    return agent._cached_system_prompt or agent._build_system_prompt(system_message)


def _restore_messages_snapshot(messages: list, snapshot: Optional[list]) -> None:
    """Put the pre-compression deep snapshot back into the live list if it drifted."""
    if snapshot is not None and messages != snapshot:
        messages[:] = copy.deepcopy(snapshot)


def _restore_prune_rearm_tokens(compressor: Any, snapshot: dict) -> None:
    """Restore ONLY the prune runway (and its cold credit) from the attempt snapshot.
    compress() zeroes it in memory while the durable copy only clears on a successful commit; a kept
    transcript keeps its cached prefix, and 0 would let the next prune break that cache."""
    if "_proactive_prune_rearm_tokens" in snapshot:
        compressor._proactive_prune_rearm_tokens = snapshot["_proactive_prune_rearm_tokens"]
    if "_proactive_prune_cold_credit" in snapshot:
        compressor._proactive_prune_cold_credit = snapshot["_proactive_prune_cold_credit"]


def compression_skipped_due_to_lock(agent: Any) -> bool:
    """Type-pinned read of the per-session lock-skip signal.
    ``agent._compression_skipped_due_to_lock`` is a holder string or ``True`` when a pass no-oped because the
    lock was held, ``None`` otherwise. Pinning avoids MagicMock auto-attributes hijacking mocked agents into
    the lock-skip branch."""
    _sig = agent._compression_skipped_due_to_lock
    return _sig is True or isinstance(_sig, str)


def _automatic_compression_gate_blocks(
    agent: Any, bypass_cooldown: bool, *, include_cooldown: bool = True, probe_token: str = "",
) -> Optional[str]:
    """Publish and return the block reason, if any. Bypassing cooldown never bypasses unread rows."""
    if vars(agent).get("_compaction_put_off") is True:
        agent._compression_blocked_transient = UNREAD_ROWS_BLOCK
        return UNREAD_ROWS_BLOCK
    compressor = agent.context_compressor
    _refresh_persisted_compression_guards(compressor, include_cooldown=include_cooldown)
    if not isinstance(compressor, CooldownEngine):  # engines without the breaker are never blocked
        return None
    if probe_token:
        # The probe was already admitted. Recheck the latches without a gate
        # that can claim another probe after the original one expires.
        reason = (compressor._compression_block_reason(ignore_cooldown=bypass_cooldown)
                  if _probe_is_current(compressor, probe_token) else "recovery_probe")
        if reason:
            _mark_compression_blocked_transient(agent, compressor, reason)
        return reason
    blocked = compressor._automatic_compression_blocked
    ignore = bypass_cooldown and accepts_keyword_argument(blocked, "ignore_cooldown")
    if not (blocked(ignore_cooldown=True) if ignore else blocked()):
        return None
    reason_fn = compressor._compression_block_reason
    reason: Optional[str] = "unknown"
    with _swallow('compression block-reason read failed', exc_info=True):
        reason = (
            reason_fn(ignore_cooldown=True) if ignore and accepts_keyword_argument(reason_fn, "ignore_cooldown")
            else reason_fn()
        )
    if reason is None:
        return None  # the latch lapsed after the verdict read: nothing blocks the pass now
    reason = reason if isinstance(reason, str) and reason else "unknown"
    _mark_compression_blocked_transient(agent, compressor, reason)
    return reason


def _check_gate_and_register_probe(
    agent: Any, fence: Optional[CompressionCommitFence], attempt: _Attempt, *, force: bool,
    bypass_cooldown: bool, under_lease: bool = False,
) -> Optional[str]:
    """Capture the admitted token before another local attempt can evaluate the gate."""
    compressor = agent.context_compressor
    builtin = _builtin_compressor(compressor)
    with _compressor_attempt_serial_lock(builtin) if builtin is not None else contextlib.nullcontext():
        already_captured = bool(attempt.probe_token)
        # Turn admission may have claimed a probe before the worker entered.
        _capture_probe_release(builtin, attempt)
        if fence is not None and fence.is_cancelled:
            return "commit_fence_cancelled"
        reason = None if force else _automatic_compression_gate_blocks(
            agent, bypass_cooldown, include_cooldown=not under_lease, probe_token=attempt.probe_token,
        )
        _capture_probe_release(builtin, attempt)
        if (not force and under_lease and not reason and builtin is not None and builtin._owns_anti_thrash_probe
                and builtin._anti_thrash_probe_token != attempt.probe_token):
            reason = "recovery_probe"
            _mark_compression_blocked_transient(agent, compressor, reason)
    if not already_captured:
        _register_probe_release(fence, attempt.probe_release)
    return reason


def _probe_is_current(compressor: Any, token: str) -> bool:
    return (compressor is not None and compressor._owns_anti_thrash_probe
            and compressor._anti_thrash_probe_token == token and compressor._validate_recovery_probe(time.time()))


def compression_blocked_transiently(agent: Any) -> bool:
    """Type-pinned read of the transient-block signal.
    Set when an automatic pass no-ops on a TRANSIENT guard (summary-failure cooldown or structural backoff).
    Consumers must defer, not count it toward ``compression_exhausted``, or an overflow auto-reset wipes a
    session that was merely cooling down. The permanent ``ineffective`` breaker never sets it.

    See #97488.
    Consumers (the overflow-recovery loops in ``conversation_loop``) must treat such a no-op as a temporary
    defer, NOT as evidence the session is incompressible: counting it toward ``compression_exhausted`` lets
    a real upstream ``context_length_exceeded`` auto-reset (wipe) a session whose compression was merely
    cooling down (#97488). The permanent ``ineffective`` breaker intentionally does NOT set this signal — a
    genuinely incompressible session must still be able to exhaust.
    """
    _sig = agent._compression_blocked_transient
    return isinstance(_sig, str) and bool(_sig)


def _mark_compression_blocked_transient(agent: Any, compressor: Any, reason: str) -> None:
    """Publish the transient-block signal when the active guard is transient.
    A busy probe, cooldown or structural backoff lapses on its own."""
    if reason.startswith(("cooldown", "structural_backoff", "recovery_probe")):
        logger.info(
            "Skipping automatic compression re-entry: transient guard "
            "active (%s, session=%s, last failure: %s) — will retry after "
            "the backoff lapses; /compress forces an immediate retry", reason,
            agent.session_id or "none", _last_summary_error(compressor) or "unknown",
        )
        with contextlib.suppress(Exception):
            agent._compression_blocked_transient = reason


def _compression_lock_holder(agent: Any) -> str:
    """Build a unique lock holder id: ``pid[:pidns]:tid:agent-instance:uuid`` (pidns: see ``process_identity.holder_namespace_token``).
    pid+tid tell crashed holders apart; instance id and per-acquire uuid disambiguate co-resident/pooled agents."""
    return f"pid={os.getpid()}{holder_namespace_token()}:tid={threading.get_ident()}:agent={id(agent):x}:nonce={uuid.uuid4().hex[:8]}"


def _supported_compression_kwargs(
    compress_fn: Any, *, current_tokens: Optional[int], focus_topic: Optional[str], force: bool,
    memory_context: str, bypass_cooldown: bool = False, fresh_summary: bool = False,
) -> dict:
    """Return only compression kwargs accepted by an engine callable.
    Inspecting first keeps older plugin signatures compatible without catching ``TypeError`` and running a
    stateful compressor twice."""
    candidates = {"current_tokens": current_tokens, "focus_topic": focus_topic, "force": force}
    optional = {"bypass_cooldown": bypass_cooldown, "fresh_summary": fresh_summary, "memory_context": memory_context}
    candidates.update({name: value for name, value in optional.items() if value})  # sent only when set
    try:
        parameters = inspect.signature(compress_fn).parameters
    except (TypeError, ValueError):
        # current_tokens has always been in the ContextEngine ABC; use the oldest call
        # shape when the callable has no inspectable signature.
        return {"current_tokens": current_tokens}
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return candidates
    return {name: value for name, value in candidates.items() if name in parameters}

def _abort_lease(
    agent: Any, lifecycle: CompactionLifecycle, system_message: str, attempt: _Attempt,
    failure_class: str, prompt: Optional[str] = None,
) -> tuple[None, str]:
    """Sit-out return for lease acquisition: prompt, aborted telemetry, terminal status edge."""
    if prompt is None:
        prompt = _existing_system_prompt(agent, system_message)
    _emit_aborted_attempt_telemetry(agent, attempt.started_at, failure_class, attempt.seed)
    lifecycle.complete(force_terminal=True)
    return None, prompt


def _try_acquire_durable_lock(lease: _CompressionLease, try_acquire: Any, commit_fence: Any) -> bool:
    """Acquire the durable lock for ``lease.holder`` and capture the start watermark.
    Watermark = MAX(id) of active rows at START: appends aren't blocked during summary; later rows are
    concurrent tail that archive_and_compact re-sequences; its failure never aborts (fallback archives everything).
    An acquire that raises fails closed, releasing best-effort. The attestation bound is read before the claim."""
    lease.attest_bound = lease_bound(lease.ttl)
    try:
        acquired = try_acquire(lease.sid, lease.holder, ttl_seconds=lease.ttl)
        if acquired:
            try:
                lease.watermark = _active_watermark(lease.store, lease.db, lease.sid)
                # A captured watermark makes the commit safe against later rows on BOTH commit
                # paths; tell the fence so a host may keep this attempt's admission.
                if commit_fence is not None:
                    with contextlib.suppress(AttributeError):  # test doubles without the method
                        commit_fence.mark_commit_watermark_fenced()
            except Exception as _wm_err:
                logger.warning(
                    "compression watermark capture failed for session=%s (%s) — concurrent appends this cycle "
                    "will be archived with the snapshot", lease.sid, _wm_err,
                )
                lease.watermark = None
        return acquired
    except Exception as _lock_err:
        with _swallow('compression lock cleanup after failed acquire failed: %s'):
            _release_compression_lock(lease)
        lease.holder = None
        logger.warning(
            "compression lock acquisition raised unexpectedly for session=%s (%s: %s) — skipping compression this cycle",
            lease.sid, error_type_name(_lock_err), _lock_err,
        )
        return False


def _lock_holder_on_record(lease: _CompressionLease) -> Any:
    """The session's recorded compression-lock holder, or None (also when the lookup raises)."""
    with contextlib.suppress(Exception):
        return (lease.store.coordination.get_compression_lock_holder(session_id=lease.sid)
                if lease.store is not None else lease.db.get_compression_lock_holder(lease.sid))
    return None


def _contention_after_lost_claim(lease: _CompressionLease, try_acquire: Any) -> Any:
    """Tell a healthy race from a broken lock table after a claim that returned False with no holder on record.

    The store reports a write error as "not acquired", so the lost claim alone proves nothing. One re-claim
    decides: it succeeds when the winner released between our claim and the lookup (released again at once:
    this pass still sits out, as contention), or another holder shows up. Returns ``True`` / that holder for
    contention, None for a lock table that cannot be claimed."""
    with contextlib.suppress(Exception):
        if try_acquire(lease.sid, lease.holder, ttl_seconds=lease.ttl):
            with _swallow("compression lock re-claim release failed: %s"):
                _release_compression_lock(lease)
            return True
    return _lock_holder_on_record(lease)


def _sit_out_lock_contention(
    agent: Any, lease: _CompressionLease, lifecycle: CompactionLifecycle, system_message: str,
    approx_tokens: Optional[int], attempt: _Attempt, try_acquire: Any = None,
) -> tuple[None, str]:
    """The lock was not won: sit out (fail closed). Publish the lock-skip signal and warn once only for real
    contention (a holder on record, or a winner that released just before our lookup): a lookup or acquire that
    raised, or a lock table that cannot be claimed, is a storage error, and consumers defer an overflow turn on
    contention without limit."""
    existing = _lock_holder_on_record(lease)
    if not existing and lease.holder is not None and try_acquire is not None:  # a None holder: the claim raised
        existing = _contention_after_lost_claim(lease, try_acquire)
    lease.holder = None  # don't release a lock we don't own
    if not existing:  # a storage error, not contention (the failing call logged why)
        return _abort_lease(agent, lifecycle, system_message, attempt, "lock_unavailable", _existing_system_prompt(
            agent, system_message))
    logger.warning(
        "compression skipped: another path is compressing session=%s "
        "(holder=%s) — returning messages unchanged to avoid session fork", lease.sid, existing,
    )
    # Distinguish lock-contention no-op from "nothing to compress" so manual
    # /compress can show a clear status instead of "No changes".
    agent._compression_skipped_due_to_lock = existing
    # Surface to the user once — quiet for downstream auto-compress loops
    if agent._last_compression_lock_warning_sid != lease.sid:
        agent._last_compression_lock_warning_sid = lease.sid
        with contextlib.suppress(Exception):
            agent._emit_warning(
                "⚠ Skipping concurrent compression — another path is already compressing this session. Will retry "
                "after it finishes."
            )
    # The record comes from this attempt's seed: the compressor's telemetry belongs to the lock holder when both
    # share a compressor, so writing it here would erase the running attempt's record.
    return _abort_lease(agent, lifecycle, system_message, attempt, "lock_contended", _existing_system_prompt(
        agent, system_message))


def _acquire_compression_lease(
    agent: Any, *, commit_fence: Optional[CompressionCommitFence], lifecycle: CompactionLifecycle,
    system_message: str, approx_tokens: Optional[int], attempt: _Attempt,
) -> tuple[Optional[_CompressionLease], Optional[str]]:
    """Lock the session ID so competing agents cannot compact it twice. Losers return
    (None, prompt) without changing messages. Only a missing lock API fails open; errors fail closed."""
    _lock_db = agent._session_db
    from agent.agent_init_session import agent_interface
    _lock_store = agent_interface(agent)
    _lock_sid = agent.session_id or ""
    # An earlier auto-skip must not make manual /compress report a stale lock.
    agent._compression_skipped_due_to_lock = None
    _try_acquire_lock, _lock_lookup_error = _resolve_lock_api(_lock_db, _lock_store)
    lease = _CompressionLease(agent, db=_lock_db, sid=_lock_sid, ttl=300.0, lifecycle=lifecycle, store=_lock_store,
                              refresh_interval=agent._compression_lock_refresh_interval,
                              commit_fence=commit_fence)
    if _lock_db is not None and _lock_sid:
        lease.holder = _compression_lock_holder(agent)
        if _lock_lookup_error is not None:
            # A broken lookup, unlike a missing API, must fail closed.
            lease.holder = None
            logger.warning(
                "compression lock lookup raised unexpectedly for session=%s (%s: %s) — skipping compression this cycle",
                _lock_sid, type(_lock_lookup_error).__name__, _lock_lookup_error,
            )
            _lock_acquired = False
        elif _try_acquire_lock is None:
            # Log version skew once; do not stall auto-compression forever.
            lease.holder = None
            if agent._last_compression_lock_error_sid != _lock_sid:
                agent._last_compression_lock_error_sid = _lock_sid
                logger.warning(
                    "compression lock subsystem unavailable for session=%s — proceeding without lock. This usually means a stale "
                    "in-memory module after an update; restart the process (or `hermes update`) to resync.",
                    _lock_sid,
                )
            _lock_acquired = True  # acquired-but-unlocked compatibility path
        else:
            if not lease.begin_lock_setup():
                logger.info(
                    "Compression commit cancelled before lock acquisition (session=%s).", agent.session_id or "none"
                )
                agent._last_compaction_in_place = False
                return _abort_lease(agent, lifecycle, system_message, attempt, "commit_fence_cancelled")
            _lock_acquired = _try_acquire_durable_lock(lease, _try_acquire_lock, commit_fence)
        if not _lock_acquired:
            lease.finish_lock_setup()
            return _sit_out_lock_contention(
                agent, lease, lifecycle, system_message, approx_tokens, attempt, _try_acquire_lock,
            )
    if lease.holder is not None:
        agent._active_compression_lock_acquired_at, agent._active_compression_lock_holder = time.monotonic(), lease.holder  # stamped first: a reader of this holder gets a time no earlier than its acquire
        if commit_fence is not None and commit_fence.register_cancelled_lock_release(lease.release_holder_only):
            # Cancellation won during lock setup (hook ran synchronously, lease gone): abort before any summary work.
            logger.info(
                "Compression commit cancelled before summary dispatch (session=%s).", agent.session_id or "none"
            )
            agent._last_compaction_in_place = False
            _existing_sp = _existing_system_prompt(agent, system_message)
            _emit_aborted_attempt_telemetry(agent, attempt.started_at, "commit_fence_cancelled", attempt.seed)
            lease.release()
            return None, _existing_sp
    return lease, None


def _pre_compress_memory_context(agent: Any, messages: list, checkpoint_required: bool) -> str:
    """Provider ``on_pre_compress()`` insights to surface in the summary ("" if none).
    Raw messages stay the API v1 provider contract; normalized evidence goes only to API v2+ checkpoint
    providers inside MemoryManager.on_pre_compress(). Raises :class:`CompressionCheckpointUnavailable` when a
    required checkpoint cannot be taken."""
    memory_context = ""
    from agent.memory_manager import MemoryManager
    memory_manager = agent._memory_manager
    evidence_messages = _direct_messages_for_pre_compress_memory(messages)
    # A detached review/side-question fork (no memory manager, session DB or persistence) cannot checkpoint by design.
    if checkpoint_required and agent._persist_disabled and memory_manager is None:
        checkpoint_required = agent._session_db is not None
    if checkpoint_required:
        if not isinstance(memory_manager, MemoryManager):
            raise _checkpoint_incapable(f"no active provider implements checkpoint API v{PRE_COMPRESS_CHECKPOINT_API_VERSION}")
        try:
            compatible = bool(memory_manager.supports_pre_compress_checkpoint(PRE_COMPRESS_CHECKPOINT_API_VERSION))
        except Exception as exc:
            raise _checkpoint_blocked("provider capability probe failed") from exc
        if not compatible:
            raise _checkpoint_incapable(f"active provider does not implement checkpoint API v{PRE_COMPRESS_CHECKPOINT_API_VERSION}")
        try:
            _maybe_ctx = memory_manager.on_pre_compress(
                messages, evidence_messages=evidence_messages, require_checkpoint=True,
                checkpoint_api_version=PRE_COMPRESS_CHECKPOINT_API_VERSION,
            )
        except Exception as exc:
            logger.warning("Required pre-compress checkpoint failed (%s)", type(exc).__name__)
            raise _checkpoint_blocked(f"provider checkpoint API v{PRE_COMPRESS_CHECKPOINT_API_VERSION} failed") from exc
        if isinstance(_maybe_ctx, str):
            memory_context = sanitize_memory_context(_maybe_ctx)
    elif memory_manager:
        with contextlib.suppress(Exception):
            _maybe_ctx = memory_manager.on_pre_compress(messages, evidence_messages=evidence_messages)
            if isinstance(_maybe_ctx, str):
                memory_context = sanitize_memory_context(_maybe_ctx)
    return memory_context


def _resolve_compress_call(
    agent: Any, *, approx_tokens: Optional[int], focus_topic: Optional[str], force: bool, memory_context: str,
    bypass_cooldown: bool, fresh_summary: bool = False,
) -> tuple[Callable[..., Any], dict[str, Any]]:
    """Bind ``compress()`` and only the kwargs its signature accepts."""
    compress_fn = agent.context_compressor.compress
    compress_kwargs = _supported_compression_kwargs(
        compress_fn, current_tokens=approx_tokens, focus_topic=focus_topic, force=force, memory_context=memory_context,
        bypass_cooldown=bypass_cooldown, fresh_summary=fresh_summary,
    )
    if memory_context.strip() and "memory_context" not in compress_kwargs:
        engine = agent.context_compressor
        engine_name = engine.name if isinstance(engine, ContextEngine) else type(engine).__name__
        if agent._last_memory_context_unsupported_engine != engine_name:
            agent._last_memory_context_unsupported_engine = engine_name
            logger.warning(
                "context engine %s does not accept memory_context; continuing without provider-supplied summary context",
                engine_name,
            )
    return compress_fn, compress_kwargs


def _run_summary_dispatch(
    agent: Any, messages: list, compress_fn: Callable[..., Any], compress_kwargs: dict[str, Any], *,
    commit_fence: Optional[CompressionCommitFence], attempt_generation: Any, hard_cancel_event: Any, snapshot: Any = None, attempt: Any = None,
) -> list:
    """Run the compressor under the fence's progress hook, deadline and interrupt guard."""
    # Publish progress to the commit fence so hosts extend deadlines while tokens
    # flow. Any active hook (even no-op) selects the streamed path: the timeout is
    # inactivity-based and a byte-trickling provider hits the stream total ceiling.
    from agent.auxiliary_client import aux_interrupt_protection, aux_progress_hook
    from agent.compaction.persistence.locks import compression_deadline_scope
    _progress_hook = commit_fence.touch_progress if commit_fence is not None else (lambda: None)
    # Return leg: cancel frees the owner but the provider daemon streams on to its own larger
    # ceiling; share the host deadline (live: prompt reading pushes it back) so orphans stop with it.
    # A LATE successful summary must not undo the host's timeout cooldown: the
    # compressor checks cancellation before clearing; removed in finally (no leak).
    if commit_fence is not None:
        # Install a cancellation check the compressor consults BEFORE clearing the failure cooldown; removed
        # in the finally below so it cannot leak into later attempts (e.g. a manual /compress force-clear).
        # See #76354.
        _install_compression_cancelled_check(
            agent.context_compressor, lambda: commit_fence.is_cancelled, attempt_generation
        )

    def _compression_cancel_requested() -> bool:
        return bool(
            (hard_cancel_event is not None and hard_cancel_event.is_set())
            or (commit_fence is not None and commit_fence.is_cancelled)
        )

    _attempt_ctx_token = _COMPRESSOR_ATTEMPT_GENERATION.set(attempt_generation)
    try:
        # F6: never start expensive summary work for an already-cancelled
        # fence (a stale queued job admitted after host departure).
        if commit_fence is not None and commit_fence.is_cancelled:
            logger.info(
                "Compression cancelled before summary dispatch (session=%s) — skipping summary work.",
                agent.session_id or "none",
            )
            compressed = messages
        else:
            with (
                aux_progress_hook(_progress_hook), compression_deadline_scope(commit_fence),
                aux_interrupt_protection(cancel_check=_compression_cancel_requested),
            ):
                # Working attempt now: later no-op claims (sit-outs, gates, the skip above) can't supersede it (#112482).
                _mark_compressor_working_attempt(agent.context_compressor, attempt_generation)
                compressed = record_selection(attempt, compress_keeping_turn(agent, compress_fn, messages, compress_kwargs, snapshot))
                # Freeze a hard stop that arrived after the last provider attempt but before session state rotates.
                if hard_cancel_event is not None and hard_cancel_event.is_set():
                    raise AuxiliaryExplicitCancellation()
    finally:
        _COMPRESSOR_ATTEMPT_GENERATION.reset(_attempt_ctx_token)
        if commit_fence is not None:
            _clear_compression_cancelled_check_if_owner(agent.context_compressor, attempt_generation)
    return compressed


def _rewrite_todo_row(message: dict, content: Any, snapshot: str = "") -> None:
    """Rewrite a row the todo fold strips (or folds ``snapshot`` into). The rewrite drops ``api_content`` so stale
    text cannot replay, but an in-flight restatement there is fresh and holds requests ``content`` lacks: give it
    the same strip and fold instead (#178090)."""
    from session_rules.turns import _INFLIGHT_TASK_REPLAY_HEADER

    restated = message.get("api_content")
    _replace_message_content(message, content)
    if isinstance(restated, str) and _INFLIGHT_TASK_REPLAY_HEADER in restated:
        restated = _strip_stale_todo_snapshot(restated)
        message["api_content"] = f"{restated}\n\n{snapshot}" if restated and snapshot else restated or snapshot


def _fold_todo_snapshot(agent: Any, compressed: list) -> None:
    """Strip stale todo snapshots from ``compressed`` and fold the live one in (in place)."""
    todo_snapshot = agent._todo_store.format_for_injection()
    # Non-empty store (even all done) is authoritative: drop the old snapshot. A
    # truly empty store may be un-rehydrated post-compaction: keep the snapshot.
    # Store may implement only format_for_injection(); unknown authority (no has_items(), or it raises) must
    # preserve the pending snapshot rather than risk deleting it.
    _todo_store_is_authoritative = False
    with contextlib.suppress(Exception):
        _todo_store_is_authoritative = bool(agent._todo_store.has_items())
    if _todo_store_is_authoritative:
        for _todo_idx in range(len(compressed) - 1, -1, -1):
            _todo_message = compressed[_todo_idx]
            if not isinstance(_todo_message, dict) or _todo_message.get("role") != "user":
                continue
            _todo_content = _todo_message.get("content")
            _todo_stripped = _strip_stale_todo_snapshot_from_row(_todo_message)
            if _todo_stripped == _todo_content:
                continue
            if _todo_message.get("_todo_snapshot_synthetic") and _todo_snapshot_is_only_content(
                _todo_content, _todo_stripped
            ):
                compressed.pop(_todo_idx)
                if _todo_idx < len(compressed):
                    # A standalone snapshot can drift from the tail; deleting it may expose two
                    # assistant rows, so use the normal replay repair to keep metadata consistent.
                    agent._repair_message_sequence(compressed)
            else:
                strip_stale_todo_snapshot_from_merge_prefix(_todo_message)
                _rewrite_todo_row(_todo_message, _todo_stripped)
                # No longer todo-only scaffolding; other synthetic flags stay authoritative and
                # _is_real_user_message() recomputes provenance from content + flags.
                _todo_message.pop("_todo_snapshot_synthetic", None)
            break
    if todo_snapshot:
        # If this boundary pruned skill bodies, the policy behind the todos is gone:
        # add a reload notice after TODO_INJECTION_HEADER so both strip together.
        # Retention parity (#84718): the snapshot below re-injects the imperative verbatim. If this same
        # boundary pruned skill bodies to [SKILL_PRUNED: ...] markers, the policy that governed those tasks
        # is gone — couple a reload instruction to the snapshot so the imperative never crosses the boundary
        # alone.
        _reload_notice = _pruned_skill_reload_notice(compressed)
        if _reload_notice:
            todo_snapshot = f"{todo_snapshot}\n\n{_reload_notice}"
        # Closes the block, so the next strip keeps a user turn merged after it (#137652).
        todo_snapshot = close_todo_snapshot(todo_snapshot)
        # Fold the snapshot into a trailing REAL user msg (no synthetic user/user pair);
        # strip old snapshots first. Scaffolding tails must not absorb it (provenance).
        # Any snapshot merged at an earlier boundary is stripped first so repeated compactions refresh
        # rather than accumulate todo state (#26981). Scaffolding tails (continuation marker, summary
        # handoff, a bare stale snapshot row) must never absorb the snapshot: merging would upgrade them to
        # "real user" evidence and break zero-user provenance (#69292), so those keep the flagged standalone
        # append and the real-user preservation pass continues to see todo scaffolding, not human intent.
        from agent.compaction.context_compressor import _append_text_to_content
        merged = False
        _tail = compressed[-1] if compressed and isinstance(compressed[-1], dict) else None
        if _tail is not None and _tail.get("role") == "user":
            _stripped = _strip_stale_todo_snapshot(_tail.get("content"))
            _probe = {key: value for key, value in _tail.items() if key != "content"}
            _probe["content"] = _stripped
            if _is_real_user_message(_probe):
                _snapshot_text = f"\n\n{todo_snapshot}" if isinstance(_stripped, str) and _stripped else todo_snapshot
                _rewrite_todo_row(_tail, _append_text_to_content(_stripped, _snapshot_text), todo_snapshot)
                merged = True
            elif (
                _stripped != _tail.get("content") and not _message_text({"role": "user", "content": _stripped}).strip()
            ):
                # The tail was nothing but an earlier snapshot row —
                # refresh it in place instead of stacking a duplicate.
                _rewrite_todo_row(_tail, todo_snapshot, todo_snapshot)
                _tail["_todo_snapshot_synthetic"] = True
                merged = True
        if not merged:
            compressed.append({"role": "user", "content": todo_snapshot, "_todo_snapshot_synthetic": True})


def _rebuild_system_prompt_at_boundary(agent: Any, system_message: str, tool_undo: Optional[dict] = None) -> str:
    """Refresh tool schemas (``tool_undo``: see ``refresh_agent_mcp_tools``) and rebuild the system prompt at the
    commit boundary."""
    if agent._retain_seeded_system_prompt is True:
        # Detached gateway compression has only a reduced toolset. Rebuilding here would persist
        # an incomplete prompt and overwrite the live session's saved tools. Keep both intact;
        # after commit the next live turn can refresh the prompt with the full toolset.
        if agent._cached_system_prompt:
            from agent.system_prompt import reconstruct_static_prefix
            reconstruct_static_prefix(agent, system_message=system_message, log_label="compression seeded-prompt")
        return agent._cached_system_prompt
    cached_system_prompt = agent._cached_system_prompt
    agent._invalidate_system_prompt()

    # Refresh dynamic tool schemas at the same admitted-commit boundary that rebuilds the system prompt
    # (maintainer-directed, #95681 arc): forever-sessions (Bot Mode chats, gateway channels) never
    # restart, so compaction is the ONLY point where a config change — image model swap, delegation
    # depth, code_execution mode — can reach agent.tools. The prompt cache is already broken here, so
    # the refresh is free; when nothing changed the snapshot is byte-equal and we keep the existing list
    # object (identity matters to provider-side tool-block caching on some backends).
    try:
        _refresh_agent_tool_definitions(agent, tool_undo)
        rebind_turn_tools(agent)
    except Exception:
        logger.warning(
            "compaction tool-definition refresh failed; keeping the session's existing tool snapshot", exc_info=True
        )

    # ALWAYS rebuild the prompt at the admitted-commit boundary (maintainer-directed, #95681 arc). The
    # previous "keep-prompt" containment branch put the OLD bytes back whenever the reloaded memory blocks
    # were already embedded — which meant prompt-builder changes (guidance diets, new blocks, renames) NEVER
    # reached a long-lived session. The cache argument for keeping bytes was hollow: when nothing changed,
    # the rebuild is byte-identical and local KV prefixes survive on equality; when something changed, the
    # cache was stale by definition and propagation is the point. Preserve OBJECT identity on byte-equality
    # for backends that key on it.
    rebuilt_system_prompt = agent._build_system_prompt(system_message)
    if cached_system_prompt is not None and rebuilt_system_prompt == cached_system_prompt:
        new_system_prompt = agent._cached_system_prompt = cached_system_prompt
        from agent.system_prompt import reconstruct_static_prefix
        reconstruct_static_prefix(agent, system_message=system_message, log_label="compression keep-prompt")
    else:
        new_system_prompt = agent._cached_system_prompt = rebuilt_system_prompt
        if cached_system_prompt is not None:
            # The rebuild itself stays mandatory; only the first drift per session is INFO — a long session
            # compacting many times logged this on every compact (19x/day in #112420).
            log = logger.debug if agent._compaction_prompt_drift_logged is True else logger.info
            log(
                "Compaction rebuilt a drifted system prompt (session=%s, %d -> %d chars): builder output changed "
                "since the stored snapshot (update, config change, or memory/skills growth)",
                agent.session_id or "none", len(cached_system_prompt), len(new_system_prompt),
            )
            agent._compaction_prompt_drift_logged = True
    return new_system_prompt


def _arm_split_failure_cooldown(agent: Any, error: Exception) -> None:
    """Keep the next turn from rerunning the doomed compression (#97948). Never masks ``error`` in the handler."""
    with _swallow('could not record split-failure cooldown', exc_info=True):
        agent.context_compressor._record_compression_failure_cooldown(
            _SPLIT_FAILURE_COOLDOWN_SECONDS, f"session_split_failed: {error}")


def _refuse_unmeasurable_candidate(agent: Any, error: Exception, *, attempt: _Attempt) -> None:
    """A candidate row the size estimator cannot read (a plugin engine's malformed row): a failed attempt with a
    cooldown, never a failed turn. Shared by every pass that sizes the candidate before it is stored; each caller
    logs the traceback in its own handler."""
    _arm_split_failure_cooldown(agent, error)
    _emit_aborted_attempt_telemetry(agent, attempt.started_at, "session_split_failed", attempt.seed)
    _restore_prune_rearm_tokens(agent.context_compressor, attempt.snapshot)


def _salvage_or_refuse_grown_transcript(
    agent: Any, messages: list, compressed: list, messages_before_compression: Optional[list], *, attempt: _Attempt,
) -> tuple[Optional[list], set[int]]:
    """Anti-growth guard for a transcript about to be stored (in-place commits before the gateway can inspect).
    Compares like-for-like rough estimates; on growth tries one mechanical salvage pass, else treats the attempt as a
    refused no-op. Returns ``(compressed, tail ids)``, or ``(None, set())`` when refused or not measurable."""
    try:
        # Strip internal tags before sizing or sending; track IDs because salvage can drop rows.
        tail_tagged_ids = {id(m) for m in compressed if isinstance(m, dict) and m.pop("_compaction_tail", None)}
        original_messages = messages_before_compression if messages_before_compression is not None else messages
        # Exempt newly attached native checkpoints: plaintext stays locally, while eligible replay shrinks the wire.
        if has_new_native_compaction_checkpoint(original_messages, compressed):
            return compressed, tail_tagged_ids
        _rough_in = estimate_messages_tokens_rough(original_messages)
        _rough_out = estimate_messages_tokens_rough(compressed)
        if _rough_out > _rough_in:
            if not agent._session_db and _rough_out < agent.context_compressor.threshold_tokens:
                return compressed, tail_tagged_ids  # nothing is stored, and no chat this small is lost to growth
            # Todo refresh and user-turn anchoring can tip a break-even result after the compressor checks it.
            from agent.compaction.context_compressor import salvage_grown_transcript
            _salvaged = salvage_grown_transcript(original_messages, compressed, budget=_rough_in)
            if _salvaged is not None:
                _salv_est = estimate_messages_tokens_rough(_salvaged)
                if _salv_est < _rough_in:
                    logger.info(
                        "Compression salvage recovered a shrinking transcript (session=%s, ~%s -> ~%s tokens)",
                        agent.session_id or "none", f"{_rough_in:,}", f"{_salv_est:,}")
                    compressed = _salvaged
                    _rough_out = _salv_est
    except Exception as e:  # a plugin engine's malformed row: a failed attempt, never a failed turn
        logger.warning("Compression candidate not measurable (session=%s)", agent.session_id or "none", exc_info=True)
        _refuse_unmeasurable_candidate(agent, e, attempt=attempt)
        return None, set()
    if _rough_out > _rough_in:
        logger.warning(
            "Compression refused: compressed transcript would be larger than the original (session=%s, ~%s -> ~%s "
            "tokens); keeping the original transcript unchanged", agent.session_id or "none",
            f"{_rough_in:,}",
            f"{_rough_out:,}",
        )
        # Flag the refusal on compressor state so /compress feedback reports it instead
        # of comparing list lengths and claiming success.
        with contextlib.suppress(Exception):
            agent.context_compressor._last_compress_refused_would_grow = True
        with contextlib.suppress(Exception):
            agent._emit_warning(COMPRESSION_REFUSED_WOULD_GROW_WARNING)
        _emit_aborted_attempt_telemetry(agent, attempt.started_at, "would_grow", attempt.seed)
        # Count the refusal as an ineffective-compaction strike so the anti-thrash
        # breaker latches; otherwise auto-compress retries the same summary every turn.
        with _swallow('could not record rejected-compaction strike', exc_info=True):
            # Without this, the unchanged transcript stays over the compression threshold and automatic
            # compression retries the identical summary request on every turn (#88568). Manual /compress
            # keeps bypassing the latch (force=True skips the guards).
            agent.context_compressor.record_rejected_compaction()
        _restore_prune_rearm_tokens(agent.context_compressor, attempt.snapshot)
        return None, set()
    return compressed, tail_tagged_ids


def _warn_summary_or_aux_fallback(agent: Any) -> None:
    """Surface a failed summary, or a recovered-but-broken aux compression model, once."""
    summary_error = _last_summary_error(agent.context_compressor)
    if summary_error:
        if agent._last_compression_summary_warning != summary_error:
            agent._last_compression_summary_warning = summary_error
            agent._emit_warning(f"⚠ Compression summary failed: {summary_error}. Inserted a fallback context marker.")
    else:
        # Aux model may have errored and been recovered on main; tell the user their
        # auxiliary.compression.model is broken even though compression succeeded.
        compressor = agent.context_compressor
        _aux_fail_model, _aux_fail_err = (
            (compressor._last_aux_model_failure_model, compressor._last_aux_model_failure_error)
            if isinstance(compressor, CompressionTelemetryMixin) else (None, None)
        )
        # Dedup on (model, error) so we don't spam on every compaction
        _aux_key = (_aux_fail_model, _aux_fail_err)
        if _aux_fail_model and agent._last_aux_fallback_warning_key != _aux_key:
            agent._last_aux_fallback_warning_key = _aux_key
            logger.warning(
                "Configured compression model %r failed (%s); recovered using the main model.",
                _aux_fail_model, _aux_fail_err or "unknown error",
            )
            agent._emit_warning(
                f"ℹ Configured compression model '{_aux_fail_model}' failed, so Hermes summarised "
                "with your main model instead. Check auxiliary.compression.model in your config."
            )


def _finish_compaction_boundary(
    agent: Any, compressed: list, *, new_system_prompt: str, compacted_in_place: bool,
    session_commit_succeeded: bool, defer_context_engine_notification: bool,
    compression_made_progress: bool, compression_used_fallback: bool, compression_feasibility_skip: bool,
) -> int:
    """Post-commit bookkeeping: notify engines/providers/hooks, re-arm usage tracking.
    Returns the rough post-compression token estimate (diagnostics only)."""
    # Compaction keeps the session id: boundary notifications name the same id as old and new.
    _session_id = agent.session_id or ""
    _persist_compression_count(agent.context_compressor, committed=session_commit_succeeded)

    # Plugin engines use boundary_reason="compression" to keep lineage/checkpoint state.
    if session_commit_succeeded and compacted_in_place:
        notify = (
            _queue_context_engine_compression_notification
            if defer_context_engine_notification
            else _notify_context_engine_compression_complete
        )
        notify(agent, new_session_id=_session_id, old_session_id=_session_id)

    # Providers refresh cached per-session state; reset=False, conversation goes on, and
    # buffers must not double-count the turns the compaction dropped.
    with _swallow('memory manager on_session_switch (compression): %s'):
        if agent._memory_manager:
            agent._memory_manager.on_session_switch(
                _session_id, parent_session_id=_session_id, reset=False, reason="compression"
            )

    # A warning, not progress: store it on _compression_warning so a late-bound status_callback can replay it.
    compressor = agent.context_compressor
    _cc = compressor.compression_count
    if _cc >= 2:
        _cc_msg = (
            f"{agent.log_prefix}⚠️  Session compressed {_cc} times — accuracy may degrade. Consider /new to start fresh."
        )
        agent._compression_warning = _cc_msg
        agent._emit_warning(_cc_msg)

    # session:compress lets hooks ingest the compacted turns; in_place=True: the same id was compacted.
    event_callback = agent.event_callback if isinstance(agent, NoticeSink) else None
    if event_callback:
        with _swallow('event_callback error on session:compress: %s'):
            event_callback(
                "session:compress",
                {
                    "platform": agent.platform or "", "session_id": agent.session_id,
                    "old_session_id": "", "in_place": True,
                    "compression_count": compressor.compression_count,
                },
            )

    # The gateway uses this flag to re-baseline transcript handling (history_offset=0 on the same id).
    agent._last_compression_attempt_in_place = compacted_in_place
    agent._last_compaction_in_place = compacted_in_place

    # Diagnostics only, not provider usage: schema-heavy rough estimates can stay
    # above threshold even after the next real request fits.
    _compressed_est = estimate_request_tokens_rough(
        compressed, system_prompt=new_system_prompt or "", tools=request_tools(agent, agent.tools) or None
    )
    compressor.last_compression_rough_tokens = _compressed_est
    forget_replaced_usage(agent)
    # Arm the effectiveness verdict only after a completed rewrite crosses the
    # boundary so later usage isn't charged to an attempt that changed nothing.
    if compression_made_progress:
        builtin = _builtin_compressor(compressor)
        if builtin is not None:
            builtin.record_completed_compaction(
                used_fallback=compression_used_fallback, feasibility_skip=compression_feasibility_skip
            )
        else:
            compressor._verify_compaction_cleared_threshold = True
    return _compressed_est


def _candidate_rejected(
    agent: Any, compressed: Any, messages: list, messages_before_compression: list, *,
    attempt: _Attempt, commit_fence: Optional[CompressionCommitFence],
) -> bool:
    """Reject an unusable compression candidate before any session mutation.
    Order matters: compressor-reported abort, no progress, empty transcript, superseded attempt. Each branch surfaces
    its own warning/telemetry; the caller releases the lease and returns the input unchanged when True.
    """
    # Aborted compression returns input unchanged: surface the error, skip the commit
    # (no session ended); auto-compress callers detect no-op via equal lengths.
    builtin = _builtin_compressor(agent.context_compressor)
    if builtin is not None and builtin._last_compress_aborted:
        _summary_error = builtin._last_summary_error
        _err = _summary_error or "unknown error"
        if agent._last_compression_summary_warning != _err:
            agent._last_compression_summary_warning = _err
            agent._emit_warning(compression_aborted_warning(_summary_error))
        _emit_aborted_attempt_telemetry(
            agent, attempt.started_at, _summary_error and "summary_generation_aborted", attempt.seed
        )
        return True

    # Compare semantic state, not identity: engines may return an equal copy or
    # mutate the live list. ``==`` first (subclass __eq__), then marker-insensitive.
    # Neither case may rewrite the session. The raw ``==`` leg runs FIRST so a list subclass
    # returned by an engine keeps its ``__eq__`` semantics (tests seam on this); the marker-insensitive leg
    # (#92231) then covers the cold-resume shape where the stamped snapshot differs from the marker-swept
    # compress() output only by ``_db_persisted``.
    if compressed == messages_before_compression or (
        _strip_marker_for_comparison(compressed) == _strip_marker_for_comparison(messages_before_compression)
    ):
        logger.info(
            "Compression made no progress (session=%s) — skipping boundary rewrite.", agent.session_id or "none"
        )
        # Unchanged output would fail identically next turn; arm structural backoff so
        # auto-compress stops re-firing each turn (success lifts it, force overrides).
        with _swallow('no-progress backoff arm failed', exc_info=True):
            if isinstance(compressor := agent.context_compressor, CooldownEngine):
                compressor._record_structural_no_op("compaction returned the transcript unchanged (no_progress)")
        _emit_aborted_attempt_telemetry(agent, attempt.started_at, "no_progress", attempt.seed)
        return True
    if not compressed:
        logger.error(
            "context compression returned an empty transcript; refusing to rotate session=%s so the parent remains resumable",
            agent.session_id or "none",
        )
        with contextlib.suppress(Exception):
            agent._emit_warning(
                "⚠ Compression returned an empty transcript. No session split was performed; conversation continues unchanged."
            )
        _emit_aborted_attempt_telemetry(agent, attempt.started_at, "empty_transcript", attempt.seed)
        return True

    # A newer WORKING attempt supersedes us; discard the late candidate. No-op
    # entry claims (sit-outs that never ran a summary) do not: keying on them
    # discards a completed candidate and livelocks compression. Without a
    # published working marker, fence poison alone misses a successor that
    # minted its own fence — fall back to the entry-generation check.
    if not _working_attempt_is_current(agent.context_compressor, attempt.generation):
        compressor = agent.context_compressor
        _working_gen = (
            compressor._compression_working_attempt_generation if isinstance(compressor, AttemptOwner) else None
        )
        logger.warning(
            "Discarding late compression candidate: attempt generation "
            "%s was superseded by a newer working attempt (current working: %s) (session=%s).",
            attempt.generation,
            _working_gen,
            agent.session_id or "none",
        )
        agent._last_compaction_in_place = False
        _emit_aborted_attempt_telemetry(agent, attempt.started_at, "attempt_superseded", attempt.seed)
        return True
    # A cancelled fence owns its rollback and stall backoff at begin_commit.
    if commit_fence is not None and commit_fence.is_cancelled:
        return False
    if attempt.probe_superseded(builtin):
        _mark_compression_blocked_transient(agent, agent.context_compressor, "recovery_probe")
        _emit_aborted_attempt_telemetry(agent, attempt.started_at, "attempt_superseded", attempt.seed)
        return True
    return False


@dataclasses.dataclass
class _CommitOutcome:
    """Result of the SessionDB in-place commit phase."""

    compressed: list
    commit_started_at: float
    split_status: str = "not_applicable"
    session_commit_succeeded: bool = False
    compacted_in_place: bool = False
    made_progress: bool = False
    rolled_back: bool = False  # nothing was stored: the caller restores the prompt and tools


def _commit_compaction(
    agent: Any, messages: list, compressed: list, *, lease: _CompressionLease,
    new_system_prompt: str, tail_tagged_ids: set[int],
    messages_before_compression: Optional[list], made_progress: bool, attempt: _Attempt,
    verbatim_tail: Optional[list] = None, carried_messages: Optional[list] = None,
) -> _CommitOutcome:
    """Persist the admitted transcript: memory extraction, then the in-place archive on the same session id.

    Failures roll the live list back and arm the split-failure cooldown. ``verbatim_tail`` (``/compress here N``)
    is re-inserted after the compacted head and stamped once durable.
    """
    session_commit_succeeded = False
    compacted_in_place = False
    commit_started_at = time.monotonic()
    split_status = "not_applicable"
    rolled_back = False
    if agent._session_db:
        split_status = "pending"
        try:
            original_messages = messages_before_compression if messages_before_compression is not None else messages
            # Publish memory only after every refusal gate, from the immutable pre-compression snapshot.
            # The session continues on the same id, so this is a memory flush, never the engine's
            # session end: that reset would erase the guard latches and attempt telemetry (#175334).
            agent.flush_memory_session(original_messages)
            from agent.compaction.context_compressor import (
                PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR, ContextCompressor, stamp_db_persisted_markers,
            )
            if isinstance(agent.context_compressor, ContextCompressor):
                # The transcript, not this compressor, owns the newest handoff: re-read it next pass.
                agent.context_compressor.forget_transcript_summary()
            from hermes_cli.partial_compress import rejoin_compressed_head_and_tail
            # In-place compaction: same session_id; soft-archive old turns (active=0, still
            # searchable) + insert `compressed` atomically; no pre-flush (tail already in).
            # Tail rows tagged by compress() are archived as superseded duplicates, not
            # compacted=1. Count against the FINAL list — salvage may have dropped rows.
            tail_count = sum(1 for m in compressed if id(m) in tail_tagged_ids)
            _tail_held = messages[max(0, len(messages) - tail_count):]
            # The rewind takes the newest `tail_count` durable rows as the tail's originals, so a tail row
            # with none (this turn's user row, which the CLI and gateway persist after preflight; unflushed
            # scaffolding) would flag a summarized row superseded instead: gone from display and search.
            # Only while a turn holds the session: between turns (manual /compress, gateway hygiene) the
            # anchor is the last turn's, and the rows it points at are durable, just unmarked.
            _turn_idx = agent._persist_user_message_idx
            if (agent._active_session_turn_lease_holder is not None
                    and isinstance(_turn_idx, int) and 0 <= _turn_idx < len(messages)):
                from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
                tail_count -= sum(
                    1 for m in messages[max(_turn_idx, len(messages) - tail_count):]
                    if isinstance(m, dict) and not m.get(_DB_PERSISTED_MARKER)
                    and not isinstance(m.get("_row_id"), int))
            # A tail dict stands for every row a repair retired into it (merged users, dropped orphan
            # tool rows): counted once, the oldest carried original stays compacted=1 beside its live
            # copy and is recalled twice. Only rows still active: a live list keeps the ids after an
            # earlier compaction archived them.
            from agent.agent_init_session import agent_interface
            from agent.compaction.persistence.store import ABSORBED_ROW_IDS, _positive_id
            store = agent_interface(agent)
            role_of = store.messages.message_role if store is not None else agent._session_db.get_message_role
            tail_count += len({
                r for m in _tail_held if isinstance(m, dict)
                for r in map(_positive_id, m.get(ABSORBED_ROW_IDS) or ())
                if r is not None and role_of(agent.session_id, r) is not None})
            persisted = compressed
            if verbatim_tail:
                # The kept exchanges are durable rows under the watermark, so the archive below covers
                # them too. Store them after the head in the same transaction, with the seam the caller
                # would build, and count their originals as carried duplicates like compress()'s tail.
                persisted = rejoin_compressed_head_and_tail(compressed, verbatim_tail)
                tail_count += len(verbatim_tail)
            from agent.compaction.persistence.store import commit_compaction, coverage_for_commit
            covered_ids, unresolved_held = (lease.covered_ids, []) if lease.covered_ids else coverage_for_commit(
                agent._session_db, agent.session_id, original_messages, verbatim_tail, persistence=store)
            commit_compaction(
                agent._session_db, store,
                agent.session_id, persisted, model_config_patch=dict(PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR),
                watermark=held_watermark(agent, lease.watermark, messages, verbatim_tail),
                lock_holder=lease.holder, tail_count=tail_count, carried_messages=carried_messages,
                covered_ids=covered_ids, unresolved_held=unresolved_held,
                system_prompt=new_system_prompt,
            )
            compressed = persisted
            split_status = "in_place_committed"
            # The gateway reads this to re-baseline transcript handling. Set with the commit, so a later
            # bookkeeping failure cannot hide a stored rewrite.
            compacted_in_place = True
            # compress() returned marker-swept copies; stamp them as persisted or the next
            # flush re-INSERTs the whole compacted transcript, doubling the live set. Reset
            # the flush identity set so next turn diffs against the COMPACTED transcript.
            # The verbatim tail is stamped as well: a seam fold drops its first row from
            # `compressed`, and the stamps tell the caller the tail is already in the list.
            stamp_db_persisted_markers([*compressed, *(verbatim_tail or ())])
            agent._flushed_db_message_ids = set()
            agent._last_flushed_db_idx = 0
            session_commit_succeeded = True
        except Exception as e:
            # archive_and_compact is atomic, so a raise before it returned leaves EVERY pre-compaction row
            # ``active = 1`` in state.db: nothing was archived and the compacted set was never inserted. But
            # ``compressed`` is the marker-swept output of compress() (_strip_persistence_markers, #57491) and the
            # post-commit ``stamp_db_persisted_markers`` never ran, so handing it back makes the next append-only
            # flush treat the whole compacted transcript as new and INSERT it ON TOP of the rows it was supposed to
            # replace (#99477: ~15 real turns stored as 3,814 rows). split_status is set immediately after commit,
            # so a committed compaction is never undone. The deepcopy keeps markers/identity and only the prune
            # runway rolls back (the full snapshot restore is for pre-commit cancels; telemetry keeps the failed
            # values). _db_flush_scan_prefix is intentionally NOT cleared: the scan is identity-based and the
            # deepcopy replaces every row.
            if split_status != "in_place_committed" and messages_before_compression is not None:
                messages[:] = copy.deepcopy(messages_before_compression)
                compressed = messages
                rolled_back = True
                made_progress = False
                _restore_prune_rearm_tokens(agent.context_compressor, attempt.snapshot)
            if split_status != "in_place_committed":
                # compress() counted this compaction before the commit: nothing was stored, so neither is it.
                _restore_compression_count(agent.context_compressor, attempt.snapshot)
            split_status = "failed_not_indexed"
            logger.warning("Session DB compaction commit failed: %s", e, exc_info=True)
            _arm_split_failure_cooldown(agent, e)
    return _CommitOutcome(
        compressed=compressed, commit_started_at=commit_started_at, split_status=split_status, session_commit_succeeded=session_commit_succeeded,
        compacted_in_place=compacted_in_place, made_progress=made_progress, rolled_back=rolled_back,
    )


@dataclasses.dataclass
class _SummaryPhase:
    """Outcome of the summary phase; ``abort_prompt`` set means hand ``messages`` back."""

    messages: list
    compressed: Any = None
    messages_before_compression: Optional[list] = None
    approx_tokens: Optional[int] = None
    pre_msg_count: int = 0
    abort_prompt: Optional[str] = None


def _run_summary_phase(
    agent: Any, messages: list, *, lease: _CompressionLease, checkpoint_required: bool,
    approx_tokens: Optional[int], focus_topic: Optional[str], force: bool, bypass_cooldown: bool,
    commit_fence: Optional[CompressionCommitFence], hard_cancel_event: Any, system_message: str,
    attempt: _Attempt, lifecycle: CompactionLifecycle, fresh_summary: bool = False,
) -> _SummaryPhase:
    """Gather memory context and run the summarizer.
    A hard cancel restores the compressor snapshot + live list, records a stall backoff while the lease is
    still held, and aborts; any other failure restores the live list, releases the lease and re-raises."""
    pre_msg_count = len(messages)
    _activity_heartbeat: Optional[_CompressionActivityHeartbeat] = None
    messages_before_compression = None

    def _stop_heartbeat(desc: str) -> None:
        nonlocal _activity_heartbeat
        if _activity_heartbeat is not None:
            _activity_heartbeat.stop(desc)
            _activity_heartbeat = None

    try:
        lease.start_refresher()
        memory_context = _pre_compress_memory_context(agent, messages, checkpoint_required)
        compress_fn, compress_kwargs = _resolve_compress_call(
            agent, approx_tokens=approx_tokens, focus_topic=focus_topic, force=force, memory_context=memory_context,
            bypass_cooldown=bypass_cooldown, fresh_summary=fresh_summary,
        )
        messages_before_compression = copy.deepcopy(messages)
        _activity_heartbeat = _CompressionActivityHeartbeat(
            agent, commit_fence=commit_fence, emit_client_status=lease.status_emitted,
            persist_activity=compaction_persists_session_activity(agent, attempt.seed.get("trigger_source"))).start()
        # Start this attempt's telemetry clean (#118580) only now, under the lease: done at entry, a call that stops
        # at a gate or the lease erased a running attempt's record and seed.
        _compressor = agent.context_compressor
        with contextlib.suppress(Exception):
            _compressor._last_compression_telemetry = None
        with contextlib.suppress(Exception):
            _compressor._active_compression_telemetry = None
        with contextlib.suppress(Exception):
            _compressor._compression_telemetry_seed = dict(attempt.seed)
        lifecycle.engine_attempt = start_engine_attempt(
            agent, messages, attempt_id=attempt.seed["attempt_id"], trigger=attempt.seed["trigger_source"],
            approx_tokens=approx_tokens, focus_topic=focus_topic)
        if not bypass_cooldown and attempt.seed["trigger_source"] != "gateway_hygiene":
            # Overflow recovery and the gateway's message limit need fewer rows; a server checkpoint keeps them
            # all. After a rejected request its own request would also carry the history that was just refused.
            compress_fn = wrap_compress_with_native_manual(
                agent, compress_fn, system_message=system_message, force=force, focus_topic=focus_topic,
                check_stale=_raise_if_stale_attempt)
        compressed = _run_summary_dispatch(
            agent, messages, compress_fn,
            compress_kwargs, commit_fence=commit_fence, attempt_generation=attempt.generation, hard_cancel_event=hard_cancel_event, snapshot=messages_before_compression, attempt=attempt)
    except AuxiliaryExplicitCancellation:
        try:
            attempt.restore_compressor(agent.context_compressor)
        except BaseException as _rollback_exc:
            # Compensation failure must surface, but it must not strand the
            # session lease or retain an in-memory transcript mutation.
            _restore_messages_snapshot(messages, messages_before_compression)
            _stop_heartbeat("context compression rollback failed")
            lease.release()
            _emit_aborted_attempt_telemetry(
                agent, attempt.started_at, f"rollback:{type(_rollback_exc).__name__}", attempt.seed
            )
            raise
        _restore_messages_snapshot(messages, messages_before_compression)
        # Record after restore so rollback cannot wipe a stall backoff, and
        # while the lease is still held so the next turn cannot race it.
        _stall_backoff = _record_stall_interrupted_backoff(
            agent, commit_fence=commit_fence, started_at=attempt.started_at, messages=messages,
            approx_tokens=approx_tokens,
        )
        _stop_heartbeat("context compression cancelled")
        lease.release()
        # Only the user's stop is ``explicit_interrupt`` (counted skipped); a host timeout cancels the fence
        # without setting the stop event, and that is a real failure (hygiene 30 s budget, 600 s ceiling).
        _host_cancel = commit_fence is not None and commit_fence.is_cancelled and not (
            hard_cancel_event is not None and hard_cancel_event.is_set()
        )
        _emit_aborted_attempt_telemetry(
            agent, attempt.started_at,
            STALL_INTERRUPTED_FAILURE_CLASS if _stall_backoff
            else "commit_fence_cancelled" if _host_cancel else "explicit_interrupt", attempt.seed,
        )
        return _SummaryPhase(messages=messages, abort_prompt=_existing_system_prompt(agent, system_message))
    except BaseException as _compress_exc:
        _restore_messages_snapshot(messages, messages_before_compression)
        _stop_heartbeat("context compression failed")
        lease.release()
        _emit_aborted_attempt_telemetry(
            agent, attempt.started_at, f"exception:{error_type_name(_compress_exc)}", attempt.seed
        )
        raise
    finally:
        _stop_heartbeat("context compression completed")
    return _SummaryPhase(
        messages=messages, compressed=compressed, messages_before_compression=messages_before_compression,
        approx_tokens=approx_tokens, pre_msg_count=pre_msg_count,
    )


@dataclasses.dataclass
class _Attempt:
    """Per-attempt ownership state threaded through the compress_context phases."""

    snapshot: dict
    generation: int
    started_at: float
    # This attempt's id, start session and trigger. Its emits pass it explicitly: the agent's copy is replaced
    # when a stall fallback begins while this attempt is still unwinding.
    seed: dict[str, Any]
    probe_token: str = ""
    probe_release: Callable[[], None] | None = None
    durable_cooldown_authoritative: Optional[bool] = None
    durable_cooldown_state: Optional[dict[str, Any]] = None
    selected_in_place: bool = False  # this attempt's selected candidate is the engine's own in-place list

    def probe_superseded(self, compressor: Any) -> bool:
        """A slow provider call can outlive a probe, even without a newer local attempt."""
        if not self.probe_token:
            return False
        if compressor is None:
            return True
        with _compressor_attempt_serial_lock(compressor):
            if _probe_is_current(compressor, self.probe_token):
                return False
        # Undo uncommitted summary bookkeeping. The replacement owns the
        # breaker and cooldown now, so never replay those from our snapshot.
        guards = {"_ineffective_compression_count", "_anti_thrash_recovery_deadline", "_fallback_compression_streak",
                  *_COMPRESSOR_COOLDOWN_STATE_FIELDS}
        _restore_compressor_attempt_state(
            compressor, {key: value for key, value in self.snapshot.items() if key not in guards},
            attempt_generation=self.generation,
        )
        return True

    def restore_compressor(self, compressor: Any) -> None:
        """Roll the compressor back to this attempt's snapshot (durable cooldown included)."""
        _restore_compressor_attempt_state(
            compressor, self.snapshot, durable_cooldown_authoritative=self.durable_cooldown_authoritative,
            durable_cooldown_state=self.durable_cooldown_state, attempt_generation=self.generation,
        )


def _begin_compression_attempt(
    agent: Any, *, force: bool, defer_notification: bool, trigger: Optional[str] = None,
    approx_tokens: Optional[int] = None, overflow_reason: Optional[str] = None,
) -> _Attempt:
    """Snapshot + claim the compressor, reset per-attempt agent signals, build this attempt's telemetry seed
    (written to the compressor only at dispatch, in ``_run_summary_phase``).
    The claim stops a late-unwinding sibling (stall-fallback overlap) from restoring its snapshot over ours or
    clearing our cancellation consult. Signals are cleared at the VERY TOP, before codex/breaker
    early-returns, so a stale value cannot make a later no-op look like lock contention;
    ``_last_compression_attempt_in_place=None`` means aborted/no boundary for
    ``conversation_history_after_compression()``."""
    snapshot = _snapshot_compressor_attempt_state(agent.context_compressor)
    generation = _claim_compressor_attempt(agent.context_compressor)
    if defer_notification and isinstance(pending_engine_notice(agent), DeferredEngineNotice):
        raise RuntimeError("a compression notification is already pending")
    agent._last_compression_attempt_recorded = True
    agent._last_compression_attempt_in_place = None
    agent._last_compression_outcome = None
    agent._compression_skipped_due_to_lock = None
    # Clear before early returns so breaker and Codex skips never inherit a lock holder (#58630, #69853).
    # The second reset before acquisition is intentionally idempotent (#49874).
    # Transient-block signal (#97488): cleared with the same per-attempt rule; set by the breaker gates
    # below when a TRANSIENT guard (cooldown / structural backoff) no-ops this pass.
    agent._compression_blocked_transient = None
    started_at = time.monotonic()
    attempt_id = uuid.uuid4().hex
    trigger = trigger or ("manual" if force else "auto")
    seed = {
        "attempt_id": attempt_id, "session_id": agent.session_id or "", "trigger_source": trigger,
        "overflow_reason": overflow_reason,
    }
    with contextlib.suppress(Exception):
        agent._compression_attempt_id = attempt_id
        from hermes_cli.observability.shared_metrics_events import begin_compression_attempt

        _engine = agent.context_compressor
        begin_compression_attempt(
            trigger, approx_tokens or (_engine.last_prompt_tokens if isinstance(_engine, ContextEngine) else None))
    return _Attempt(snapshot, generation, started_at, seed)


def _route_codex_compaction(
    agent: Any, messages: list, system_message: str, *, commit_fence: Optional[CompressionCommitFence],
    attempt: _Attempt, approx_tokens: Optional[int], task_id: str, force: bool,
) -> tuple[list, str]:
    """Codex owns the real thread: run its own compact under the commit fence bracket."""
    if commit_fence is not None and not commit_fence.begin_commit(_hard_cancel_event(agent)):
        attempt.restore_compressor(agent.context_compressor)
        _emit_bypassed_attempt_telemetry(
            agent, attempt.started_at, commit_status="aborted", failure_class="commit_fence_cancelled",
            approx_tokens=approx_tokens, route="codex_app_server", attempt_seed=attempt.seed,
        )
        return messages, _existing_system_prompt(agent, system_message)
    try:
        return _compress_context_via_codex_app_server(
            agent, messages, system_message, approx_tokens=approx_tokens, task_id=task_id, force=force,
            started_at=attempt.started_at, attempt_seed=attempt.seed,
        )
    finally:
        if commit_fence is not None:
            commit_fence.finish_commit()


def _refresh_main_credential(agent: Any) -> None:
    """Re-resolve a rotating Anthropic OAuth token, then hand the compressor the agent's live key (#138469)."""
    if agent.api_mode == "anthropic_messages":
        with _swallow("pre-compression credential refresh failed: %s"):
            agent._try_refresh_anthropic_client_credentials()
    if isinstance(compressor := agent.context_compressor, PreparedEngine):
        compressor.adopt_main_credential(agent)


def _announce_compression_start(
    agent: Any, *, message_count: int, approx_tokens: Optional[int], focus_topic: Optional[str], force: bool,
    deferred: bool,
) -> CompactionLifecycle:
    """Log the attempt, emit the (engine-customisable) compacting status, return the lifecycle."""
    logger.info(
        "context compression started: session=%s messages=%d tokens=~%s model=%s focus=%r", agent.session_id or "none",
        message_count, f"{approx_tokens:,}" if approx_tokens else "unknown", agent.model, focus_topic,
    )
    status = COMPACTION_STATUS
    if not force:
        status = automatic_compaction_status_message(
            agent.context_compressor, phase="compress", default_message=status, approx_tokens=approx_tokens,
            message_count=message_count, model=agent.model, focus_topic=focus_topic,
        )
    if status:
        agent._emit_status(status)
    return CompactionLifecycle(agent, bool(status), deferred=deferred, emit_done=lambda: _emit_compaction_done(agent))


def _forget_reads_if_adopted(agent: Any, task_id: Any, held: list, adopted: list) -> list:
    """``adopted``; a history compacted elsewhere may have summarized earlier reads away, so a reread returns them."""
    if adopted is not held:
        _reset_read_dedup_caches(task_id, session_id=agent.session_id or "", agent=agent, messages=adopted)
    return adopted


def _emit_gate_skip(agent: Any, attempt: _Attempt, approx_tokens: Optional[int], reason: str) -> None:
    if reason == "commit_fence_cancelled":
        _emit_aborted_attempt_telemetry(agent, attempt.started_at, reason, attempt.seed)
    else:
        _emit_blocked_attempt_telemetry(agent, attempt.started_at, approx_tokens, attempt.seed, reason)


def _summary_admitted_under_lease(
    agent: Any, *, attempt: _Attempt, commit_fence: Optional[CompressionCommitFence],
    approx_tokens: Optional[int], force: bool, bypass_cooldown: bool,
) -> bool:
    """Recheck durable guards and capture the cooldown state required for rollback."""
    attempt.durable_cooldown_authoritative, attempt.durable_cooldown_state = (
        _capture_authoritative_cooldown_under_lease(agent.context_compressor, attempt.snapshot)
    )
    if attempt.durable_cooldown_authoritative is False:
        # A manual attempt could clear an unknown newer row before cancellation restores it.
        _emit_bypassed_attempt_telemetry(
            agent, attempt.started_at, commit_status="aborted", failure_class="cooldown_state_unreadable",
            approx_tokens=approx_tokens, attempt_seed=attempt.seed,
        )
        return False
    reason = _check_gate_and_register_probe(
        agent, commit_fence, attempt, force=force, bypass_cooldown=bypass_cooldown, under_lease=True,
    )
    if reason:
        _emit_gate_skip(agent, attempt, approx_tokens, reason)
    return reason is None


def compress_context(
    agent: Any, messages: list, system_message: str, *, approx_tokens: Optional[int] = None,
    task_id: str = "default", focus_topic: Optional[str] = None, force: bool = False,
    bypass_cooldown: bool = False, defer_context_engine_notification: bool = False,
    commit_fence: Optional[CompressionCommitFence] = None, verbatim_tail: Optional[list] = None,
    trigger: Optional[str] = None, snapshot_is_current: Optional[Callable[[], bool]] = None,
    overflow_reason: Optional[str] = None,
) -> tuple[list, str]:
    """Compress conversation context and split the session in SQLite.
    ``force`` (manual /compress) clears the summary-failure cooldown; ``bypass_cooldown`` (provider-proven
    overflow) skips it once, breakers still apply. ``commit_fence`` stops a timed-out worker mutating session
    state. Returns ``(messages, system_prompt)``; on abort input is unchanged, NOT split.

    Args: agent: The owning :class:`AIAgent`. messages: Current message history (will be summarised).
    system_message: Current system prompt; used when compression needs a rebuilt cached prompt.
    approx_tokens: Pre-compression token estimate, logged for ops. task_id: Tool task scope (used for
    clearing file-read dedup state). focus_topic: Optional focus string for guided compression — the
    summariser will prioritise preserving information related to this topic. Inspired by Claude Code's
    ``/compact <focus>``. force: If True, bypass any active summary-failure cooldown. Set by the manual
    ``/compress`` slash command so users can retry immediately after an auto-compress abort. Auto-compress
    callers use the default ``False``. bypass_cooldown: If True, the automatic breaker gates ignore ONLY the
    summary-failure cooldown for this attempt (#100661). Set by the provider-proven overflow recovery path:
    the provider already rejected the request, so deferring until the cooldown lapses wedges the session.
    Unlike ``force`` it does not clear the cooldown, and the ineffective/structural breakers still apply; a
    failed attempt records its cooldown normally. defer_context_engine_notification: Delay the existing
    context-engine hook until a manual host commits its outer history transaction. commit_fence: Optional
    cooperative fence for executor callers that may time out. It prevents a late worker from mutating
    session state after its caller has moved on. verbatim_tail: The exchanges ``/compress here N`` keeps
    after ``messages``; an in-place commit stores them after the compacted head and returns head + tail.
    trigger: Why this attempt runs (``"overflow"``, ``"pre_api"``, ``"post_tool"``, ``"idle"``, ...); defaults
    to manual/auto from ``force``. Feeds attempt telemetry only; shared metrics bucket it coarsely.
    snapshot_is_current: Optional host snapshot validation after durable lease admission. This protects
    edits completed before admission; it is not a substitute for the host's final publication fence.
    overflow_reason: The error classifier's reason for the provider rejection an ``"overflow"`` attempt
    recovers from (``"context_overflow"``, ``"payload_too_large"``, ``"long_context_tier"``). Telemetry only.
    """
    attempt = _begin_compression_attempt(
        agent, force=force, defer_notification=defer_context_engine_notification, trigger=trigger,
        approx_tokens=approx_tokens, overflow_reason=overflow_reason,
    )

    # Codex owns the real thread; route compaction to its own compact (config
    # compression.codex_app_server_auto). Memory handoff is Hermes-only: no native
    # summary prompt to inject into. `is True`: MagicMock attributes are truthy.
    checkpoint_required = agent.compression_checkpoint_required is True
    if agent.api_mode == "codex_app_server":
        if checkpoint_required:
            blocked = _checkpoint_blocked(
                "codex_app_server owns the authoritative thread and does not expose a truthful pre-compaction transcript boundary"
            )
            _emit_bypassed_attempt_telemetry(
                agent, attempt.started_at, commit_status="aborted", failure_class=f"exception:{type(blocked).__name__}",
                approx_tokens=approx_tokens, route="codex_app_server", attempt_seed=attempt.seed,
            )
            raise blocked
        return _route_codex_compaction(
            agent, messages, system_message, commit_fence=commit_fence, attempt=attempt, approx_tokens=approx_tokens,
            task_id=task_id, force=force,
        )

    keep_probe = False
    try:
        block_reason = _check_gate_and_register_probe(
            agent, commit_fence, attempt, force=force, bypass_cooldown=bypass_cooldown,
        )
        if block_reason:
            _emit_gate_skip(agent, attempt, approx_tokens, block_reason)
            return messages, _existing_system_prompt(agent, system_message)
        _pre_msg_count = len(messages)
        # Announce BEFORE the lazy feasibility probe: its live catalog / provider lookups are
        # network-bound (connect timeouts stack up through proxies), and until this status lands
        # the Desktop working row is a bare spinner with no "Summarizing thread" label (#111294).
        lifecycle = _announce_compression_start(
            agent, message_count=_pre_msg_count, approx_tokens=approx_tokens, focus_topic=focus_topic, force=force,
            deferred=defer_context_engine_notification,
        )
        # After the announce: an expired token's refresh is a blocking network call. Before the probe and summary call.
        _refresh_main_credential(agent)
        # Lazy feasibility probe (~400ms cold) on first attempt, not __init__; it sets
        # _compression_warning so status replay still surfaces the warning. Marked checked
        # only after the probe completes (transient failures are swallowed inside). A hard
        # rejection propagates; retire the announced phase first so the client is not left compacting.
        try:
            lazy_compression_feasibility_check(agent)
        except Exception:
            lifecycle.complete(force_terminal=True)
            raise
        lease, _abort_prompt = _acquire_compression_lease(
            agent, commit_fence=commit_fence, lifecycle=lifecycle, system_message=system_message,
            approx_tokens=approx_tokens, attempt=attempt,
        )
        if lease is None:
            return messages, _abort_prompt if _abort_prompt is not None else system_message
        _rows_known = _cover_unseen_rows(agent, lease, messages)
        lease.attest_in_place_fenced()

        # Publish the holder-qualified release hook before a timeout can win the
        # fence. If no durable lock was acquired there is no hook to publish.
        lease.finish_lock_setup()
        try:
            current = snapshot_is_current is None or snapshot_is_current()
        except BaseException:
            lease.release()
            raise
        # A parent an older worker already closed by compression is never compacted: adopt its live continuation.
        _adopted = current and _adopt_if_parent_rotated(
            agent, lease, messages, system_message, attempt=attempt, approx_tokens=approx_tokens)
        if _adopted:
            _forget_reads_if_adopted(agent, task_id, messages, _adopted[0])
            return _adopted
        # A contender queued behind a committed compaction holds pre-commit history (#134239).
        if not (current and _rows_known) or held_history_predates_commit(
                lease.sid, messages, verbatim_tail, persistence=lease.store):
            _emit_aborted_attempt_telemetry(agent, attempt.started_at, "snapshot_stale", attempt.seed)
            adopted = _forget_reads_if_adopted(agent, task_id, messages, release_to_committed_history(agent, lease, messages))
            return adopted, _existing_system_prompt(agent, system_message)

        if not _summary_admitted_under_lease(
            agent, attempt=attempt, commit_fence=commit_fence, approx_tokens=approx_tokens,
            force=force, bypass_cooldown=bypass_cooldown,
        ):
            lease.release()
            return messages, _existing_system_prompt(agent, system_message)

        # Stop and timeout must cancel the commit fence and free the pool slot even if the provider
        # stream outlives this call (#23975). Use the explicit event, not racy message fields.
        _hard_cancel = _hard_cancel_event(agent)
        # Every exit but the commit's leaves the chat as it was.
        agent._last_compression_outcome = CompressionOutcome("unchanged")
        phase = _run_summary_phase(
            agent, messages, lease=lease, checkpoint_required=checkpoint_required,
            approx_tokens=approx_tokens, focus_topic=focus_topic, force=force, bypass_cooldown=bypass_cooldown,
            commit_fence=commit_fence, hard_cancel_event=_hard_cancel, system_message=system_message, attempt=attempt,
            lifecycle=lifecycle, fresh_summary=bool(verbatim_tail),  # ``here N`` picked its boundary: write its summary, splice no prepared one
        )
        if phase.abort_prompt is not None:
            return phase.messages, phase.abort_prompt
        messages, compressed = phase.messages, phase.compressed
        messages_before_compression = phase.messages_before_compression
        approx_tokens, _pre_msg_count = phase.approx_tokens, phase.pre_msg_count
        effect_messages_before = _snapshot_compression_effect_input(messages_before_compression, verbatim_tail)
        _commit_fence_entered = False
        try:
            # Capture the verdict before boundary callbacks reset compressor fields on rebind.
            _builtin = _builtin_compressor(agent.context_compressor)
            _compression_made_progress, _compression_used_fallback, _compression_feasibility_skip = (
                (bool(_builtin._last_compression_made_progress), bool(_builtin._last_summary_fallback_used),
                 bool(_builtin._last_feasibility_skip)) if _builtin is not None else (False, False, False)
            )
            if _candidate_rejected(
                agent, compressed, messages, messages_before_compression, attempt=attempt, commit_fence=commit_fence,
            ):
                # Engines may mutate their input in place; a refused candidate must not leak that mutation.
                _restore_messages_snapshot(messages, messages_before_compression)
                return messages, _existing_system_prompt(agent, system_message)
            if commit_fence is not None:
                _commit_fence_entered = commit_fence.begin_commit(_hard_cancel)
                if not _commit_fence_entered:
                    attempt.restore_compressor(agent.context_compressor)
                    _restore_messages_snapshot(messages, messages_before_compression)
                    logger.info(
                        "Compression commit cancelled before session mutation (session=%s).", agent.session_id or "none"
                    )
                    agent._last_compaction_in_place = False
                    _stall_backoff = _record_stall_interrupted_backoff(
                        agent, commit_fence=commit_fence, started_at=attempt.started_at, messages=messages,
                        approx_tokens=approx_tokens,
                    )
                    _existing_sp = _existing_system_prompt(agent, system_message)
                    _emit_aborted_attempt_telemetry(
                        agent, attempt.started_at,
                        STALL_INTERRUPTED_FAILURE_CLASS if _stall_backoff else "commit_fence_cancelled", attempt.seed,
                    )
                    return messages, _existing_sp
            committed_outcome = CompressionOutcome.committed(agent.context_compressor)
            _warn_summary_or_aux_fallback(agent)
            # A just-delivered reply the engine folded away must stay live or the
            # next render drops it from the surface (#118900). It runs FIRST: the
            # todo fold rewrites the trailing user row, and both later passes place themselves around the tail, so the
            # reply has to be back in its chronological slot before they look.
            # `/compress here N` hands only the HEAD in as `messages` and carries the kept tail
            # separately: the head's last assistant is an OLD reply the user explicitly asked to
            # fold, not the just-delivered one (which lives in the verbatim tail), so the guard
            # must not undo the compression it was asked for.
            # The re-anchor sizes the candidate for its shrink check, so an unmeasurable row is refused here exactly as
            # the anti-growth guard below would refuse it.
            try:
                reinserted_reply = None if verbatim_tail else _ensure_compressed_keeps_last_assistant_reply(
                    messages, compressed, session_id=agent.session_id, agent=agent, system_message=system_message,
                )
            except Exception as e:
                logger.warning("Compression candidate not measurable (session=%s)", agent.session_id or "none", exc_info=True)
                _refuse_unmeasurable_candidate(agent, e, attempt=attempt)
                _restore_messages_snapshot(messages, messages_before_compression)
                return messages, _existing_system_prompt(agent, system_message)
            if reinserted_reply is not None:
                logger.info(
                    "Compression: engine folded away the just-delivered assistant reply; reinserted it into the "
                    "active set (session=%s).", agent.session_id or "none",
                )
            _fold_todo_snapshot(agent, compressed)
            _ensure_compressed_has_user_turn(messages, compressed)
            # Admit BEFORE the rebuild: it reloads memory, tools and plugin sections, and a refusal persists none
            # of it, so the running prompt would change once and then revert when the session is reopened.
            compressed, tail_tagged_ids = _salvage_or_refuse_grown_transcript(
                agent, messages, compressed, messages_before_compression, attempt=attempt)
            if compressed is None:
                _restore_messages_snapshot(messages, messages_before_compression)
                return messages, _existing_system_prompt(agent, system_message)
            request_state = RequestState(agent)
            new_system_prompt = _rebuild_system_prompt_at_boundary(agent, system_message, request_state.tool_refresh)
            drop_superseded_notes(agent, compressed)
            commit = _commit_compaction(
                agent, messages, compressed, lease=lease, new_system_prompt=new_system_prompt,
                tail_tagged_ids=tail_tagged_ids, messages_before_compression=messages_before_compression, made_progress=_compression_made_progress,
                attempt=attempt, verbatim_tail=verbatim_tail,
                # The reinserted copy keeps the original's _row_id/timestamp (production flush stamps
                # both); carry exactly that one row so the commit rewinds the durable original instead
                # of archiving it compacted=1 next to a fresh twin (display would show it twice). The
                # todo fold / user-anchor rows above keep their own class and are not carried.
                carried_messages=reinserted_reply,
            )
            keep_probe = commit.compacted_in_place or commit.split_status == "not_applicable"
            new_system_prompt = request_state.settle(commit.rolled_back, new_system_prompt, system_message)
            compressed = publish_selected_candidate(messages, commit.compressed, attempt.selected_in_place)  # the one write
            split_status = commit.split_status
            _compressed_est = _finish_compaction_boundary(
                agent, compressed, new_system_prompt=new_system_prompt, compacted_in_place=commit.compacted_in_place,
                session_commit_succeeded=commit.session_commit_succeeded,
                defer_context_engine_notification=defer_context_engine_notification,
                compression_made_progress=commit.made_progress, compression_used_fallback=_compression_used_fallback,
                compression_feasibility_skip=_compression_feasibility_skip,
            )
            logger.info(
                "context compression done: session=%s messages=%d->%d rough_tokens=~%s awaiting_real_usage=true",
                agent.session_id or "none", _pre_msg_count, len(compressed), f"{_compressed_est:,}",
            )
            lifecycle.commit_status = (
                "committed" if split_status in {"not_applicable", "in_place_committed"} else "aborted"
            )
            # A rewrite that survived a later bookkeeping failure is still what the model sees: count it as saved.
            rewritten = commit.compacted_in_place or compressed is not messages
            lifecycle.history_kept = bool(rewritten or lifecycle.commit_status == "committed")
            agent._last_compression_outcome = (
                committed_outcome if lifecycle.history_kept else CompressionOutcome("commit_failed"))
            if lifecycle.history_kept:
                from agent.compaction.turn.preflight_flow import note_overflow_progress

                note_overflow_progress(agent)  # every committed compaction, whichever path asked for it
                # Every signed block the kept rows carry was bound to the prefix this compaction replaced;
                # `/compress here N` keeps its verbatim tail outside `compressed` until the caller rejoins it.
                retire_thinking_at_compaction(agent, [*compressed, *(verbatim_tail or ())])
                _reset_read_dedup_caches(task_id, session_id=agent.session_id or "", agent=agent, messages=compressed)
                with contextlib.suppress(Exception):
                    from tools.vision_tools_history_budget import forget_compacted_attachments
                    forget_compacted_attachments(compressed)
                _record_committed_attempt_effect(agent, effect_messages_before, compressed, verbatim_tail, split_status)
                refresh_if_seeded(agent)
            _emit_compression_attempt_telemetry(
                agent, started_at=attempt.started_at, commit_status=lifecycle.commit_status, split_status=split_status,
                failure_class=("session_split_failed" if split_status in {"failed_not_indexed", "aborted"} else None),
                commit_started_at=commit.commit_started_at, attempt_seed=attempt.seed, history_rewritten=rewritten,
            )
            return compressed, new_system_prompt
        finally:
            # Release the lock after boundary bookkeeping so a waking contender sees the committed history.
            try:
                lease.release()
            finally:
                if _commit_fence_entered:
                    commit_fence.finish_commit()
    finally:
        _clear_probe_release(commit_fence, attempt.probe_release)
        if attempt.probe_release is not None and not keep_probe:
            attempt.probe_release()


__all__ = [
    "COMPACTION_DONE_STATUS",
    "COMPACTION_HEARTBEAT_STATUS",
    "COMPACTION_STATUS",
    "COMPACTION_STATUS_MARKER",
    "check_compression_model_feasibility",
    "compaction_status_kind",
    "compress_context",
    "is_compaction_progress_status",
    "replay_compression_warning",
]
