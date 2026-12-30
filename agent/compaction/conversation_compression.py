"""Context compression: feasibility probe, warning replay, compress, image fix.

Thread-safety contract for extension points: with ``compression.context_timeout_seconds > 0`` (default) the
whole pass, context engines and memory providers included, runs on a pooled daemon thread. Calls may arrive
on any pooled thread (never rely on thread-affinity/locals); the message list is a private deep snapshot
(in-place mutation is invisible to the live conversation unless the pass commits); state is published ONLY
on an admitted :class:`CompressionCommitFence` commit (work still running after a host timeout is discarded);
one pass per session at a time (durable lock) but sessions run concurrently, so shared engines must be thread-safe.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import functools
import inspect
import logging
import os
import sys
import threading
import time
import uuid
from typing import Any, Callable, Literal, Optional, assert_never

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
    _claim_compressor_attempt, _mark_compressor_working_attempt, _raise_if_stale_attempt,
    _working_attempt_is_current, _install_compression_cancelled_check, _clear_compression_cancelled_check_if_owner,
    _restore_compressor_attempt_state, _compressor_attempt_is_current, _compressor_attempt_serial_lock,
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

# Cooldown armed when a compaction commit fails (session_split_failed, #97948 symptom B). Usually a transient lease/DB
# condition, so it is the FIRST timeout-ladder rung (60s), not the 600s summary-provider cooldown.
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


# Bounded admission for the shared compress-timeout pool (#76354 review F6). The executor's own queue is unbounded: a job
# queued behind wedged workers would wait out its whole timeout and then run stale. So admission is capped at the worker
# count and fails fast (the conversation continues uncompressed). A slot frees through the future's done-callback; a
# worker that never returns loses its slot for the process lifetime.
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
    if isinstance(compressor, DurableStateMixin):
        refreshes.append(("_load_fallback_compression_streak", compressor._load_fallback_compression_streak))
    if isinstance(compressor, ContextCompressor):
        refreshes.append(("_load_ineffective_compression_count", compressor._load_ineffective_compression_count))
    for method_name, refresh in refreshes:
        try:
            refresh()
        except Exception as exc:
            logger.debug("compression guard refresh failed (%s): %s", method_name, exc)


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


def _automatic_compression_gate_blocks(agent: Any, bypass_cooldown: bool, *, include_cooldown: bool = True) -> Optional[str]:
    """Publish and return the block reason, if any. Bypassing cooldown never bypasses unread rows."""
    if vars(agent).get("_compaction_put_off") is True:
        agent._compression_blocked_transient = UNREAD_ROWS_BLOCK
        return UNREAD_ROWS_BLOCK
    compressor = agent.context_compressor
    _refresh_persisted_compression_guards(compressor, include_cooldown=include_cooldown)
    if not isinstance(compressor, CooldownEngine):  # engines without the breaker are never blocked
        return None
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


def compression_blocked_transiently(agent: Any) -> bool:
    """Type-pinned read of the transient-block signal: an automatic pass no-oped on a TRANSIENT guard
    (summary-failure cooldown or structural backoff).
    Consumers must defer, not count it toward ``compression_exhausted``, or an overflow auto-reset wipes a session
    that was merely cooling down (#97488). The permanent ``ineffective`` breaker never sets it: a genuinely
    incompressible session must still be able to exhaust."""
    _sig = agent._compression_blocked_transient
    return isinstance(_sig, str) and bool(_sig)


def _mark_compression_blocked_transient(agent: Any, compressor: Any, reason: str) -> None:
    """Publish the transient-block signal when the active guard is transient.
    ``reason`` comes from ``_compression_block_reason``: ``cooldown:*`` and ``structural_backoff:*`` are
    transient; ``ineffective`` stays unmarked."""
    if reason.startswith(("cooldown", "structural_backoff")):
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


@dataclasses.dataclass
class _Attempt:
    """Per-attempt ownership state threaded through the compress_context phases."""

    snapshot: dict
    generation: int
    started_at: float
    # This attempt's id, start session and trigger. Its emits pass it explicitly: the agent's copy is replaced
    # when a stall fallback begins while this attempt is still unwinding.
    seed: dict[str, Any]
    durable_cooldown_authoritative: Optional[bool] = None
    durable_cooldown_state: Optional[dict[str, Any]] = None
    selected_in_place: bool = False  # this attempt's selected candidate is the engine's own in-place list

    def settle_prepared(self, compressor: Any, commit: _CommitOutcome, deferred: bool) -> None:
        if commit.rolled_back:
            self.restore_prepared_head(compressor)
        elif commit.split_status == "not_applicable" and not deferred:
            builtin = _builtin_compressor(compressor)
            if builtin is not None and builtin.prepared_compaction is not None:
                builtin.prepared_compaction.consumed()  # in-memory only, no durable boundary notification

    def restore_prepared_head(self, compressor: Any, *, would_grow: bool = False) -> None:
        # A refused splice must not decay protect_first_n on retry. Keep the refusal's telemetry and backoff.
        builtin = _builtin_compressor(compressor)
        state = builtin.prepared_compaction if builtin is not None else None
        if state is not None and state.spliced_attempt_id == self.seed["attempt_id"]:
            with _compressor_attempt_serial_lock(compressor):
                if _compressor_attempt_is_current(compressor, self.generation):
                    _restore_compression_count(compressor, self.snapshot)
                    builtin._previous_summary = self.snapshot.get("_previous_summary")
                    builtin._summary_has_user_turn = self.snapshot.get("_summary_has_user_turn")
                    if would_grow:
                        state.discard("splice grew transcript", "would_grow")

    def restore_compressor(self, compressor: Any) -> None:
        """Roll the compressor back to this attempt's snapshot (durable cooldown included)."""
        _restore_compressor_attempt_state(
            compressor, self.snapshot, durable_cooldown_authoritative=self.durable_cooldown_authoritative,
            durable_cooldown_state=self.durable_cooldown_state, attempt_generation=self.generation,
        )

    def emit_aborted(self, agent: Any, failure_class: Optional[str]) -> None:
        _emit_aborted_attempt_telemetry(agent, self.started_at, failure_class, self.seed)


@dataclasses.dataclass(frozen=True, slots=True)
class _Request:
    """The inputs of one ``compress_context`` call, fixed for the whole pass."""

    agent: Any
    system_message: str
    attempt: _Attempt
    approx_tokens: Optional[int]
    task_id: str
    focus_topic: Optional[str]
    force: bool
    bypass_cooldown: bool
    defer_notification: bool
    commit_fence: Optional[CompressionCommitFence]
    verbatim_tail: Optional[list]

    def unchanged(self, messages: list) -> tuple[list, str]:
        """The ``compress_context`` result of a pass that leaves the chat as it was."""
        return messages, _existing_system_prompt(self.agent, self.system_message)

    def emit_bypassed(self, failure_class: str, *, route: str = "hermes") -> None:
        _emit_bypassed_attempt_telemetry(
            self.agent, self.attempt.started_at, commit_status="aborted", failure_class=failure_class,
            approx_tokens=self.approx_tokens, route=route, attempt_seed=self.attempt.seed,
        )

    def record_stall_backoff(self, messages: list) -> bool:
        return _record_stall_interrupted_backoff(
            self.agent, commit_fence=self.commit_fence, started_at=self.attempt.started_at, messages=messages,
            approx_tokens=self.approx_tokens, attempt_generation=self.attempt.generation,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class _SatOut:
    """This pass stops here and hands the input messages back with ``prompt``."""

    prompt: str


@dataclasses.dataclass(frozen=True, slots=True)
class _Candidate:
    """The summarizer's output, and the deep snapshot of the input it was made from."""

    rows: list
    before: list


@dataclasses.dataclass(frozen=True, slots=True)
class _Admitted:
    """A candidate that passed every refusal gate, as it will be stored."""

    rows: list
    tail_ids: set[int]  # ``id()`` of each row the compressor carried over verbatim
    reinserted_reply: Optional[list]
    outcome: CompressionOutcome


@dataclasses.dataclass(frozen=True, slots=True)
class _CommitOutcome:
    """Result of the SessionDB in-place commit phase."""

    rows: list
    started_at: float
    split_status: Literal["not_applicable", "in_place_committed", "failed_not_indexed"]
    stored: bool = False  # True with "failed_not_indexed" when only the bookkeeping after the write failed

    @property
    def failed(self) -> bool:
        return self.split_status == "failed_not_indexed"

    @property
    def rolled_back(self) -> bool:
        """Nothing was stored: the caller restores the prompt and tools."""
        return self.failed and not self.stored


def _abort_lease(req: _Request, lifecycle: CompactionLifecycle, failure_class: str) -> _SatOut:
    """Sit out without a lease: prompt, aborted telemetry, terminal status edge."""
    prompt = _existing_system_prompt(req.agent, req.system_message)
    req.attempt.emit_aborted(req.agent, failure_class)
    lifecycle.complete(force_terminal=True)
    return _SatOut(prompt)


def _capture_start_watermark(lease: _CompressionLease, commit_fence: Any) -> None:
    """Record MAX(id) of the active rows at START: appends aren't blocked during the summary, and later rows are
    concurrent tail that archive_and_compact re-sequences. A failure never aborts (the fallback archives everything)."""
    try:
        lease.watermark = _active_watermark(lease.store, lease.db, lease.sid)
        # A captured watermark makes the commit safe against later rows; tell the fence so a host may keep this
        # attempt's admission.
        if commit_fence is not None:
            with contextlib.suppress(AttributeError):  # test doubles without the method
                commit_fence.mark_commit_watermark_fenced()
    except Exception as _wm_err:  # health: allow BLE001 -- the pass goes on without a watermark and says so
        logger.warning(
            "compression watermark capture failed for session=%s (%s) — concurrent appends this cycle "
            "will be archived with the snapshot", lease.sid, _wm_err,
        )
        lease.watermark = None


def _try_acquire_durable_lock(lease: _CompressionLease, try_acquire: Any, commit_fence: Any) -> bool:
    """Acquire the durable lock for ``lease.holder`` and capture the start watermark.
    An acquire that raises fails closed, releasing best-effort. The attestation bound is read before the claim."""
    lease.attest_bound = lease_bound(lease.ttl)
    try:
        acquired = try_acquire(lease.sid, lease.holder, ttl_seconds=lease.ttl)
        if acquired:
            _capture_start_watermark(lease, commit_fence)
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
    req: _Request, lease: _CompressionLease, lifecycle: CompactionLifecycle, try_acquire: Any,
) -> _SatOut:
    """The lock was not won: sit out (fail closed). Publish the lock-skip signal and warn once only for real
    contention (a holder on record, or a winner that released just before our lookup): a lookup or acquire that
    raised, or a lock table that cannot be claimed, is a storage error, and consumers defer an overflow turn on
    contention without limit."""
    agent = req.agent
    existing = _lock_holder_on_record(lease)
    if not existing and lease.holder is not None:  # a None holder: the lookup or the claim raised
        existing = _contention_after_lost_claim(lease, try_acquire)
    if not existing:  # a storage error, not contention (the failing call logged why)
        return _abort_lease(req, lifecycle, "lock_unavailable")
    logger.warning(
        "compression skipped: another path is compressing session=%s "
        "(holder=%s) — returning messages unchanged to avoid session fork", lease.sid, existing,
    )
    # Tells a contention no-op from "nothing to compress", so manual /compress shows a clear status.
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
    return _abort_lease(req, lifecycle, "lock_contended")


def _acquire_compression_lease(req: _Request, lifecycle: CompactionLifecycle) -> _CompressionLease | _SatOut:
    """Lock the session ID so competing agents cannot compact it twice; losers sit out. Without a session store there
    is nothing to lock and the lease has no holder. A missing lock API and every lock error fail closed."""
    agent, commit_fence = req.agent, req.commit_fence
    from agent.agent_init_session import agent_interface
    db, store, sid = agent._session_db, agent_interface(agent), agent.session_id or ""
    # An earlier auto-skip must not make manual /compress report a stale lock.
    agent._compression_skipped_due_to_lock = None
    try_acquire, lookup_error = _resolve_lock_api(db, store)
    lease = _CompressionLease(agent, db=db, sid=sid, ttl=300.0, lifecycle=lifecycle, store=store,
                              refresh_interval=agent._compression_lock_refresh_interval, commit_fence=commit_fence)
    if db is None or not sid:
        return lease
    if lookup_error is not None:
        logger.warning(
            "compression lock lookup raised unexpectedly for session=%s (%s: %s) — skipping compression this cycle",
            sid, type(lookup_error).__name__, lookup_error,
        )
        return _sit_out_lock_contention(req, lease, lifecycle, try_acquire)
    if not lease.begin_lock_setup():
        logger.info("Compression commit cancelled before lock acquisition (session=%s).", agent.session_id or "none")
        agent._last_compaction_in_place = False
        return _abort_lease(req, lifecycle, "commit_fence_cancelled")
    lease.holder = _compression_lock_holder(agent)
    if not _try_acquire_durable_lock(lease, try_acquire, commit_fence):
        lease.finish_lock_setup()
        return _sit_out_lock_contention(req, lease, lifecycle, try_acquire)
    # Stamped before the holder: a reader of this holder gets a time no earlier than its acquire.
    agent._active_compression_lock_acquired_at = time.monotonic()
    agent._active_compression_lock_holder = lease.holder
    if commit_fence is not None and commit_fence.register_cancelled_lock_release(lease.release_holder_only):
        # Cancellation won during lock setup (hook ran synchronously, lease gone): abort before any summary work.
        logger.info("Compression commit cancelled before summary dispatch (session=%s).", agent.session_id or "none")
        agent._last_compaction_in_place = False
        prompt = _existing_system_prompt(agent, req.system_message)
        req.attempt.emit_aborted(agent, "commit_fence_cancelled")
        lease.release()
        return _SatOut(prompt)
    return lease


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
    from agent.auxiliary_client import aux_interrupt_protection, aux_progress_hook
    from agent.compaction.persistence.locks import compression_deadline_scope

    def _fence_cancelled() -> bool:
        return commit_fence is not None and commit_fence.is_cancelled

    def _hard_stopped() -> bool:
        return hard_cancel_event is not None and hard_cancel_event.is_set()

    # Tokens touch the fence so hosts extend their deadline while they flow. Any active hook (even a no-op) selects
    # the streamed path: the timeout is inactivity-based and a byte-trickling provider hits the stream total ceiling.
    _progress_hook = commit_fence.touch_progress if commit_fence is not None else (lambda: None)
    if commit_fence is not None:
        # The compressor consults this BEFORE clearing the failure cooldown: a LATE successful summary must not undo
        # the host's timeout cooldown (#76354). Removed in the finally so it cannot leak into later attempts.
        _install_compression_cancelled_check(agent.context_compressor, _fence_cancelled, attempt_generation)
    _attempt_ctx_token = _COMPRESSOR_ATTEMPT_GENERATION.set(attempt_generation)
    try:
        # F6: never start expensive summary work for an already-cancelled
        # fence (a stale queued job admitted after host departure).
        if _fence_cancelled():
            logger.info(
                "Compression cancelled before summary dispatch (session=%s) — skipping summary work.",
                agent.session_id or "none",
            )
            return messages
        # The provider daemon outlives a cancel, up to its own larger ceiling: sharing the host deadline (live:
        # prompt reading pushes it back) stops the orphan with it.
        with (
            aux_progress_hook(_progress_hook), compression_deadline_scope(commit_fence),
            aux_interrupt_protection(cancel_check=lambda: _hard_stopped() or _fence_cancelled()),
        ):
            # Working attempt now: later no-op claims (sit-outs, gates, the skip above) can't supersede it (#112482).
            _mark_compressor_working_attempt(agent.context_compressor, attempt_generation)
            compressed = record_selection(attempt, compress_keeping_turn(agent, compress_fn, messages, compress_kwargs, snapshot))
            # Freeze a hard stop that arrived after the last provider attempt but before session state rotates.
            if _hard_stopped():
                raise AuxiliaryExplicitCancellation()
        return compressed
    finally:
        _COMPRESSOR_ATTEMPT_GENERATION.reset(_attempt_ctx_token)
        if commit_fence is not None:
            _clear_compression_cancelled_check_if_owner(agent.context_compressor, attempt_generation)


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


def _drop_stale_todo_snapshot(agent: Any, compressed: list) -> None:
    """Strip the snapshot block from the newest user row that carries one, or drop the row when it held nothing else."""
    for idx in range(len(compressed) - 1, -1, -1):
        message = compressed[idx]
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        stripped = _strip_stale_todo_snapshot_from_row(message)
        if stripped == content:
            continue
        if message.get("_todo_snapshot_synthetic") and _todo_snapshot_is_only_content(content, stripped):
            compressed.pop(idx)
            if idx < len(compressed):
                # A standalone snapshot can drift from the tail; deleting it may expose two
                # assistant rows, so use the normal replay repair to keep metadata consistent.
                agent._repair_message_sequence(compressed)
        else:
            strip_stale_todo_snapshot_from_merge_prefix(message)
            _rewrite_todo_row(message, stripped)
            # No longer todo-only scaffolding; other synthetic flags stay authoritative and
            # _is_real_user_message() recomputes provenance from content + flags.
            message.pop("_todo_snapshot_synthetic", None)
        return


def _merge_todo_snapshot_into_tail(compressed: list, todo_snapshot: str) -> bool:
    """Fold ``todo_snapshot`` into the trailing row when that is a REAL user message (no synthetic user/user pair) or
    an earlier snapshot. The old block is stripped first, so repeated compactions refresh rather than accumulate
    (#26981). Other scaffolding tails (continuation marker, summary handoff) must never absorb it: merging would
    upgrade them to "real user" evidence and break zero-user provenance (#69292)."""
    from agent.compaction.context_compressor import _append_text_to_content
    tail = compressed[-1] if compressed else None
    if not isinstance(tail, dict) or tail.get("role") != "user":
        return False
    stripped = _strip_stale_todo_snapshot(tail.get("content"))
    if _is_real_user_message({**tail, "content": stripped}):
        appended = f"\n\n{todo_snapshot}" if isinstance(stripped, str) and stripped else todo_snapshot
        _rewrite_todo_row(tail, _append_text_to_content(stripped, appended), todo_snapshot)
        return True
    if stripped != tail.get("content") and not _message_text({"role": "user", "content": stripped}).strip():
        _rewrite_todo_row(tail, todo_snapshot, todo_snapshot)
        tail["_todo_snapshot_synthetic"] = True
        return True
    return False


def _fold_todo_snapshot(agent: Any, compressed: list) -> None:
    """Strip stale todo snapshots from ``compressed`` and fold the live one in (in place)."""
    todo_snapshot = agent._todo_store.format_for_injection()
    # A non-empty store (even all done) is authoritative: drop the old snapshot. A truly empty one may be un-rehydrated
    # post-compaction, and one without a working has_items() is unknown: both keep the snapshot.
    authoritative = False
    with contextlib.suppress(Exception):
        authoritative = bool(agent._todo_store.has_items())
    if authoritative:
        _drop_stale_todo_snapshot(agent, compressed)
    if not todo_snapshot:
        return
    # Retention parity (#84718): when this boundary pruned skill bodies to [SKILL_PRUNED: ...] markers, the policy that
    # governed these tasks is gone, so the snapshot carries a reload notice; both strip together.
    reload_notice = _pruned_skill_reload_notice(compressed)
    if reload_notice:
        todo_snapshot = f"{todo_snapshot}\n\n{reload_notice}"
    # Closes the block, so the next strip keeps a user turn merged after it (#137652).
    todo_snapshot = close_todo_snapshot(todo_snapshot)
    if not _merge_todo_snapshot_into_tail(compressed, todo_snapshot):
        compressed.append({"role": "user", "content": todo_snapshot, "_todo_snapshot_synthetic": True})


def _rebuild_system_prompt_at_boundary(agent: Any, system_message: str, tool_undo: Optional[dict] = None) -> str:
    """Refresh tool schemas (``tool_undo``: see ``refresh_agent_mcp_tools``) and rebuild the system prompt at the
    commit boundary."""
    from agent.system_prompt import reconstruct_static_prefix
    cached_system_prompt = agent._cached_system_prompt
    if agent._retain_seeded_system_prompt is True:
        # Detached gateway compression has only a reduced toolset. Rebuilding here would persist
        # an incomplete prompt and overwrite the live session's saved tools. Keep both intact;
        # after commit the next live turn can refresh the prompt with the full toolset.
        if cached_system_prompt:
            reconstruct_static_prefix(agent, system_message=system_message, log_label="compression seeded-prompt")
        return cached_system_prompt
    agent._invalidate_system_prompt()

    # Forever-sessions (Bot Mode chats, gateway channels) never restart, so compaction is the ONLY point where a config
    # change (image model swap, delegation depth, code_execution mode) can reach agent.tools (#95681 arc). The prompt
    # cache is already broken here; an unchanged snapshot keeps the existing list object, whose identity some backends'
    # tool-block caching depends on.
    try:
        from agent.tool_snapshot import refresh_agent_mcp_tools
        added = refresh_agent_mcp_tools(agent, content_aware=True, undo=tool_undo)
        if added:
            logger.info("Compaction tool refresh added tools: %s", sorted(added))
        rebind_turn_tools(agent)
    except Exception:
        logger.warning(
            "compaction tool-definition refresh failed; keeping the session's existing tool snapshot", exc_info=True
        )

    # ALWAYS rebuild the prompt (#95681 arc): keeping the old bytes meant prompt-builder changes never reached a
    # long-lived session. An unchanged rebuild is byte-identical, so local KV prefixes survive, and the old string
    # object is kept for backends that key on identity.
    rebuilt_system_prompt = agent._build_system_prompt(system_message)
    if cached_system_prompt is not None and rebuilt_system_prompt == cached_system_prompt:
        agent._cached_system_prompt = cached_system_prompt
        reconstruct_static_prefix(agent, system_message=system_message, log_label="compression keep-prompt")
        return cached_system_prompt
    agent._cached_system_prompt = rebuilt_system_prompt
    if cached_system_prompt is not None:
        # Only the first drift per session is INFO: a long session logged this on every compact (19x/day in #112420).
        log = logger.debug if agent._compaction_prompt_drift_logged is True else logger.info
        log(
            "Compaction rebuilt a drifted system prompt (session=%s, %d -> %d chars): builder output changed "
            "since the stored snapshot (update, config change, or memory/skills growth)",
            agent.session_id or "none", len(cached_system_prompt), len(rebuilt_system_prompt),
        )
        agent._compaction_prompt_drift_logged = True
    return rebuilt_system_prompt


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
    attempt.emit_aborted(agent, "session_split_failed")
    _restore_prune_rearm_tokens(agent.context_compressor, attempt.snapshot)


def _salvage_or_refuse_grown_transcript(
    agent: Any, original: list, compressed: list, *, attempt: _Attempt,
) -> Optional[tuple[list, set[int]]]:
    """Anti-growth guard for a transcript about to be stored (in-place commits before the gateway can inspect).
    Compares like-for-like rough estimates; on growth tries one mechanical salvage pass, else treats the attempt as a
    refused no-op. Returns ``(rows, tail ids)``, or None when refused or not measurable."""
    try:
        # Strip internal tags before sizing or sending; track IDs because salvage can drop rows.
        tail_ids = {id(m) for m in compressed if isinstance(m, dict) and m.pop("_compaction_tail", None)}
        # Exempt newly attached native checkpoints: plaintext stays locally, while eligible replay shrinks the wire.
        if has_new_native_compaction_checkpoint(original, compressed):
            return compressed, tail_ids
        rough_in = estimate_messages_tokens_rough(original)
        rough_out = estimate_messages_tokens_rough(compressed)
        # With no store nothing is saved, and no chat below the threshold is lost to growth.
        if rough_out <= rough_in or (not agent._session_db and rough_out < agent.context_compressor.threshold_tokens):
            return compressed, tail_ids
        # Todo refresh and user-turn anchoring can tip a break-even result after the compressor checks it.
        from agent.compaction.context_compressor import salvage_grown_transcript
        salvaged = salvage_grown_transcript(original, compressed, budget=rough_in)
        if salvaged is not None and (salvaged_size := estimate_messages_tokens_rough(salvaged)) < rough_in:
            logger.info(
                "Compression salvage recovered a shrinking transcript (session=%s, ~%s -> ~%s tokens)",
                agent.session_id or "none", f"{rough_in:,}", f"{salvaged_size:,}")
            return salvaged, tail_ids
    except Exception as e:
        logger.warning("Compression candidate not measurable (session=%s)", agent.session_id or "none", exc_info=True)
        _refuse_unmeasurable_candidate(agent, e, attempt=attempt)
        return None
    logger.warning(
        "Compression refused: compressed transcript would be larger than the original (session=%s, ~%s -> ~%s "
        "tokens); keeping the original transcript unchanged", agent.session_id or "none", f"{rough_in:,}", f"{rough_out:,}",
    )
    # Flag the refusal on compressor state so /compress feedback reports it instead
    # of comparing list lengths and claiming success.
    with contextlib.suppress(Exception):
        agent.context_compressor._last_compress_refused_would_grow = True
    with contextlib.suppress(Exception):
        agent._emit_warning(COMPRESSION_REFUSED_WOULD_GROW_WARNING)
    attempt.restore_prepared_head(agent.context_compressor, would_grow=True)
    attempt.emit_aborted(agent, "would_grow")
    # Count the refusal as an ineffective-compaction strike so the anti-thrash breaker latches; otherwise automatic
    # compression retries the identical summary every turn (#88568). Manual /compress (force) skips the latch.
    with _swallow('could not record rejected-compaction strike', exc_info=True):
        agent.context_compressor.record_rejected_compaction()
    _restore_prune_rearm_tokens(agent.context_compressor, attempt.snapshot)
    return None


def _warn_summary_or_aux_fallback(agent: Any) -> None:
    """Surface a failed summary, or a recovered-but-broken aux compression model, once."""
    compressor = agent.context_compressor
    summary_error = _last_summary_error(compressor)
    if summary_error:
        if agent._last_compression_summary_warning != summary_error:
            agent._last_compression_summary_warning = summary_error
            agent._emit_warning(f"⚠ Compression summary failed: {summary_error}. Inserted a fallback context marker.")
        return
    if not isinstance(compressor, CompressionTelemetryMixin):
        return
    # Aux model may have errored and been recovered on main; tell the user their
    # auxiliary.compression.model is broken even though compression succeeded.
    model, error = compressor._last_aux_model_failure_model, compressor._last_aux_model_failure_error
    # Dedup on (model, error) so we don't spam on every compaction
    if model and agent._last_aux_fallback_warning_key != (model, error):
        agent._last_aux_fallback_warning_key = (model, error)
        logger.warning(
            "Configured compression model %r failed (%s); recovered using the main model.", model, error or "unknown error")
        agent._emit_warning(
            f"ℹ Configured compression model '{model}' failed, so Hermes summarised "
            "with your main model instead. Check auxiliary.compression.model in your config."
        )


def _completed_compaction_recorder(compressor: Any) -> Optional[Callable[[], None]]:
    """Arms the effectiveness verdict for this candidate, or None when the engine made no progress (later usage must
    not be charged to an attempt that changed nothing). Bound before the commit: boundary callbacks reset the fields."""
    builtin = _builtin_compressor(compressor)
    if builtin is None or not builtin._last_compression_made_progress:
        return None
    return functools.partial(
        builtin.record_completed_compaction, used_fallback=bool(builtin._last_summary_fallback_used),
        feasibility_skip=bool(builtin._last_feasibility_skip))


def _finish_compaction_boundary(
    req: _Request, compressed: list, commit: _CommitOutcome, new_system_prompt: str,
    record_completed: Optional[Callable[[], None]],
) -> int:
    """Post-commit bookkeeping: notify engines/providers/hooks, re-arm usage tracking.
    Returns the rough post-compression token estimate (diagnostics only)."""
    agent = req.agent
    # Compaction keeps the session id: boundary notifications name the same id as old and new.
    session_id = agent.session_id or ""
    committed = commit.split_status == "in_place_committed"
    _persist_compression_count(agent.context_compressor, committed=committed)

    # Plugin engines use boundary_reason="compression" to keep lineage/checkpoint state.
    if committed:
        notify = (
            _queue_context_engine_compression_notification if req.defer_notification
            else _notify_context_engine_compression_complete
        )
        notify(agent, new_session_id=session_id, old_session_id=session_id)

    # Providers refresh cached per-session state; reset=False, conversation goes on, and
    # buffers must not double-count the turns the compaction dropped.
    with _swallow('memory manager on_session_switch (compression): %s'):
        if agent._memory_manager:
            agent._memory_manager.on_session_switch(
                session_id, parent_session_id=session_id, reset=False, reason="compression"
            )

    # A warning, not progress: store it on _compression_warning so a late-bound status_callback can replay it.
    compressor = agent.context_compressor
    count = compressor.compression_count
    if count >= 2:
        warning = (
            f"{agent.log_prefix}⚠️  Session compressed {count} times — accuracy may degrade. Consider /new to start fresh."
        )
        agent._compression_warning = warning
        agent._emit_warning(warning)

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
    agent._last_compression_attempt_in_place = agent._last_compaction_in_place = commit.stored

    # Diagnostics only, not provider usage: schema-heavy rough estimates can stay
    # above threshold even after the next real request fits.
    estimate = estimate_request_tokens_rough(
        compressed, system_prompt=new_system_prompt or "", tools=request_tools(agent, agent.tools) or None
    )
    compressor.last_compression_rough_tokens = estimate
    forget_replaced_usage(agent)
    if record_completed is not None and not commit.rolled_back:
        record_completed()
    return estimate


def _candidate_rejected(
    agent: Any, compressed: Any, messages: list, messages_before_compression: list, *,
    attempt: _Attempt,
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
        attempt.emit_aborted(agent, _summary_error and "summary_generation_aborted")
        return True

    # Compare semantic state, not identity: engines may return an equal copy or mutate the live list. The raw ``==``
    # leg runs FIRST so a list subclass returned by an engine keeps its ``__eq__`` semantics (tests seam on this); the
    # marker-insensitive leg (#92231) covers the cold-resume shape where the stamped snapshot differs from the
    # marker-swept compress() output only by ``_db_persisted``.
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
        attempt.emit_aborted(agent, "no_progress")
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
        attempt.emit_aborted(agent, "empty_transcript")
        return True

    # A newer WORKING attempt supersedes us; discard the late candidate. No-op entry claims (sit-outs that never ran a
    # summary) do not: keying on them discards a completed candidate and livelocks compression.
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
        attempt.emit_aborted(agent, "attempt_superseded")
        return True
    return False


def _carried_tail_count(agent: Any, store: Any, messages: list, admitted: _Admitted) -> int:
    """How many of the newest durable rows the commit archives as superseded duplicates (not compacted=1): the
    originals of the tail rows ``compress()`` carried over. Counts the FINAL rows: salvage may have dropped some."""
    from agent.compaction.context_compressor import _DB_PERSISTED_MARKER
    from agent.compaction.persistence.store import ABSORBED_ROW_IDS, _positive_id
    carried = sum(1 for m in admitted.rows if id(m) in admitted.tail_ids)
    tail_start = max(0, len(messages) - carried)
    # A tail row with no durable original (this turn's user row, which the CLI and gateway persist after preflight;
    # unflushed scaffolding) would flag a summarized row superseded instead: gone from display and search. Only while a
    # turn holds the session: between turns (manual /compress, gateway hygiene) the anchor is the last turn's, and the
    # rows it points at are durable, just unmarked.
    turn_idx, unsaved = agent._persist_user_message_idx, 0
    if (agent._active_session_turn_lease_holder is not None
            and isinstance(turn_idx, int) and 0 <= turn_idx < len(messages)):
        unsaved = sum(
            1 for m in messages[max(turn_idx, len(messages) - carried):]
            if isinstance(m, dict) and not m.get(_DB_PERSISTED_MARKER) and not isinstance(m.get("_row_id"), int))
    # A tail dict stands for every row a repair retired into it (merged users, dropped orphan tool rows): counted once,
    # the oldest carried original stays compacted=1 beside its live copy and is recalled twice. Only rows still active:
    # a live list keeps the ids after an earlier compaction archived them.
    role_of = store.messages.message_role if store is not None else agent._session_db.get_message_role
    absorbed = {
        r for m in messages[tail_start:] if isinstance(m, dict)
        for r in map(_positive_id, m.get(ABSORBED_ROW_IDS) or ())
        if r is not None and role_of(agent.session_id, r) is not None}
    return carried - unsaved + len(absorbed)


def _commit_compaction(
    req: _Request, lease: _CompressionLease, messages: list, before: list, admitted: _Admitted, new_system_prompt: str,
) -> _CommitOutcome:
    """Persist the admitted transcript: memory extraction, then the in-place archive on the same session id.

    Failures roll the live list back and arm the split-failure cooldown. The verbatim tail (``/compress here N``)
    is re-inserted after the compacted head and stamped once durable."""
    agent, verbatim_tail = req.agent, req.verbatim_tail
    started_at = time.monotonic()
    if not agent._session_db:
        return _CommitOutcome(admitted.rows, started_at, "not_applicable")
    stored: Optional[list] = None
    try:
        # Publish memory only after every refusal gate, from the immutable pre-compression snapshot.
        # The session continues on the same id, so this is a memory flush, never the engine's
        # session end: that reset would erase the guard latches and attempt telemetry (#175334).
        agent.flush_memory_session(before)
        from agent.agent_init_session import agent_interface
        from agent.compaction.context_compressor import PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR, stamp_db_persisted_markers
        from agent.compaction.persistence.store import commit_compaction, coverage_for_commit
        from agent.session_persistence import durable_turn_view
        if (builtin := _builtin_compressor(agent.context_compressor)) is not None:
            # The transcript, not this compressor, owns the newest handoff: re-read it next pass.
            builtin.forget_transcript_summary()
        store = agent_interface(agent)
        tail_count = _carried_tail_count(agent, store, messages, admitted)
        persisted = admitted.rows
        if verbatim_tail:
            # The kept exchanges are durable rows under the watermark, so the archive below covers
            # them too. Store them after the head in the same transaction, with the seam the caller
            # would build, and count their originals as carried duplicates like compress()'s tail.
            from hermes_cli.partial_compress import rejoin_compressed_head_and_tail
            persisted = rejoin_compressed_head_and_tail(persisted, verbatim_tail)
            tail_count += len(verbatim_tail)
        covered_ids, unresolved_held = (lease.covered_ids, []) if lease.covered_ids else coverage_for_commit(
            agent._session_db, agent.session_id, before, verbatim_tail, persistence=store)
        # Soft-archives the old turns (active=0, still searchable) and inserts ``persisted`` atomically.
        # The turn's row is stored as the flush stores it (persist override), never the API-only bytes.
        commit_compaction(
            agent._session_db, store, agent.session_id, persisted, durable_view=durable_turn_view(agent, persisted),
            model_config_patch=dict(PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR), lock_holder=lease.holder, tail_count=tail_count,
            watermark=held_watermark(agent, lease.watermark, messages, verbatim_tail), system_prompt=new_system_prompt,
            # The reinserted copy keeps the original's _row_id/timestamp: carrying exactly that one row makes the commit
            # rewind the durable original instead of archiving it compacted=1 next to a fresh twin (display would show
            # it twice). The todo fold and user-anchor rows keep their own class and are not carried.
            carried_messages=admitted.reinserted_reply, covered_ids=covered_ids, unresolved_held=unresolved_held,
        )
        stored = persisted  # set with the commit, so a later bookkeeping failure cannot hide a stored rewrite
        # compress() returned marker-swept copies; stamp them as persisted or the next
        # flush re-INSERTs the whole compacted transcript, doubling the live set. Reset
        # the flush identity set so next turn diffs against the COMPACTED transcript.
        # The verbatim tail is stamped as well: a seam fold drops its first row from
        # `persisted`, and the stamps tell the caller the tail is already in the list.
        stamp_db_persisted_markers([*persisted, *(verbatim_tail or ())])
        agent._flushed_db_message_ids = set()
        agent._last_flushed_db_idx = 0
        return _CommitOutcome(persisted, started_at, "in_place_committed", stored=True)
    except Exception as e:
        if stored is None:
            # archive_and_compact is atomic: every pre-compaction row is still ``active = 1``. The candidate is
            # marker-swept and unstamped, so handing it back makes the next append-only flush INSERT it ON TOP of the
            # rows it was supposed to replace (#99477: ~15 real turns stored as 3,814 rows). The deepcopy keeps
            # markers/identity; only the prune runway and the count compress() already took roll back (the full snapshot
            # restore is for pre-commit cancels; telemetry keeps the failed values). _db_flush_scan_prefix is
            # intentionally NOT cleared: the scan is identity-based and the deepcopy replaces every row.
            messages[:] = copy.deepcopy(before)
            _restore_prune_rearm_tokens(agent.context_compressor, req.attempt.snapshot)
            _restore_compression_count(agent.context_compressor, req.attempt.snapshot)
        logger.warning("Session DB compaction commit failed: %s", e, exc_info=True)
        _arm_split_failure_cooldown(agent, e)
        return _CommitOutcome(
            messages if stored is None else stored, started_at, "failed_not_indexed", stored=stored is not None)


def _summarize(
    req: _Request, lifecycle: CompactionLifecycle, messages: list, before: list, compress_fn: Callable[..., Any],
    compress_kwargs: dict[str, Any],
) -> list:
    """Hand this attempt's telemetry seed and start notice to the engine, then run the summarizer."""
    agent, attempt = req.agent, req.attempt
    trigger = attempt.seed["trigger_source"]
    # Start this attempt's telemetry clean (#118580) only now, under the lease: done at entry, a call that stops
    # at a gate or the lease erased a running attempt's record and seed.
    compressor = agent.context_compressor
    with contextlib.suppress(Exception):
        compressor._last_compression_telemetry = None
    with contextlib.suppress(Exception):
        compressor._active_compression_telemetry = None
    with contextlib.suppress(Exception):
        compressor._compression_telemetry_seed = dict(attempt.seed)
    lifecycle.engine_attempt = start_engine_attempt(
        agent, messages, attempt_id=attempt.seed["attempt_id"], trigger=trigger, approx_tokens=req.approx_tokens,
        focus_topic=req.focus_topic)
    if not req.bypass_cooldown and trigger != "gateway_hygiene":
        # Overflow recovery and the gateway's message limit need fewer rows; a server checkpoint keeps them
        # all. After a rejected request its own request would also carry the history that was just refused.
        compress_fn = wrap_compress_with_native_manual(
            agent, compress_fn, system_message=req.system_message, force=req.force, focus_topic=req.focus_topic,
            check_stale=_raise_if_stale_attempt)
    return _run_summary_dispatch(
        agent, messages, compress_fn, compress_kwargs, commit_fence=req.commit_fence,
        attempt_generation=attempt.generation, hard_cancel_event=_hard_cancel_event(agent), snapshot=before,
        attempt=attempt)


def _cancel_failure_class(req: _Request, stalled: bool) -> str:
    """Only the user's stop is ``explicit_interrupt`` (counted skipped); a host timeout cancels the fence without
    setting the stop event, and that is a real failure (hygiene 30 s budget, 600 s ceiling)."""
    if stalled:
        return STALL_INTERRUPTED_FAILURE_CLASS
    stop = _hard_cancel_event(req.agent)
    user_stopped = stop is not None and stop.is_set()
    host_cancelled = req.commit_fence is not None and req.commit_fence.is_cancelled
    return "commit_fence_cancelled" if host_cancelled and not user_stopped else "explicit_interrupt"


def _run_summary_phase(
    req: _Request, lease: _CompressionLease, lifecycle: CompactionLifecycle, messages: list,
) -> _Candidate | _SatOut:
    """Gather memory context and run the summarizer.
    A hard cancel restores the compressor snapshot + live list, records a stall backoff while the lease is
    still held, and sits out; any other failure restores the live list, releases the lease and re-raises."""
    agent, attempt = req.agent, req.attempt
    heartbeat: Optional[_CompressionActivityHeartbeat] = None
    before: Optional[list] = None

    def _stop_heartbeat(desc: str) -> None:
        nonlocal heartbeat
        if heartbeat is not None:
            heartbeat.stop(desc)
            heartbeat = None

    def _unwind(desc: str, failure_class: str) -> None:
        _restore_messages_snapshot(messages, before)
        _stop_heartbeat(desc)
        lease.release()
        attempt.emit_aborted(agent, failure_class)

    try:
        lease.start_refresher()
        memory_context = _pre_compress_memory_context(agent, messages, agent.compression_checkpoint_required is True)
        compress_fn, compress_kwargs = _resolve_compress_call(
            agent, approx_tokens=req.approx_tokens, focus_topic=req.focus_topic, force=req.force,
            memory_context=memory_context, bypass_cooldown=req.bypass_cooldown,
            fresh_summary=bool(req.verbatim_tail),  # ``here N`` picked its boundary: write its summary, splice no prepared one
        )
        before = copy.deepcopy(messages)
        heartbeat = _CompressionActivityHeartbeat(
            agent, commit_fence=req.commit_fence, emit_client_status=lease.status_emitted,
            persist_activity=compaction_persists_session_activity(agent, attempt.seed.get("trigger_source"))).start()
        return _Candidate(_summarize(req, lifecycle, messages, before, compress_fn, compress_kwargs), before)
    except AuxiliaryExplicitCancellation:
        try:
            attempt.restore_compressor(agent.context_compressor)
        except BaseException as exc:
            # A failed rollback must surface, but must not strand the lease or keep an in-memory transcript mutation.
            _unwind("context compression rollback failed", f"rollback:{type(exc).__name__}")
            raise
        _restore_messages_snapshot(messages, before)
        # Record after restore so rollback cannot wipe a stall backoff, and
        # while the lease is still held so the next turn cannot race it.
        stalled = req.record_stall_backoff(messages)
        _stop_heartbeat("context compression cancelled")
        lease.release()
        attempt.emit_aborted(agent, _cancel_failure_class(req, stalled))
        return _SatOut(_existing_system_prompt(agent, req.system_message))
    except BaseException as exc:
        _unwind("context compression failed", f"exception:{error_type_name(exc)}")
        raise
    finally:
        _stop_heartbeat("context compression completed")


def _begin_compression_attempt(
    agent: Any, *, force: bool, defer_notification: bool, trigger: Optional[str] = None,
    approx_tokens: Optional[int] = None, overflow_reason: Optional[str] = None,
) -> _Attempt:
    """Snapshot + claim the compressor, reset per-attempt agent signals, build this attempt's telemetry seed
    (written to the compressor only at dispatch, in ``_summarize``).
    The claim stops a late-unwinding sibling (stall-fallback overlap) from restoring its snapshot over ours or
    clearing our cancellation consult. Signals are cleared at the VERY TOP, before the codex and breaker early
    returns, so a stale value cannot make a later no-op look like lock contention (#58630, #69853) or a transient
    block (#97488); ``_last_compression_attempt_in_place=None`` means aborted/no boundary for
    ``conversation_history_after_compression()``."""
    snapshot = _snapshot_compressor_attempt_state(agent.context_compressor)
    generation = _claim_compressor_attempt(agent.context_compressor)
    if defer_notification and isinstance(pending_engine_notice(agent), DeferredEngineNotice):
        raise RuntimeError("a compression notification is already pending")
    agent._last_compression_attempt_recorded = True
    agent._last_compression_attempt_in_place = None
    agent._last_compression_outcome = None
    agent._compression_skipped_due_to_lock = None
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


def _route_codex_compaction(req: _Request, messages: list) -> tuple[list, str]:
    """Codex owns the real thread: run its own compact (config compression.codex_app_server_auto) under the commit
    fence bracket. Memory handoff is Hermes-only: there is no native summary prompt to inject into."""
    agent, commit_fence = req.agent, req.commit_fence
    if agent.compression_checkpoint_required is True:
        blocked = _checkpoint_blocked(
            "codex_app_server owns the authoritative thread and does not expose a truthful pre-compaction transcript boundary"
        )
        req.emit_bypassed(f"exception:{type(blocked).__name__}", route="codex_app_server")
        raise blocked
    if commit_fence is not None and not commit_fence.begin_commit(_hard_cancel_event(agent)):
        req.attempt.restore_compressor(agent.context_compressor)
        req.emit_bypassed("commit_fence_cancelled", route="codex_app_server")
        return req.unchanged(messages)
    try:
        return _compress_context_via_codex_app_server(
            agent, messages, req.system_message, approx_tokens=req.approx_tokens, task_id=req.task_id, force=req.force,
            started_at=req.attempt.started_at, attempt_seed=req.attempt.seed,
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


def _announce_compression_start(req: _Request, message_count: int) -> CompactionLifecycle:
    """Log the attempt, emit the (engine-customisable) compacting status, return the lifecycle."""
    agent, approx_tokens = req.agent, req.approx_tokens
    logger.info(
        "context compression started: session=%s messages=%d tokens=~%s model=%s focus=%r", agent.session_id or "none",
        message_count, f"{approx_tokens:,}" if approx_tokens else "unknown", agent.model, req.focus_topic,
    )
    status = COMPACTION_STATUS
    if not req.force:
        status = automatic_compaction_status_message(
            agent.context_compressor, phase="compress", default_message=status, approx_tokens=approx_tokens,
            message_count=message_count, model=agent.model, focus_topic=req.focus_topic,
        )
    if status:
        agent._emit_status(status)
    return CompactionLifecycle(
        agent, bool(status), deferred=req.defer_notification, emit_done=lambda: _emit_compaction_done(agent))


def _forget_reads_if_adopted(agent: Any, task_id: Any, held: list, adopted: list) -> list:
    """``adopted``; a history compacted elsewhere may have summarized earlier reads away, so a reread returns them."""
    if adopted is not held:
        _reset_read_dedup_caches(task_id, session_id=agent.session_id or "", agent=agent, messages=adopted)
    return adopted


def _exit_before_summary(
    req: _Request, lease: _CompressionLease, messages: list, snapshot_is_current: Optional[Callable[[], bool]],
) -> Optional[tuple[list, str]]:
    """Under the fresh lease: the result to hand back, lease released, when this pass must not summarize; else None."""
    agent, attempt = req.agent, req.attempt
    rows_known = _cover_unseen_rows(agent, lease, messages)
    lease.attest_in_place_fenced()
    # Publish the holder-qualified release hook before a timeout can win the fence.
    lease.finish_lock_setup()
    try:
        current = snapshot_is_current is None or snapshot_is_current()
    except BaseException:
        lease.release()
        raise
    # A parent an older worker already closed by compression is never compacted: adopt its live continuation.
    adopted = current and _adopt_if_parent_rotated(
        agent, lease, messages, req.system_message, attempt=attempt, approx_tokens=req.approx_tokens)
    if adopted:
        _forget_reads_if_adopted(agent, req.task_id, messages, adopted[0])
        return adopted
    # A contender queued behind a committed compaction holds pre-commit history (#134239).
    if not (current and rows_known) or held_history_predates_commit(
            lease.sid, messages, req.verbatim_tail, persistence=lease.store):
        attempt.emit_aborted(agent, "snapshot_stale")
        return req.unchanged(_forget_reads_if_adopted(
            agent, req.task_id, messages, release_to_committed_history(agent, lease, messages)))

    # Snapshot the durable cooldown only once we own the lease, for force=True too.
    attempt.durable_cooldown_authoritative, attempt.durable_cooldown_state = (
        _capture_authoritative_cooldown_under_lease(agent.context_compressor, attempt.snapshot)
    )
    if attempt.durable_cooldown_authoritative is False:
        # Durable cooldown read failed under a built-in compressor: force=True could
        # clear an unknown newer row before cancellation could restore it. Abort.
        lease.release()
        req.emit_bypassed("cooldown_state_unreadable")
        return req.unchanged(messages)

    # Another path may have compacted this session in place since construction;
    # re-read breaker state under the lock, not the bind_session_state() snapshot.
    if not req.force and (reason := _automatic_compression_gate_blocks(agent, req.bypass_cooldown, include_cooldown=False)):
        lease.release()
        _emit_blocked_attempt_telemetry(agent, attempt.started_at, req.approx_tokens, attempt.seed, reason)
        return req.unchanged(messages)
    return None


def _admit_candidate(req: _Request, messages: list, candidate: _Candidate) -> Optional[_Admitted]:
    """Put back what the engine must not lose (last reply, todos, a user turn) and size the result, or None when
    refused. Runs BEFORE the prompt rebuild: that reloads memory, tools and plugin sections, and a refusal persists none
    of it, so the running prompt would change once and then revert when the session is reopened."""
    agent, rows = req.agent, candidate.rows
    outcome = CompressionOutcome.committed(agent.context_compressor)
    _warn_summary_or_aux_fallback(agent)
    # A just-delivered reply the engine folded away must stay live or the next render drops it from the surface
    # (#118900). FIRST: the todo fold rewrites the trailing user row and both later passes place themselves around the
    # tail. `/compress here N` hands only the HEAD in as `messages`: its last assistant is an OLD reply the user asked
    # to fold (the just-delivered one lives in the verbatim tail), so the guard must not undo that.
    try:
        reinserted_reply = None if req.verbatim_tail else _ensure_compressed_keeps_last_assistant_reply(
            messages, rows, session_id=agent.session_id, agent=agent, system_message=req.system_message,
        )
    except Exception as e:  # it sizes the candidate for its own shrink check
        logger.warning("Compression candidate not measurable (session=%s)", agent.session_id or "none", exc_info=True)
        _refuse_unmeasurable_candidate(agent, e, attempt=req.attempt)
        return None
    if reinserted_reply is not None:
        logger.info(
            "Compression: engine folded away the just-delivered assistant reply; reinserted it into the "
            "active set (session=%s).", agent.session_id or "none",
        )
    _fold_todo_snapshot(agent, rows)
    _ensure_compressed_has_user_turn(messages, rows)
    sized = _salvage_or_refuse_grown_transcript(agent, candidate.before, rows, attempt=req.attempt)
    return None if sized is None else _Admitted(*sized, reinserted_reply, outcome)


def _settle_kept_history(req: _Request, compressed: list, effect_before: Optional[list], split_status: str) -> None:
    """The model sees the rewritten history from here on: drop what described the replaced one."""
    from agent.compaction.turn.preflight_flow import note_overflow_progress

    agent, verbatim_tail = req.agent, req.verbatim_tail
    note_overflow_progress(agent)  # every committed compaction, whichever path asked for it
    # Every signed block the kept rows carry was bound to the prefix this compaction replaced;
    # `/compress here N` keeps its verbatim tail outside `compressed` until the caller rejoins it.
    retire_thinking_at_compaction(agent, [*compressed, *(verbatim_tail or ())])
    _reset_read_dedup_caches(req.task_id, session_id=agent.session_id or "", agent=agent, messages=compressed)
    with contextlib.suppress(Exception):
        from tools.vision_tools_history_budget import forget_compacted_attachments
        forget_compacted_attachments(compressed)
    _record_committed_attempt_effect(agent, effect_before, compressed, verbatim_tail, split_status)
    refresh_if_seeded(agent)


def _publish_admitted(
    req: _Request, lease: _CompressionLease, lifecycle: CompactionLifecycle, messages: list, candidate: _Candidate,
    admitted: _Admitted, record_completed: Optional[Callable[[], None]],
) -> tuple[list, str]:
    """Rebuild the prompt, store the admitted rows, settle every surface on what was kept."""
    agent, attempt = req.agent, req.attempt
    message_count = len(candidate.before)
    effect_before = _snapshot_compression_effect_input(candidate.before, req.verbatim_tail)
    request_state = RequestState(agent)
    prompt = _rebuild_system_prompt_at_boundary(agent, req.system_message, request_state.tool_refresh)
    drop_superseded_notes(agent, admitted.rows)
    commit = _commit_compaction(req, lease, messages, candidate.before, admitted, prompt)
    prompt = request_state.settle(commit.rolled_back, prompt, req.system_message)
    compressed = publish_selected_candidate(messages, commit.rows, attempt.selected_in_place)  # the one write
    attempt.settle_prepared(agent.context_compressor, commit, req.defer_notification)
    estimate = _finish_compaction_boundary(req, compressed, commit, prompt, record_completed)
    logger.info(
        "context compression done: session=%s messages=%d->%d rough_tokens=~%s awaiting_real_usage=true",
        agent.session_id or "none", message_count, len(compressed), f"{estimate:,}",
    )
    lifecycle.commit_status = "aborted" if commit.failed else "committed"
    # A rewrite that survived a later bookkeeping failure is still what the model sees: count it as saved.
    rewritten = commit.stored or compressed is not messages
    lifecycle.history_kept = rewritten or not commit.failed
    agent._last_compression_outcome = (
        admitted.outcome if lifecycle.history_kept else CompressionOutcome("commit_failed"))
    if lifecycle.history_kept:
        _settle_kept_history(req, compressed, effect_before, commit.split_status)
    _emit_compression_attempt_telemetry(
        agent, started_at=attempt.started_at, commit_status=lifecycle.commit_status, split_status=commit.split_status,
        failure_class="session_split_failed" if commit.failed else None,
        commit_started_at=commit.started_at, attempt_seed=attempt.seed, history_rewritten=rewritten,
    )
    return compressed, prompt


def _commit_candidate(
    req: _Request, lease: _CompressionLease, lifecycle: CompactionLifecycle, messages: list, candidate: _Candidate,
) -> tuple[list, str]:
    """Refuse or commit the candidate; every exit releases the lease, then leaves the commit fence."""
    agent, attempt, commit_fence = req.agent, req.attempt, req.commit_fence
    fence_entered = False

    def _refused() -> tuple[list, str]:
        attempt.restore_prepared_head(agent.context_compressor)
        # Engines may mutate their input in place; a refused candidate must not leak that mutation.
        _restore_messages_snapshot(messages, candidate.before)
        return req.unchanged(messages)

    try:
        record_completed = _completed_compaction_recorder(agent.context_compressor)
        if _candidate_rejected(agent, candidate.rows, messages, candidate.before, attempt=attempt):
            return _refused()
        if commit_fence is not None:
            fence_entered = commit_fence.begin_commit(_hard_cancel_event(agent))
            if not fence_entered:
                attempt.restore_compressor(agent.context_compressor)
                _restore_messages_snapshot(messages, candidate.before)
                logger.info(
                    "Compression commit cancelled before session mutation (session=%s).", agent.session_id or "none"
                )
                agent._last_compaction_in_place = False
                stalled = req.record_stall_backoff(messages)
                prompt = _existing_system_prompt(agent, req.system_message)
                attempt.emit_aborted(agent, STALL_INTERRUPTED_FAILURE_CLASS if stalled else "commit_fence_cancelled")
                return messages, prompt
        admitted = _admit_candidate(req, messages, candidate)
        if admitted is None:
            return _refused()
        return _publish_admitted(req, lease, lifecycle, messages, candidate, admitted, record_completed)
    finally:
        # Release the lock after boundary bookkeeping so a waking contender sees the committed history.
        try:
            lease.release()
        finally:
            if commit_fence is not None and fence_entered:
                commit_fence.finish_commit()


def compress_context(
    agent: Any, messages: list, system_message: str, *, approx_tokens: Optional[int] = None,
    task_id: str = "default", focus_topic: Optional[str] = None, force: bool = False,
    bypass_cooldown: bool = False, defer_context_engine_notification: bool = False,
    commit_fence: Optional[CompressionCommitFence] = None, verbatim_tail: Optional[list] = None,
    trigger: Optional[str] = None, snapshot_is_current: Optional[Callable[[], bool]] = None,
    overflow_reason: Optional[str] = None,
) -> tuple[list, str]:
    """Compress conversation context in place on the same session id.
    Returns ``(messages, system_prompt)``; on abort the input comes back unchanged.

    Args: messages: Current message history (will be summarised). system_message: Current system prompt; used when
    compression needs a rebuilt cached prompt. approx_tokens: Pre-compression token estimate, logged for ops.
    task_id: Tool task scope (used for clearing file-read dedup state). focus_topic: Optional focus string for
    guided compression — the summariser will prioritise preserving information related to this topic. force: Clear any
    active summary-failure cooldown. Set by the manual ``/compress`` slash command so users can retry immediately
    after an auto-compress abort. bypass_cooldown: The automatic breaker gates ignore ONLY the summary-failure
    cooldown for this attempt (#100661). Set by the provider-proven overflow recovery path: the provider already
    rejected the request, so deferring until the cooldown lapses wedges the session. Unlike ``force`` it does not
    clear the cooldown, and the ineffective/structural breakers still apply; a failed attempt records its cooldown
    normally. defer_context_engine_notification: Delay the existing context-engine hook until a manual host commits
    its outer history transaction. commit_fence: Optional cooperative fence for executor callers that may time out. It
    prevents a late worker from mutating session state after its caller has moved on. verbatim_tail: The exchanges
    ``/compress here N`` keeps after ``messages``; an in-place commit stores them after the compacted head and returns
    head + tail. trigger: Why this attempt runs (``"overflow"``, ``"pre_api"``, ``"post_tool"``, ``"idle"``, ...);
    defaults to manual/auto from ``force``. Feeds attempt telemetry only; shared metrics bucket it coarsely.
    snapshot_is_current: Optional host snapshot validation after durable lease admission. This protects
    edits completed before admission; it is not a substitute for the host's final publication fence.
    overflow_reason: The error classifier's reason for the provider rejection an ``"overflow"`` attempt
    recovers from (``"context_overflow"``, ``"payload_too_large"``, ``"long_context_tier"``). Telemetry only.
    """
    attempt = _begin_compression_attempt(
        agent, force=force, defer_notification=defer_context_engine_notification, trigger=trigger,
        approx_tokens=approx_tokens, overflow_reason=overflow_reason,
    )
    req = _Request(
        agent=agent, system_message=system_message, attempt=attempt, approx_tokens=approx_tokens, task_id=task_id,
        focus_topic=focus_topic, force=force, bypass_cooldown=bypass_cooldown,
        defer_notification=defer_context_engine_notification, commit_fence=commit_fence, verbatim_tail=verbatim_tail,
    )
    if agent.api_mode == "codex_app_server":
        return _route_codex_compaction(req, messages)

    # All automatic entrypoints honor compressor cooldown/breaker state; hygiene's
    # fresh AIAgent loads the persisted streak via bind_session_state() first.
    if not force and (block_reason := _automatic_compression_gate_blocks(agent, bypass_cooldown)):
        _emit_blocked_attempt_telemetry(agent, attempt.started_at, approx_tokens, attempt.seed, block_reason)
        return req.unchanged(messages)

    # Announce BEFORE the credential refresh and the lazy feasibility probe: both are network-bound (connect timeouts
    # stack up through proxies), and until this status lands the Desktop working row is a bare spinner with no
    # "Summarizing thread" label (#111294).
    lifecycle = _announce_compression_start(req, len(messages))
    _refresh_main_credential(agent)
    # ~400ms cold, so on the first attempt, not __init__. A hard rejection propagates; retire the announced phase first
    # so the client is not left compacting.
    try:
        lazy_compression_feasibility_check(agent)
    except Exception:
        lifecycle.complete(force_terminal=True)
        raise
    lease = _acquire_compression_lease(req, lifecycle)
    if isinstance(lease, _SatOut):
        return messages, lease.prompt
    early = _exit_before_summary(req, lease, messages, snapshot_is_current)
    if early is not None:
        return early
    # Every exit but the commit's leaves the chat as it was.
    agent._last_compression_outcome = CompressionOutcome("unchanged")
    match _run_summary_phase(req, lease, lifecycle, messages):
        case _SatOut(prompt):
            return messages, prompt
        case _Candidate() as candidate:
            return _commit_candidate(req, lease, lifecycle, messages, candidate)
        case unreachable:
            assert_never(unreachable)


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
