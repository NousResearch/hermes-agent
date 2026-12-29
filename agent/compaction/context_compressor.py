"""Automatic context window compression: a cheap auxiliary model summarizes middle turns while head and
tail are protected (iterative summaries, token-budget tail, tool-output pruning first, scaled budgets)."""

import contextlib
import contextvars
import hashlib
import json
import logging
import sqlite3
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from agent.image_eviction_policy import outbound_image_retire_count, outbound_retired_image_ids
from agent.audio_eviction_policy import AUDIO_PART_TYPES, audio_part_context_tokens, strip_stale_audio_and_video
from agent.compaction.stubs import (
    ELISION_MARKER_MAX_LEN, elide, elide_middle, SKILL_PRUNED_MARKER_PREFIX, _MAX_PRUNED_SKILL_MARKERS,
    _PRUNED_TOOL_PLACEHOLDER, _PRUNE_MIN_CHARS, _extract_pruned_skill_names, _is_demotable_text,
    _is_protected_skill_row, _is_summary_stub, _skill_pruned_marker, _skill_view_failed, _str_arg, _sum_clarify,
    _summarize_tool_result, _summarize_tool_result_unguarded, _json_dict, _result_failure_suffix, ProactivePruneMixin,
    shortened_result, unfinished_outcome, fallback_tool_action, tool_calls_by_result_index, tool_output_text,
)
from agent.compaction.anchors import _LEAN_ANCHOR_HEADING
from agent.auxiliary_client import (
    CODEX_STREAM_STALL_MARKER,
    AuxiliaryExplicitCancellation,
    _coerce_llm_message,
    _message_field,
    aux_interrupt_protection,
    call_llm,
    extract_content_or_reasoning,
)
from agent.context_engine import ContextEngine, sanitize_memory_context
from agent.compaction.protocols import CooldownReader, class_provides
from agent.compaction.attempt import (
    DurableStateMixin, _GATEWAY_REPLY_POINTER_RE, _MEDIA_DIRECTIVE_RE, _NEWEST_TURN_ONLY_BUDGET_KEYS,
    _append_text_to_content, _authored_request_text, _bullets, _collect_path_mentions, _collect_paths_from_jsonish,
    _compact_fallback_turn, _content_length_for_budget, _estimate_msg_budget_tokens, _extract_tool_call_name_and_args,
    _last_assistant_index, _last_index_with_role, _memory_provider_section, _model_threshold_key_rank,
    _pending_tool_round, _reasoning_details_text_chars, _redact_compaction_text, _tc_get, _tool_calls_by_id,
    resolve_model_threshold, RAPID_REFILL_REASON, RefillWatch, CompactionWindowMixin, summary_tail_offset, summary_view,
    demote_stale_tail_tools, lean_tail_budget, lean_trigger_limit, is_demoted_stub, elide_keeping_skill_safety_rule,
    with_skill_safety_rule, without_skill_safety_rule, tail_cut_progress_floor,
)
from agent.compaction.media import (
    _MAX_KEEP_TOOL_IMAGES,
    _content_has_images,
    _image_payload,
    _is_image_part,
    _retire_stale_tool_result_images,
    _rewritten,
    _strip_historical_media,
    _strip_images_from_tool_msg,
    _summary_part_text,
    _tool_content_has_images,
    evict_stale_outbound_tool_images,
)
from agent.compaction.assembly import (
    OLD_QUOTE_LABEL, _COMPACTION_TAIL_MARKER, _NO_USER_TASK_SENTINEL,
    HandoffAndInflightMixin, _HandoffScan, _typed_user_text, _fresh_compaction_message_copy, _last_template_visible_role,
    _template_visible_role, is_before_summary, mark_rows_before_summary,
)
from agent.compaction.skills import (
    LEAN_TAIL_CAP_TOKENS, LEAN_TAIL_FLOOR_TOKENS, TAIL_MAX_CONTEXT_FRACTION, _LEAN_RECOVERY_HEADING,
    _LEAN_SESSION_LOG_HEADING, _LEAN_SESSION_LOG_SECTION, _LEAN_USER_MESSAGES_HEADING, _PRUNED_SKILLS_SECTION_HEADING,
    _SKILL_PRUNE_RECENT_WINDOW, _SYNTHETIC_USER_ROW_PREFIXES, _build_anchor_index, _build_recovery_footer,
    _build_verbatim_user_section, _collect_ghosted_skill_names, _collect_protected_skill_names,
    _reinject_pruned_skill_markers, _skill_view_call_sites, _synthetic_user_row, skill_view_names_by_call_id,
)
from agent.compaction.summary import (
    _TERMINAL_SUMMARY_FAILURES, _TRUNCATED_SUMMARY_MARKER, _classify_summary_failure,
    _is_hygiene_preagent_only_cooldown, _is_refusal_response, _is_summary_access_or_quota_error, _is_summary_refusal,
    _timeout_cooldown_rung, _response_finish_reason, _short_error_text, PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR,
    StaleHeldHistory, _archive_watermark_for, _prune_stale_reasoning_replay, _strip_persistence_markers,
    drop_shadowed_checkpoints, salvage_grown_transcript, stamp_db_persisted_markers, EPISTEMIC_STANCE_RULE,
    UNVERIFIED_HYPOTHESES_SECTION, carried_task, label_records_before_summary, SummaryDispatchMixin,
    SummaryGenerationMixin, format_tool_result_for_summary, render_tool_call_for_summary, render_tool_calls_for_summary,
)
from agent.compaction.summary_input import (
    TYPED_TURNS_POINTER, PreLlmSkipMixin, SummaryInputSamplingMixin, typed_summary_messages,
)
from agent.compaction.ui.telemetry import CompressionTelemetryMixin
from agent.compaction.cut_plan import (
    walk_tail_budget as _cut_walk_tail_budget,
)
from agent.compaction.guard import (
    GuardDecision, GuardSnapshot, Trigger, TriggerClass, block_reason as _guard_block_reason,
    evaluate_local as _guard_evaluate_local, is_tripped as _guard_is_tripped, trigger_class as _guard_trigger_class,
)
from agent.compaction.session import CompactionSession
from agent.compaction.policy import (
    DEFAULT_IMAGE_COST as _POLICY_DEFAULT_IMAGE_COST,
    CompactionPolicy,
    compute_threshold as _policy_compute_threshold,
)
from agent.error_classifier import ClassifiedError, FailoverReason, classify_api_error
from agent.message_metadata import data_use_requirement, stamp_data_use
from agent.prompt_builder import STEER_DISPLAY_KIND
from agent.model_metadata import (
    CHARS_PER_TOKEN, MINIMUM_CONTEXT_LENGTH, get_model_context_length, estimate_messages_tokens_rough, estimate_tokens_rough,
)
from agent.replayed_reasoning import codex_reasoning_replay_tokens, strip_opaque_replay_items
from agent.context_default_record import last_defaulted_context_length
from agent.redact import redact_derived_text, redact_sensitive_text
from session_rules import turns as _turns, voice_transcripts as _voice_transcripts
from session_rules.checkpoints import newest_checkpoint_carrier, without_checkpoints
from session_rules.turns import carry_summary_into_replay_sidecars, drop_stale_api_content
from persistence.core.errors import PersistenceError
from persistence.workers.vocabulary import PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY, PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY
from tools.todo_tool import TODO_INJECTION_HEADER
from tools.builtin.files.v4a import patch_shape
from tools.results import strip_archive_list
from session_rules.turns import (
    MODEL_ONLY_DISPLAY_METADATA_KEY, _content_text_for_contains, is_compaction_summary_message, is_compression_continuation_marker,
    split_user_originated_turn, user_originated_turn_view,
)
from session_rules.turns import (
    COMPRESSED_SUMMARY_HAS_USER_TURN_KEY, COMPRESSED_SUMMARY_METADATA_KEY, COMPRESSION_CONTINUATION_USER_CONTENT,
    HISTORICAL_TASK_HEADING, LEGACY_SUMMARY_PREFIX, MAX_ITERATIONS_SUMMARY_REQUEST, SUMMARY_PREFIX,
    _DB_PERSISTED_MARKER, _HANDOFF_MARKER_PREFIX, _HISTORICAL_SUMMARY_PREFIXES, _HISTORICAL_TASK_SECTION_RE,
    _IMAGE_PART_TYPES, _INFLIGHT_TASK_REPLAY_HEADER, _LEGACY_COMPRESSION_CONTINUATION_USER_CONTENT,
    _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER,
)

# The historical logger name: the stubs and attempt mixins log under it too, and log filters name it.
logger = logging.getLogger("agent.context_compressor")

# This module's earlier path. A process that loaded it before ``hermes update`` keeps that module object (and
# the compressors and summary-route pins it made) while code loaded after the update imports this path.
_PRIOR_PATHS = ("agent.context_compressor",)


def _prior_owned(name: str, kind: type) -> Any:
    """``name`` from the first pre-update copy of this module that really owns it, else None.

    A shim that is still executing is in ``sys.modules`` too but owns nothing yet, so it is skipped
    instead of hiding the real pre-update module behind it.
    """
    for old in _PRIOR_PATHS:
        prior = sys.modules.get(old)
        value = prior.__dict__.get(name) if prior is not None else None
        if isinstance(value, kind):
            return value
    return None


# Summary-route pin lives in a ContextVar (not on the shared compressor) so the retry after a stalled
# summary sees it while the detached stalled worker does not. A stall raises nothing, so the aux client's
# exception-path fallback never fires; the host pins a fallback route for exactly ONE retry (the sole aux
# call per compaction). The main-model retry must NOT re-issue the pin.
# ── Pinned summary route ───────────────────────────────────────────────── The summary call normally
# resolves its provider/model from ``auxiliary.compression``. One caller needs to override that for a single
# attempt: after the host's progress-aware timeout aborts a stalled summary (#78981),
# ``agent.compaction.conversation_compression`` re-runs compression with the route pinned to a configured
# ``fallback_chain`` entry. Nothing raised out of the stalled call, so the auxiliary client's own fallback
# handling — which only runs from its exception path — never saw that failure. A ContextVar, not an
# attribute on the compressor: the aborted worker is detached and still alive on the pool, and the
# compressor object is shared with it. Context is copied per worker (``propagate_context_to_thread``), so
# the pin reaches the retry's whole synchronous call chain and cannot leak into the stalled attempt or any
# unrelated auxiliary call. Coverage is the single ``_generate_summary`` LLM call only. That is one call per
# compression run (its only non-recursive call site is the compress path; the two recursive calls are the
# deliberate main-model retry that must NOT re-issue the pin). The summary call is the ONLY auxiliary LLM
# call a lean compaction attempt makes (#96603) — there are no sibling digest calls.
# A pre-update copy's ContextVar is reused so a pin set through either path reaches the summary call.
_SUMMARY_ROUTE_PIN: contextvars.ContextVar[Optional[dict[str, Any]]] = (
    _prior_owned("_SUMMARY_ROUTE_PIN", contextvars.ContextVar)
    or contextvars.ContextVar("hermes_summary_route_pin", default=None)
)

# ``timeout`` is included so a fallback entry keeps its own deadline.
_PINNED_ROUTE_FIELDS: tuple[str, ...] = ("provider", "model", "base_url", "api_key", "api_mode", "timeout")


@contextlib.contextmanager
def pin_summary_route(route: Optional[dict[str, Any]]):
    """Pin the next summary LLM call to an explicit route; ``None`` is a no-op. Re-entrant: restores the prior pin."""
    token = _SUMMARY_ROUTE_PIN.set(route if isinstance(route, dict) else None)
    try:
        yield
    finally:
        _SUMMARY_ROUTE_PIN.reset(token)


def take_pinned_summary_route() -> Optional[dict[str, Any]]:
    """Read and consume the pinned summary route (single use: the main-model retry must not re-issue it)."""
    route = _SUMMARY_ROUTE_PIN.get()
    if route is not None:
        _SUMMARY_ROUTE_PIN.set(None)
    return route


# Pinned route that names NO summary model: compress() skips the summary LLM and inserts its deterministic
# fallback summary instead (``abort_on_summary_failure`` still aborts). The host pins it when the summary
# route stalls again after a stall-class backoff already burned one idle window (#112420), so a provably
# unhealthy route degrades once instead of re-entering the same silent stream every turn.
DETERMINISTIC_SUMMARY_ROUTE: dict[str, Any] = {"label": "deterministic fallback summary", "deterministic": True}


def take_deterministic_summary_pin() -> bool:
    """Consume the pin when it is the deterministic sentinel; a real route (or no pin) is left in place."""
    route = _SUMMARY_ROUTE_PIN.get()
    if not (isinstance(route, dict) and route.get("deterministic") is True):
        return False
    _SUMMARY_ROUTE_PIN.set(None)
    return True


def _pinned_summary_call_kwargs() -> dict[str, Any]:
    """Consume the pinned route as explicit ``call_llm`` keyword arguments."""
    route = take_pinned_summary_route() or {}
    return {field: route[field] for field in _PINNED_ROUTE_FIELDS if route.get(field) not in (None, "")}


# Bounded probe: catch the restored head plus a few stacked handoff/ack turns
# without treating arbitrary summary-looking live-tail rows as proof of a resume.
_RESTART_HANDOFF_PROBE_EXTRA_MESSAGES = 4


_MIN_SUMMARY_TOKENS = 2000
_SUMMARY_RATIO = 0.20
# Summaries above ~10K tokens are themselves a context-pressure source.
_SUMMARY_TOKENS_CEILING = 10_000

# Prompt-side char cap on the serialized turn block (~40K tokens; head+tail kept,
# see _bound_summary_input). NEVER add a max_tokens wire cap on the summary call.
_SUMMARY_INPUT_MAX_CHARS = 160_000

_CHARS_PER_TOKEN = CHARS_PER_TOKEN
_SUMMARY_FAILURE_COOLDOWN_SECONDS = 600

# Fallback handoff preserves continuity anchors only, not a transcript copy.
_FALLBACK_SUMMARY_MAX_CHARS = 8_000
_FALLBACK_PREVIOUS_SUMMARY_MAX_CHARS = 3_000
_FALLBACK_TURN_MAX_CHARS = 700
_AUTO_FOCUS_MAX_TURNS = 3
_AUTO_FOCUS_TURN_MAX_CHARS = 260
_AUTO_FOCUS_MAX_CHARS = 700
_ACTIVE_TASK_MAX_CHARS = 1400
# Hard floor of verbatim recent messages when the budget is exhausted; using the
# full protect_last_n would recreate the nothing-compactable large-tool-output case.
_MAX_TAIL_MESSAGE_FLOOR = 8

# Under pressure, demote large tool outputs even inside the protected region but
# keep this many trailing messages verbatim.
_PRESSURE_KEEP_RECENT_MESSAGES = 3
# Newest image-bearing tool results kept verbatim; older image payloads retire
# even inside protect_last_n (matches the Anthropic adapter's keep-window).
# Native vision_analyze / computer_use screenshots that sit inside the protected tail cannot be demoted by
# pass 2, so they ride every later request until anti-thrash disables compression (#92699).
# Compaction window only. The send path's same-valued OUTBOUND_IMAGE_FLOOR (agent/image_eviction_policy.py)
# is a satisfiability floor with different semantics; do not merge the two.

# Below this window the threshold is floored (raise-only): at 50% the incompressible
# floor eats the reclaimed headroom and compaction re-fires every 1-2 turns.
_SMALL_CTX_WINDOW_LIMIT = 512_000
_SMALL_CTX_THRESHOLD_PERCENT = 0.75




# Per-section summarizer instructions, keyed by "the transcript has a real user turn". Wording
# is deliberately plain: Azure/OpenAI content filters have flagged stronger "injection" /
# "do not respond" framing. Prompt text is byte-pinned — restructure code around it only.


class ContextCompressor(
    SummaryGenerationMixin,
    HandoffAndInflightMixin,
    SummaryDispatchMixin, SummaryInputSamplingMixin, PreLlmSkipMixin, CompressionTelemetryMixin,
    ProactivePruneMixin, CompactionWindowMixin, DurableStateMixin, ContextEngine,
):
    """Default context engine: prune tool results, protect head/tail, summarize the middle
    with an LLM, and iteratively update the previous summary on later compactions."""

    # Declared defaults for every field the engine and its mixins read before (or without) ``__init__``:
    # a ``__new__`` double, a subclass that skips ``super().__init__`` and a half-built engine all read
    # the construction value instead of probing for the attribute.
    model: str = ""
    provider: str = ""
    base_url: str = ""
    api_mode: str = ""
    api_key: Any = ""
    max_tokens: Optional[int] = None
    tail_mode: str = "lean"
    min_tail_user_messages: int = 1
    _log_init_summary: bool = False
    # Set by __init__: the engine holds the route fields ``_resolve_context_length`` needs. A double built without
    # __init__ has no window to resolve until one is assigned (``context_length = n``).
    _window_resolvable: bool = False
    _resolved_context_length: Optional[int] = None
    _base_threshold_percent: Optional[float] = None
    _aux_context_ceiling: Optional[int] = None
    _structural_no_op_len: int = 0
    _summary_has_user_turn: Optional[bool] = None
    _summary_model_fallen_back: bool = False
    _last_aux_resolved_model: Optional[str] = None
    _active_compression_telemetry: Optional[dict[str, Any]] = None
    # Terminal summary failures, one flag per ``_TERMINAL_SUMMARY_FAILURES`` row (same order).
    _last_summary_auth_failure: bool = False
    _last_summary_network_failure: bool = False
    _last_summary_truncated_failure: bool = False
    _last_summary_empty_content_failure: bool = False
    _last_summary_overload_failure: bool = False
    _last_summary_server_failure: bool = False
    # ``AttemptOwner``: the bound session row and the attempt-ownership fields one compaction attempt claims.
    _session_db: Any = None
    _persistence: Any = None
    _session_id: str = ""
    _compression_attempt_generation: int = 0
    _compression_attempt_serial_lock: Any = None
    _compression_working_attempt_generation: Optional[int] = None
    _compression_cancelled_check: Any = None
    _compression_cancelled_check_owner: Optional[int] = None

    @property
    def name(self) -> str:
        return "compressor"

    @staticmethod
    def _summary_call_llm():
        return call_llm

    @staticmethod
    def _summary_monotonic() -> float:
        return time.monotonic()

    @staticmethod
    def _take_pinned_summary_call_kwargs() -> dict[str, Any]:
        return _pinned_summary_call_kwargs()

    def on_session_reset(self) -> None:
        """Reset all per-session state for /new or /reset."""
        super().on_session_reset()
        self._forget_prepared_summary()
        self._reset_session_compaction_state()

    def _emit_init_summary_once(self) -> None:
        """Emit the init log line once, on first context-length resolution (keeps __init__ non-blocking)."""
        if not self._log_init_summary:
            return
        self._log_init_summary = False
        logger.info(
            "Context compressor initialized: model=%s context_length=%d threshold=%d (%.0f%%) "
            "target_ratio=%.0f%% tail_budget=%d provider=%s base_url=%s",
            self.model, self._resolved_context_length, self.threshold_tokens,
            self.threshold_percent * 100, self.summary_target_ratio * 100,
            self.tail_token_budget,
            self.provider or "none", self.base_url or "none",
        )

    def _resolve_context_length(self) -> int:
        """Resolve and cache the model's context length on first access."""
        if self._resolved_context_length is None:
            self._resolved_context_length = get_model_context_length(
                self.model, base_url=self.base_url, api_key=self.api_key, config_context_length=self._config_context_length,
                provider=self.provider, custom_providers=self.custom_providers)
            self._context_default = (self.model, self.base_url, last_defaulted_context_length())  # agent.compaction.anchors label
            # Raise-only small-context floor; must run after context_length resolves and before threshold_tokens derives.
            if self._base_threshold_percent is not None:  # None only on a double that skipped __init__
                self.threshold_percent = self._effective_threshold_percent(
                    self._resolved_context_length, self._base_threshold_percent)
            self._emit_init_summary_once()
        return self._resolved_context_length

    @property
    def context_length(self) -> int:
        return self._resolve_context_length()

    def _known_context_length(self) -> int:
        """The window, or 0 for a double built without ``__init__`` that was never given one."""
        if not self._window_resolvable and self._resolved_context_length is None:
            return 0
        return self.context_length

    @context_length.setter
    def context_length(self, value: int) -> None:
        # Re-assigning the SAME window must not wipe runtime corrections to derived budgets.
        if value == self._resolved_context_length:
            return
        self._resolved_context_length = value
        # Re-apply the raise-only floor so percent and tokens derive from the same window.
        _base = self._base_threshold_percent
        if _base is not None:
            self.threshold_percent = self._effective_threshold_percent(value, _base)
        self._threshold_tokens = self._tail_token_budget = self._max_summary_tokens = None
        self._emit_init_summary_once()

    @property
    def threshold_tokens(self) -> int:
        if self._threshold_tokens is None:
            # Resolve the window first: it may floor threshold_percent as a side effect.
            _ctx = self.context_length
            self._threshold_tokens = self._compute_threshold_tokens(_ctx, self.threshold_percent, self.max_tokens)
            self._apply_threshold_tokens_cap()
        return self._threshold_tokens

    @threshold_tokens.setter
    def threshold_tokens(self, value: int) -> None:
        self._threshold_tokens = value

    @property
    def tail_token_budget(self) -> int:
        if self._tail_token_budget is None:
            if self.tail_mode == "lean":
                # Lean mode: tail is a small clamped recency window; the summary carries continuity.
                budget = lean_tail_budget(self.context_length, self.threshold_tokens)
            else:
                budget = int(self.threshold_tokens * self.summary_target_ratio)
            if self.context_length > 0:
                budget = min(budget, int(self.context_length * TAIL_MAX_CONTEXT_FRACTION))
            self._tail_token_budget = max(1, budget)
        return self._tail_token_budget

    @tail_token_budget.setter
    def tail_token_budget(self, value: int) -> None:
        self._tail_token_budget = value

    @property
    def policy(self) -> CompactionPolicy:
        """Frozen ``CompactionPolicy`` snapshot reflecting this compressor's resolved window and budgets."""
        ctx = self.context_length
        learned = self.__dict__.get("_learned_image_tokens")
        img_cost = learned if isinstance(learned, int) and learned > 0 else _POLICY_DEFAULT_IMAGE_COST
        return CompactionPolicy(
            enabled=True,
            context_length=ctx,
            threshold=self.threshold_tokens,
            tail_budget=self.tail_token_budget,
            protect_first_n=self.protect_first_n,
            protect_last_n=self.protect_last_n,
            max_attempts=3,
            abort_on_failure=bool(self.abort_on_summary_failure),
            input_window=self._effective_input_window(ctx, self.max_tokens),
            image_cost=img_cost,
        )

    @property
    def compaction_session(self) -> CompactionSession:
        """The session every automatic admission is decided by: its window follows :attr:`policy`
        (not the base ``engine_policy``) and its latches are adopted from this compressor's durable
        fields on every read."""
        session = self._compaction_session
        if session is None:
            session = self._compaction_session = CompactionSession(self.policy)
        else:
            session.rebase(self.policy)
        session.guard_snapshot = self._guard_snapshot()
        return session

    @property
    def max_summary_tokens(self) -> int:
        if self._max_summary_tokens is None:
            self._max_summary_tokens = min(int(self.context_length * 0.05), _SUMMARY_TOKENS_CEILING)
        return self._max_summary_tokens

    @max_summary_tokens.setter
    def max_summary_tokens(self, value: int) -> None:
        self._max_summary_tokens = value

    def on_session_end(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        """Clear all per-session compaction state at a real session boundary.
        Session end (CLI exit, gateway expiry, id rotation) — NOT /new or /reset. Every per-session
        flag/counter can contaminate the next live session (suppressed compression, stale cooldowns,
        misleading warnings), so the whole surface is reset here.

        Session end (CLI exit, gateway expiry, session-id rotation) goes through this method rather than
        ``on_session_reset()`` (/new, /reset). The original fix (#38788) only cleared ``_previous_summary``,
        but the same cross-session contamination risk applies to every per-session variable that
        ``on_session_reset()`` clears: stale ``_ineffective_compression_count`` can suppress compression in
        a subsequent live session; ``_summary_failure_cooldown_until`` can block summary generation;
        ``_last_compress_aborted`` can make callers think compression is still aborted;
        ``_last_aux_model_failure_*`` can surface stale error warnings; ``_last_summary_dropped_count`` /
        ``_last_summary_fallback_used`` can produce misleading user warnings.
        """
        self._save_prepared_summary()
        self._reset_session_compaction_state()

    def _reset_real_usage_pairing(self) -> None:
        """Forget the real-usage state read by real_usage_pending()."""
        self.last_real_prompt_tokens = self.last_compression_rough_tokens = 0
        self.awaiting_real_usage_after_compression = self._provider_omits_usage = False

    def forget_transcript_summary(self) -> None:
        """Drop the cached previous summary and its user-turn provenance so the next pass re-reads both from
        the transcript's handoff. Called at a session reset and after every in-place commit: another writer
        may compact the same session before this compressor's next pass, and a cached copy would win over
        that newer handoff (``_scan_window_handoffs`` only reads the transcript when the cache is empty)."""
        # A handoff may carry role="user" only for alternation, so role alone can't prove a human turn existed.
        self._previous_summary = self._summary_has_user_turn = None

    def _reset_session_compaction_state(self) -> None:
        """Shared per-session reset for /new, /reset and session end."""
        if self._compaction_session is not None:
            self._compaction_session.reset()
        self.forget_transcript_summary()
        self._last_summary_error = None
        self._last_aux_model_failure_error = self._last_aux_model_failure_model = None
        # The model the aux lane actually resolved for the most recent summary call (an ``auto`` route
        # may differ from ``summary_model``/``model``). Recorded so a failed auto-resolved model is
        # named in the user-visible warning and falls back to the main model (#116472).
        self._last_aux_resolved_model = None
        self._consecutive_timeout_failures = self._consecutive_truncation_failures = 0
        # Sustained-overload escalation bookkeeping (#123167): per-session, reset by success.
        self._consecutive_overload_aborts = 0
        self._last_summary_overload_degraded = False
        # Turns unrecoverably dropped by a static fallback, so callers can warn.
        self._last_summary_dropped_count = 0
        self._last_summary_fallback_used = self._last_feasibility_skip = False
        self._last_compression_savings_pct = 100.0
        self._ineffective_compression_count = 0
        # Wall-clock probe deadline; 0.0 = unarmed (durable copy re-read via _load_anti_thrash_recovery_deadline).
        self._anti_thrash_recovery_deadline = self._structural_no_op_backoff_until = 0.0
        self._structural_no_op_len = 0
        # Observability only; never feeds the strike latch or the fallback streak.
        self._prellm_skip_count = 0
        # Only a healthy completed summary resets this; ordinary fitting responses do not.
        self._fallback_compression_streak = 0
        # Wall-clock time of the next summary-model probe while the fallback streak benches it; 0.0 = unarmed.
        self._fallback_probe_at = 0.0
        # Armed at a completed boundary; consumed by the next real prompt count in update_from_response().
        self._verify_compaction_cleared_threshold, self._refill_watch = False, RefillWatch()
        # Lets the boundary wrapper tell a completed rewrite from a no-op without inferring from length.
        self._last_compression_made_progress = False
        # Transient summary errors must not block a fresh session.
        self._summary_failure_cooldown_until = 0.0
        # True while the local cooldown failed to persist: an empty durable row then means unknown, not cleared.
        self._cooldown_persist_failed = False
        # Callers read this to know compression was attempted but aborted (freeze until manual /compress).
        self._last_compress_aborted = self._last_compress_refused_would_grow = False
        self._context_probed = self._context_probe_persistable = False
        self._reset_real_usage_pairing()
        self._last_compression_telemetry = self._active_compression_telemetry = None
        self._compression_telemetry_seed = None
        self._reset_proactive_prune_rearm()

    def bind_session_state(self, session_db: Any = None, session_id: str = "", *, persistence: Any = None) -> None:
        """Bind the current session row so durable cooldowns can round-trip. ``persistence`` is the storage
        interface handle beside ``session_db``; binding the same store again without one keeps its handle."""
        same_session = (session_id or "") == self._session_id
        if not same_session:
            self._save_prepared_summary()
        if persistence is None and session_db is not None and session_db is self._session_db:
            persistence = self._persistence
        self._session_db, self._persistence = session_db, persistence
        self._session_id = session_id or ""
        self._summary_failure_cooldown_until = 0.0
        self._cooldown_persist_failed = False
        self._last_summary_error = None
        self._consecutive_truncation_failures = self._fallback_compression_streak = self._consecutive_overload_aborts = 0
        self._consecutive_timeout_failures = self._persisted_timeout_streak()
        self._ineffective_compression_count = self._prellm_skip_count = 0
        self._anti_thrash_recovery_deadline = self._structural_no_op_backoff_until = self._fallback_probe_at = 0.0
        self._reset_proactive_prune_rearm()
        self.get_active_compression_failure_cooldown()
        self._load_fallback_compression_streak()
        self._load_ineffective_compression_count()
        self._load_anti_thrash_recovery_deadline()
        self._load_fallback_probe_at()
        self._load_consecutive_overload_aborts()
        self._load_proactive_prune_rearm_tokens()
        self._restore_compression_count(carry=same_session)

    def _restore_compression_count(self, *, carry: bool) -> None:
        """Restore the committed-compaction count from the bound row (#146153).

        Binding another session takes that row's count: a resumed or rebuilt compressor continues it instead of
        counting from 0. With ``carry`` (the same session again, or a commit this compressor just made) the
        count never drops: the higher of memory and row wins and a higher memory count is written back. No row
        (unbound, or no store) leaves memory as it was."""
        found, stored = self._durable_read("get_compression_count", "compression count", int, 0)
        if not found:
            return
        stored = stored or 0
        if not carry or stored > self.compression_count:
            self.compression_count = stored
        elif self.compression_count > stored:
            self._durable_write("set_compression_count", "compression count", self.compression_count)

    def sync_durable_compression_count(self) -> None:
        """Merge memory and the bound row's committed-compaction count (a rotation's carry); never lowers either."""
        self._restore_compression_count(carry=True)

    def record_committed_compaction_count(self) -> None:
        """Count one committed compaction on the bound row (#146153): the row's count plus one becomes the count.

        The row, not memory, is the base: ``compress()`` counts every attempt it summarizes, including one the
        caller then refused or rolled back, and only committed compactions belong on the row. When the row cannot
        be read or written (unbound, or a store that does not take the write) memory keeps ``compress()``'s count."""
        found, stored = self._durable_read("get_compression_count", "compression count", int, 0)
        count = (stored or 0) + 1
        if found and self._durable_write("set_compression_count", "compression count", count):
            self.compression_count = count

    def on_session_start(self, session_id: str, **kwargs) -> None:
        """Bind session-scoped compression state for a new or resumed session."""
        super().on_session_start(session_id, **kwargs)
        boundary_reason = kwargs.get("boundary_reason")
        old_session_id = kwargs.get("old_session_id")
        if "session_db" in kwargs:
            session_db, persistence = kwargs["session_db"], kwargs.get("persistence")
        else:
            session_db, persistence = self._session_db, self._persistence
        previous_fallback_streak = self._fallback_compression_streak
        previous_ineffective_count = self._ineffective_compression_count
        previous_overload_aborts = self._consecutive_overload_aborts
        previous_probe_at = self._fallback_probe_at
        previous_compression_count = self.compression_count
        if boundary_reason == "compression" and old_session_id:
            # Parent row carries the streak/strike state across the rotation.
            def _parent(method: str, label: str, current: int) -> int:
                found, value = self._durable_read(method, label, int, 0, session_db=session_db, session_id=old_session_id,
                                                  persistence=persistence)
                return value if found and value is not None else current

            previous_fallback_streak = _parent(
                "get_compression_fallback_streak", "compression parent fallback streak", previous_fallback_streak,
            )
            previous_ineffective_count = _parent(
                "get_compression_ineffective_count", "compression parent ineffective count", previous_ineffective_count,
            )
            previous_overload_aborts = _parent(
                "get_compression_overload_streak", "compression parent overload streak", previous_overload_aborts,
            )
            previous_compression_count = max(previous_compression_count, _parent(
                "get_compression_count", "compression parent count", previous_compression_count,
            ))
        self.bind_session_state(session_db, session_id, persistence=persistence)
        if boundary_reason == "compression":
            # Rotation creates a fresh child row first; carry the streak until boundary bookkeeping persists it.
            self._fallback_compression_streak = previous_fallback_streak
            # The bench probe deadline lives in the model-config blob, which the child row lacks.
            self._set_fallback_probe_at(previous_probe_at)
            # No later bookkeeping writes the strike counter, so persist it onto the child row now (#54923).
            if self._ineffective_compression_count != previous_ineffective_count:
                self._ineffective_compression_count = previous_ineffective_count
                self._persist_ineffective_compression_count()
            # Same for the sustained-overload budget: nothing else writes the child row at the boundary.
            if self._consecutive_overload_aborts != previous_overload_aborts:
                self._consecutive_overload_aborts = previous_overload_aborts
                self._persist_consecutive_overload_aborts()
            # The rotated child continues the parent's compaction count (#146153).
            if previous_compression_count > self.compression_count:
                self.compression_count = previous_compression_count
                self.sync_durable_compression_count()

    def _load_proactive_prune_rearm_tokens(self) -> None:
        """Restore the cache-boundary runway and the cold-prune credit for a resumed durable session."""
        self._proactive_prune_rearm_tokens = self._durable_value_or(
            self._proactive_prune_rearm_tokens, "get_session_model_config_value", "proactive prune runway", int, 0,
            PROACTIVE_PRUNE_REARM_MODEL_CONFIG_KEY, 0)
        self._proactive_prune_cold_credit = self._durable_value_or(
            self._proactive_prune_cold_credit, "get_session_model_config_value", "proactive prune runway", int, 0,
            PROACTIVE_PRUNE_COLD_CREDIT_MODEL_CONFIG_KEY, 0)

    def _clear_durable_proactive_prune_rearm(self) -> None:
        """Best-effort removal of the persisted prune-runway keys; transcript untouched."""
        self._durable_write("patch_session_model_config", "proactive prune runway clear", dict(PROACTIVE_PRUNE_MODEL_CONFIG_CLEAR))

    def _persist_fallback_compression_streak(self) -> None:
        self._durable_write("set_compression_fallback_streak", "compression fallback streak", self._fallback_compression_streak)

    def _load_consecutive_overload_aborts(self) -> None:
        """Restore the sustained-overload budget so a fresh compressor bound to a resumed session
        inherits it (#123167 review P1; same contract as the fallback streak, #100185)."""
        self._consecutive_overload_aborts = self._durable_value_or(
            self._consecutive_overload_aborts, "get_compression_overload_streak", "compression overload streak", int, 0)

    def _persist_consecutive_overload_aborts(self) -> None:
        self._durable_write("set_compression_overload_streak", "compression overload streak", self._consecutive_overload_aborts)

    def _clear_terminal_summary_failures(self) -> None:
        """Clear every terminal summary-failure flag."""
        self._last_summary_auth_failure = self._last_summary_network_failure = False
        self._last_summary_truncated_failure = self._last_summary_empty_content_failure = False
        self._last_summary_overload_failure = self._last_summary_server_failure = False

    def _terminal_summary_failure_flags(self) -> tuple[bool, ...]:
        """Each terminal summary-failure flag, in ``_TERMINAL_SUMMARY_FAILURES`` order."""
        return (
            self._last_summary_auth_failure, self._last_summary_network_failure, self._last_summary_truncated_failure,
            self._last_summary_empty_content_failure, self._last_summary_overload_failure,
            self._last_summary_server_failure,
        )

    def _reset_consecutive_overload_aborts(self) -> None:
        """Zero the sustained-overload budget and ALWAYS write the row: the in-memory count is not
        authoritative when two agents share a session, so skipping the write would let another
        agent's streak survive a success or runtime switch."""
        self._consecutive_overload_aborts = 0
        self._persist_consecutive_overload_aborts()

    def _increment_consecutive_overload_aborts(self) -> None:
        """Count one overload abort. The bound row is bumped atomically and is authoritative, so two
        agents on one session cannot lose a strike; memory-only when unbound or the row is missing."""
        found, streak = self._durable_read(
            "increment_compression_overload_streak", "compression overload streak increment", int, 0,
        )
        self._consecutive_overload_aborts = streak if found and streak else self._consecutive_overload_aborts + 1

    def _load_ineffective_compression_count(self) -> None:
        """Load the durable anti-thrash strike count so a restart never disarms a guard."""
        self._ineffective_compression_count = self._durable_value_or(
            self._ineffective_compression_count, "get_compression_ineffective_count", "compression ineffective count", int, 0)

    def _persist_ineffective_compression_count(self) -> None:
        self._durable_write("set_compression_ineffective_count", "compression ineffective count", self._ineffective_compression_count)

    def _load_anti_thrash_recovery_deadline(self) -> None:
        """Restore the durable recovery deadline (wall-clock epoch); missing storage leaves it disarmed.

        See #100185.
        """
        self._anti_thrash_recovery_deadline = self._durable_value_or(
            self._anti_thrash_recovery_deadline, "get_compression_recovery_deadline", "compression recovery deadline",
            float, 0.0)

    def _set_anti_thrash_recovery_deadline(self, deadline: float) -> None:
        """Set the recovery deadline, persisting on change only (0 = disarmed)."""
        if deadline == self._anti_thrash_recovery_deadline:
            return
        self._anti_thrash_recovery_deadline = deadline
        self._durable_write("set_compression_recovery_deadline", "compression recovery deadline", deadline)

    def _record_ineffective_compression_verdict(self, count: int) -> None:
        """Set the anti-thrash strike counter; persists only on change."""
        if count == self._ineffective_compression_count:
            return
        self._ineffective_compression_count = count
        self._persist_ineffective_compression_count()

    def _record_structural_no_op(self, reason: str, n_messages: int = 0) -> None:
        """Defer retries after a structural no-op WITHOUT striking the anti-thrash breaker.
        Nothing eligible existed, so nothing was "ineffective"; striking would permanently disarm
        auto-compaction on short sessions. The backoff still stops per-turn re-scans. It is a
        verdict about THIS transcript shape: a serving process that keeps the compressor across
        turns (the gateway daemon) lifts it as soon as the transcript has grown (``compress``)."""
        self._structural_no_op_backoff_until = time.monotonic() + self._STRUCTURAL_NO_OP_BACKOFF_SECONDS
        self._structural_no_op_len = int(n_messages or 0)
        if not self.quiet_mode:
            logger.warning(
                "Compression skipped (%s): retrying in %.0fs (structural no-op backoff)", reason,
                self._STRUCTURAL_NO_OP_BACKOFF_SECONDS,
            )

    def record_rejected_compaction(self) -> None:
        """One ineffective strike for a pre-commit rejection; no real-usage arming or streak change (nothing committed)."""
        self._record_ineffective_compression_verdict(self._ineffective_compression_count + 1)
        if not self.quiet_mode:
            logger.warning(
                "Compaction rejected before commit (would grow the transcript); ineffective_compression_count=%d",
                self._ineffective_compression_count,
            )

    def record_completed_compaction(self, *, used_fallback: bool = False, feasibility_skip: bool = False) -> None:
        """Record one completed boundary; ``feasibility_skip`` is streak-neutral but still arms the real-usage verdict."""
        # A completed boundary proves compressibility: lift any structural no-op backoff.
        self._structural_no_op_backoff_until = 0.0
        self._verify_compaction_cleared_threshold = True
        if feasibility_skip:
            # A deliberate pre-LLM summary skip (#60451, benched model) is not a summary-quality verdict: it must
            # neither extend a fallback streak (the streak decides whether the summary model is called)
            # nor reset one (a skip proves nothing about the summary model's health).
            if not self.quiet_mode:
                logger.info(
                    "Compaction completed via pre-LLM summary skip; fallback_compression_streak unchanged (%d)",
                    self._fallback_compression_streak,
                )
            return
        if used_fallback:
            self._fallback_compression_streak += 1
            if not self.quiet_mode:
                logger.warning(
                    "Compaction completed with a deterministic fallback summary. fallback_compression_streak=%d",
                    self._fallback_compression_streak,
                )
        elif self._fallback_compression_streak:
            self._fallback_compression_streak = 0
        self._persist_fallback_compression_streak()
        # Any completed boundary (incl. the degraded fallback) settles the overload budget (#123167).
        self._reset_consecutive_overload_aborts()

    def get_active_compression_failure_cooldown(self, *, refresh: bool = False) -> Optional[dict[str, Any]]:
        """Return the live compression-failure cooldown for the bound session."""
        if refresh:
            # Rollback must distinguish an authoritative empty row from a failed read; the return value can't.
            self._last_cooldown_refresh_was_authoritative = None
        now_mono = time.monotonic()
        local_state = None
        local_remaining = self._summary_failure_cooldown_until - now_mono
        if local_remaining > 0:
            local_state = {
                "cooldown_until": time.time() + local_remaining, "remaining_seconds": local_remaining,
                "error": self._last_summary_error,
            }
            if not refresh:
                return local_state
        session_db = self._session_db
        store = self._store_interface()
        reader = session_db if session_db and store is None and class_provides(session_db, CooldownReader) else None
        if not self._session_id or (reader is None and store is None):
            return local_state
        try:
            if store is not None:
                now = time.time()
                cooldown = store.messages.read_compression_cooldown(self._session_id, now)
                state = None if cooldown is None else {
                    "cooldown_until": cooldown.until, "remaining_seconds": cooldown.until - now, "error": cooldown.error}
            else:
                state = reader.get_compression_failure_cooldown(self._session_id) if reader is not None else None
        except Exception as exc:
            if refresh:
                self._last_cooldown_refresh_was_authoritative = False
            if isinstance(exc, (sqlite3.Error, PersistenceError)):
                logger.debug("compression failure cooldown lookup failed: %s", exc)
            return local_state
        if refresh:
            self._last_cooldown_refresh_was_authoritative = True
        remaining_seconds = float(state.get("remaining_seconds") or 0.0) if state else 0.0
        if state is None or remaining_seconds <= 0:
            # Local cooldown never reached the DB, so an empty row is not evidence it was cleared; keep local.
            if refresh and local_state is not None and self._cooldown_persist_failed:
                return local_state
            if refresh:
                self._summary_failure_cooldown_until, self._last_summary_error = 0.0, None
            return None
        # Hygiene-only cooldowns share the column but are not a 429/aux fault; the in-agent compressor may run.
        # A hygiene write may have overwritten an aux-model row; drop the in-memory cooldown too.
        # Hygiene watchdog timeouts and turn-hold deferrals persist the same column so the pre-agent pass
        # can skip (#74136), but they are not evidence of a 429/aux-model fault. The in-conversation
        # compressor has its own budget and must still be allowed to run (#86972).
        if _is_hygiene_preagent_only_cooldown(state.get("error")):
            self._summary_failure_cooldown_until, self._last_summary_error = 0.0, None
            return None
        self._summary_failure_cooldown_until = now_mono + remaining_seconds
        self._last_summary_error = state.get("error")
        self._cooldown_persist_failed = False
        return {
            "cooldown_until": float(state.get("cooldown_until") or 0.0), "remaining_seconds": remaining_seconds,
            "error": self._last_summary_error,
        }

    def _record_compression_failure_cooldown(self, cooldown_seconds: float, error: Optional[str]) -> None:
        # Never shorten a longer live deadline; record the latest error text only.
        self._summary_failure_cooldown_until = max(self._summary_failure_cooldown_until, time.monotonic() + float(cooldown_seconds))
        # A later stall or timeout records the latest error text but keeps the later of the two clocks. See
        # #96775.
        self._last_summary_error = error
        cooldown_until = time.time() + max(0.0, self._summary_failure_cooldown_until - time.monotonic())
        if not self._session_db or not self._session_id:
            return
        # A store without the recorder or a failed write both leave the durable row unauthoritative.
        self._cooldown_persist_failed = not self._durable_write(
            "record_compression_failure_cooldown", "compression failure cooldown", cooldown_until, error,
        )

    def record_timeout_failure(self, error: str, failure_kind: str = "timeout") -> None:
        """Consecutive timeout/stall via the ladder; error persisted as ``backoff:<kind>:strategy=<tail_mode>`` for restarts."""
        stamped = f"backoff:{failure_kind or 'timeout'}:strategy={self.tail_mode or 'unknown'}: {error}"
        self._consecutive_timeout_failures += 1
        seconds = float(_timeout_cooldown_rung(self._consecutive_timeout_failures))
        # The first rung (60s) is shorter than the default idle stall window (120s): the next oversized turn
        # re-entered the same silent route ~1 min after burning the full window (#112420). A stall cooldown
        # can never be shorter than the window that just failed to show progress.
        with contextlib.suppress(Exception):
            from agent.compaction.conversation_compression import resolve_context_compression_timeouts
            idle, _ceiling = resolve_context_compression_timeouts()
            seconds = max(seconds, float(idle))
        self._record_compression_failure_cooldown(seconds, stamped)

    def _clear_compression_failure_cooldown(self) -> None:
        # Fence check BEFORE cooldown-clear: a late cancelled worker must not undo the host's timeout cooldown.
        # Class-qualified helper calls: tests bind this single method onto a bare stub.
        if ContextCompressor._compression_cancelled(self):
            logger.info("Skipping compression cooldown clear: host already cancelled this compression attempt")
            return
        self._summary_failure_cooldown_until, self._last_summary_error = 0.0, None
        self._consecutive_timeout_failures = self._consecutive_truncation_failures = 0
        self._cooldown_persist_failed = False
        ContextCompressor._durable_write(self, "clear_compression_failure_cooldown", "compression failure cooldown clear")

    def _compression_cancelled(self) -> bool:
        """Read the host-owned cooperative cancellation signal, if installed."""
        # #76354 review F4: fence check BEFORE cooldown-clear. A late worker whose host already timed out
        # (and recorded a timeout cooldown) must not undo that cooldown when its summary eventually
        # succeeds. The hook is installed by compress_context for the duration of the fenced call; when it
        # reports cancellation, keep the host's cooldown.
        cancelled_check = self._compression_cancelled_check
        if not callable(cancelled_check):
            return False
        try:
            return bool(cancelled_check())
        except Exception:
            logger.debug("compression cancellation check failed", exc_info=True)
            return False

    def _derive_trigger(self, model: str, context_length: int, provider: str) -> tuple[float, float, int]:
        """``(base_percent, effective_percent, threshold_tokens)`` for a model/window, from the raw config
        value so a switch away from an overridden model falls back correctly. Pure: the one place the
        trigger math lives, shared by ``update_model`` and the switch guard's preview so the number the
        guard quotes is the number the compressor installs (#83450). Excludes the auxiliary-summariser
        ceiling, which the feasibility probe re-derives per runtime."""
        base_percent = resolve_model_threshold(model, self.model_thresholds, self._config_threshold_percent, provider)
        effective_percent = self._effective_threshold_percent(context_length, base_percent)
        threshold = self._compute_threshold_tokens(context_length, effective_percent, self.max_tokens)
        cap = self._effective_threshold_cap(context_length)
        if cap is not None:
            threshold = min(threshold, cap)
        return base_percent, effective_percent, threshold

    def _effective_threshold_cap(self, context_length: int) -> int | None:
        """The configured ``threshold_tokens`` cap clamped to the window; None when no cap is configured."""
        cap = self.threshold_tokens_cap
        return min(cap, context_length) if cap is not None and cap > 0 else None

    def preview_threshold_tokens(self, model: str, context_length: int, provider: str = "") -> int:
        """The trigger ``update_model`` would install, without mutating state."""
        return self._derive_trigger(model, context_length, provider)[2]

    def apply_config(
        self, *, threshold_percent: float = 0.50, model_thresholds: Mapping[str, float] | None = None,
        threshold_tokens_cap: Any = None, summary_target_ratio: float = 0.20, protect_last_n: int = 20,
        min_tail_user_messages: int = 1, proactive_prune_tokens: int = 0,
        proactive_prune_min_result_chars: int = 8000, proactive_prune_min_reclaim_tokens: int = 4096,
        tail_mode: str = "lean",
    ) -> None:
        """Install the config-derived knobs, normalised as construction does; ``__init__`` calls this too.

        The defaults are the constructor's, so an omitted keyword restores what a fresh compressor would
        hold: a live config edit that removed a key gets the construction value without reading
        ``__init__``'s signature. The model, route, window and session state are left alone; the cached
        trigger and tail budget are dropped so the next read re-derives them from the new percent and cap.
        """
        # "lean" = small clamped tail + verbatim-user summary section; "legacy" = 0.20*window tail.
        self.tail_mode = tail_mode if tail_mode in ("legacy", "lean") else "lean"
        # Per-model overrides (longest substring match wins); floor applied on top.
        self.model_thresholds = dict(model_thresholds or {})
        # Raw config value, before override/floor; fallback when switching to a model with no override.
        self._config_threshold_percent = threshold_percent
        self._base_threshold_percent = resolve_model_threshold(
            self.model, self.model_thresholds, threshold_percent, self.provider)
        self._configured_threshold_percent = self._base_threshold_percent
        # The raise-only small-context floor needs the window; before it resolves, the base percent stands
        # (_resolve_context_length applies the floor on first resolution).
        resolved = self._resolved_context_length
        self.threshold_percent = (self._base_threshold_percent if resolved is None
                                  else self._effective_threshold_percent(resolved, self._base_threshold_percent))
        # Effective trigger = min(ratio threshold, cap); re-applied in update_model().
        self.threshold_tokens_cap = self._coerce_threshold_tokens_cap(threshold_tokens_cap)
        self.protect_last_n = protect_last_n
        # Proactive prune runs independently of the full-compression trigger. 0 = disabled.
        self.proactive_prune_tokens = int(proactive_prune_tokens or 0)
        # Floor at 200 chars: below that a summary can exceed what it replaces and pass 2 re-summarizes
        # its own output every turn. Configured 0 keeps the 8000 default via `or`.
        self.proactive_prune_min_result_chars = max(_PRUNE_MIN_CHARS, int(proactive_prune_min_result_chars or 8000))
        # Every commit breaks the prompt-cache prefix; require a meaningful reclaim batch so fires are episodic.
        self.proactive_prune_min_reclaim_tokens = max(0, int(proactive_prune_min_reclaim_tokens or 0))
        self.min_tail_user_messages = min_tail_user_messages
        self.summary_target_ratio = max(0.10, min(summary_target_ratio, 0.80))
        self._threshold_tokens = self._tail_token_budget = None

    def update_model(
        self, model: str, context_length: int, base_url: str = "", api_key: Any = "", provider: str = "",
        api_mode: str = "", max_tokens: int | None = None,
    ) -> None:
        """Update model info after a model switch or fallback activation."""
        runtime_changed = (model, provider, base_url, api_mode) != (self.model, self.provider, self.base_url, self.api_mode)
        self.model, self.base_url, self.api_key, self.provider, self.api_mode = model, base_url, api_key, provider, api_mode
        self.context_length = context_length
        # max_tokens=None means "unspecified": keep the existing output reservation.
        # A switch that genuinely changes the output budget passes the new value explicitly. (#43547)
        if max_tokens is not None:
            self.max_tokens = self._coerce_max_tokens(max_tokens)
        if runtime_changed:
            # The aux ceiling was probed against the previous main runtime (an "auto" aux route follows the
            # main model); the caller re-runs the feasibility probe. A same-runtime recompute (overflow-reported
            # window, grown local window, tier cap) keeps it: the summariser did not change (#114707).
            self._aux_context_ceiling = None
        self._base_threshold_percent, self.threshold_percent, self.threshold_tokens = self._derive_trigger(
            model, context_length, provider)
        self._apply_threshold_tokens_cap()
        # Reset to None so the property recomputes via the mode-aware path (not the legacy formula).
        self._tail_token_budget = None
        _ = self.tail_token_budget  # eager recompute, same timing as before
        self.max_summary_tokens = min(int(context_length * 0.05), _SUMMARY_TOKENS_CEILING)
        # Old usage cannot price a new model; clear without arming the post-compaction latch.
        self.last_prompt_tokens = self.last_completion_tokens = self.last_total_tokens = 0
        self._reset_real_usage_pairing()
        # Strikes were judged against the previous threshold; void them durably too.
        self._record_ineffective_compression_verdict(0)
        self._refill_watch.reset()
        self._prellm_skip_count = 0
        if runtime_changed:
            self._fallback_compression_streak = 0
            self._persist_fallback_compression_streak()
            # Cooldowns are scoped to the failed model/provider; a switch gets an immediate attempt.
            self._clear_compression_failure_cooldown()
            # The overload budget rode those cooldowns; a new runtime restarts it too.
            self._reset_consecutive_overload_aborts()
        self._verify_compaction_cleared_threshold = self._last_compression_made_progress = False
        # Runway was computed against the previous model's trigger; clear the durable copy too.
        self._reset_proactive_prune_rearm()
        self._clear_durable_proactive_prune_rearm()

    # When the MINIMUM_CONTEXT_LENGTH floor binds on a small window, trigger near the top instead.
    _MIN_CTX_TRIGGER_RATIO = 0.85

    # Anti-thrash recovery: after this long blocked, allow ONE probe (counters drop to 1 strike).
    # Anti-thrash recovery window (#14694): once the ineffective breaker trips, automatic
    # compaction stays blocked for this long, then ONE probe attempt is allowed (the count drops to 1 strike,
    # so another ineffective pass re-trips immediately). Long enough that a genuinely incompressible session
    # isn't compacting in a loop; short enough that a session which has since grown real compressible
    # material recovers well before it rides into the provider's hard context limit.
    _ANTI_THRASH_RECOVERY_SECONDS = 300.0

    # Structural no-op (nothing eligible) is not an ineffective attempt: defer retries instead of striking.
    _STRUCTURAL_NO_OP_BACKOFF_SECONDS = 300.0

    @staticmethod
    def _coerce_max_tokens(value: Any) -> int | None:
        """Normalize max_tokens to a positive int, or None for "no reservation"."""
        try:
            ivalue = int(value) if value is not None else 0
        except (TypeError, ValueError):
            return None
        return ivalue if ivalue > 0 else None

    # Same normalization: a threshold_tokens cap is a positive int, or None for "no cap".
    _coerce_threshold_tokens_cap = _coerce_max_tokens

    def _apply_threshold_tokens_cap(self) -> None:
        """Clamp threshold_tokens to the configured cap (itself clamped to the context length) and to the
        auxiliary summariser's window when the feasibility probe installed one."""
        cap = self._effective_threshold_cap(self.context_length)
        if cap is not None and cap < self.threshold_tokens:
            self.threshold_tokens = cap
        # Durable, so every recomputation honours it rather than a one-time assignment (#114707).
        _aux_ceiling = self._aux_context_ceiling
        if isinstance(_aux_ceiling, int) and 0 < _aux_ceiling < self.threshold_tokens:
            self.threshold_tokens = _aux_ceiling

    @staticmethod
    def _effective_threshold_percent(context_length: int, threshold_percent: float) -> float:
        """Raise-only small-context threshold floor: models under 512K trigger at >= 75%."""
        if context_length and context_length < _SMALL_CTX_WINDOW_LIMIT:
            return max(threshold_percent, _SMALL_CTX_THRESHOLD_PERCENT)
        return threshold_percent

    @staticmethod
    def _effective_input_window(context_length: int, max_tokens: int | None) -> int:
        """Usable input budget: the window minus the output reservation, or the whole window when the reservation
        is unset or leaves nothing."""
        effective_window = context_length - (max_tokens or 0)
        return effective_window if effective_window > 0 else context_length

    @staticmethod
    def _compute_threshold_tokens(
        context_length: int, threshold_percent: float, max_tokens: int | None = None,
    ) -> int:
        """Compute the compaction trigger in tokens from the effective input budget.
        Delegates to :func:`agent.compaction.policy.compute_threshold` (single decision owner)."""
        effective_window = ContextCompressor._effective_input_window(context_length, max_tokens)
        return _policy_compute_threshold(effective_window, threshold_percent)

    def __init__(
        self, model: str, threshold_percent: float = 0.50, protect_first_n: int = 3, protect_last_n: int = 20,
        summary_target_ratio: float = 0.20, quiet_mode: bool = False, summary_model_override: str | None = None,
        base_url: str = "", api_key: str = "", config_context_length: int | None = None, provider: str = "",
        api_mode: str = "", abort_on_summary_failure: bool = False, max_tokens: int | None = None,
        model_thresholds: Mapping[str, float] | None = None, threshold_tokens_cap: Any = None,
        proactive_prune_tokens: int = 0, proactive_prune_min_result_chars: int = 8000,
        proactive_prune_min_reclaim_tokens: int = 4096, min_tail_user_messages: int = 1, tail_mode: str = "lean",
        custom_providers: list | None = None,
    ):
        self.model, self.base_url, self.api_key, self.provider, self.api_mode = model, base_url, api_key, provider, api_mode
        # Per-model context_length overrides live in custom_providers; without them deferred
        # resolution falls back to the hardcoded family catalog (#83324).
        self.custom_providers = custom_providers or None
        # Not resolved yet: apply_config() keeps the base percent until the window is known.
        self._resolved_context_length: int | None = None
        self._window_resolvable = True
        # The config-derived knobs, through the one normalisation a live config edit also uses.
        self.apply_config(
            threshold_percent=threshold_percent, model_thresholds=model_thresholds,
            threshold_tokens_cap=threshold_tokens_cap, summary_target_ratio=summary_target_ratio,
            protect_last_n=protect_last_n, min_tail_user_messages=min_tail_user_messages,
            proactive_prune_tokens=proactive_prune_tokens,
            proactive_prune_min_result_chars=proactive_prune_min_result_chars,
            proactive_prune_min_reclaim_tokens=proactive_prune_min_reclaim_tokens, tail_mode=tail_mode,
        )
        # Aux summariser window installed by the feasibility probe; None until it runs.
        self._aux_context_ceiling: int | None = None
        self.protect_first_n = protect_first_n
        # Rearm after a committed prune only once the prompt regrows; cold prunes credit the next warm gate.
        self._proactive_prune_rearm_tokens = self._proactive_prune_cold_credit = 0
        # Dedup key for the over-threshold "reclamation no-oped" warning
        # (#101889) so a tool loop riding above the threshold warns once per
        # distinct reason + rearm snapshot instead of every iteration.
        self._last_reclaim_block_warn: tuple[str, int] | None = None
        self.quiet_mode = quiet_mode
        # Usable input = context_length - max_tokens; only a positive int counts as a reservation.
        self.max_tokens = self._coerce_max_tokens(max_tokens)
        # True: summary failure aborts (messages unchanged); False: insert deterministic handoff and drop middle.
        # Output-token reservation: the provider carves max_tokens out of the context window, so the usable
        # input budget is context_length - max_tokens. None = provider default => assume no reservation.
        # (#43547) Coerce defensively: only a positive int is a real reservation; any other value (None,
        # non-numeric, <=0) means "no reservation" so the threshold arithmetic never sees a non-int (e.g. a
        # test MagicMock).
        self.abort_on_summary_failure = abort_on_summary_failure

        # Deferred: get_model_context_length() may issue a sync HTTP probe that must not block construction.
        # The small-context threshold floor and the absolute threshold cap both need the resolved window, so
        # they are applied on first resolution (see _resolve_context_length / the threshold_tokens property)
        # instead of here. update_model() re-derives the floor for a new window from
        # _config_threshold_percent (the raw config value snapshotted above), so switching small -> large
        # correctly drops back to the configured value. See #32221.
        self._config_context_length = config_context_length
        self._threshold_tokens = self._tail_token_budget = self._max_summary_tokens = None
        self.compression_count = 0
        # The "initialized" log reports resolved token budgets, which would force the deferred
        # get_model_context_length() probe to run inside __init__ and re-introduce the exact synchronous
        # blocking this change removes (#32221). Emit it on first context-length resolution instead so
        # construction stays non-blocking on every path (not just quiet).
        self._log_init_summary = not quiet_mode
        self._context_probed = False  # True after a step-down from context error
        self.last_prompt_tokens = self.last_completion_tokens = 0
        self._reset_real_usage_pairing()
        self.summary_model = summary_model_override or ""
        self._session_db: Any = None
        self._persistence: Any = None
        self._session_id: str = ""
        # Per-session state (also reset by /new, /reset and session end).
        self._reset_session_compaction_state()
        # Terminal summary failures (access/quota, network, empty content, finish_reason=length): compress()
        # must ABORT and preserve the session regardless of abort_on_summary_failure (see _TERMINAL_SUMMARY_FAILURES).
        self._clear_terminal_summary_failures()

    def update_from_response(self, usage: dict[str, Any]):
        """Update tracked token usage from API response."""
        self.last_prompt_tokens = usage.get("prompt_tokens", 0)
        self.last_completion_tokens = usage.get("completion_tokens", 0)
        self.last_total_tokens = usage.get("total_tokens", self.last_prompt_tokens + self.last_completion_tokens)
        self._apply_real_prompt_verdict()
        # Consume the flag once real usage arrives even without prompt_tokens, so it can't stay armed.
        self._verify_compaction_cleared_threshold = self.awaiting_real_usage_after_compression = False

    def _apply_real_prompt_verdict(self) -> None:
        """Pair the real prompt count with its rough estimate and judge the armed compaction verdict."""
        if self.last_prompt_tokens > 0:
            self.last_real_prompt_tokens = self.last_prompt_tokens
            self._provider_omits_usage = False
            if self.last_prompt_tokens < self.threshold_tokens:
                # Any real reading below the trigger proves the prompt fits: clear the latch. The fallback streak survives.
                self._record_ineffective_compression_verdict(0)
            # Anti-thrashing verdict, judged HERE because this is the only place that sees the provider's
            # real prompt count for the just-compacted conversation. Effectiveness is "did the prompt get
            # under the threshold?", not "did the message list shrink?": compaction can only shrink
            # messages, while the system prompt and tool schemas are an incompressible floor (with 50+
            # tools, 20-30K tokens — see #14695). When that floor alone meets the threshold, every pass
            # shrinks messages by a healthy margin yet leaves the prompt over the line, so the next turn
            # compacts again, forever. It must NOT live in should_compress(): that runs twice per turn with
            # two different measures (a rough preflight estimate and the real post-response count, #36718),
            # and the rough one can dip below the threshold and reset the strike every turn, re-opening the
            # loop. Keying on real usage compares like with like and fires exactly once per compaction.
            if not self._verify_compaction_cleared_threshold:
                self._refill_watch.note_reading(self.last_prompt_tokens, self.threshold_tokens)
            elif self.last_prompt_tokens >= self.threshold_tokens:
                self._refill_watch.note_not_cleared()
                self._record_ineffective_compression_verdict(self._ineffective_compression_count + 1)
                if not self.quiet_mode:
                    logger.warning(
                        "Compaction did not clear the threshold: %d real tokens still >= %d. The "
                        "incompressible prompt (system prompt + tool schemas) may already exceed it, "
                        "in which case shrinking messages cannot help. ineffective_compression_count=%d",
                        self.last_prompt_tokens, self.threshold_tokens,
                        self._ineffective_compression_count,
                    )
            else:
                # Cleared, but barely clearing then refilling within a few calls is its own loop.
                self._refill_watch.note_cleared(self.last_prompt_tokens, self.threshold_tokens)
                self._record_ineffective_compression_verdict(0)

    def maybe_seed_preflight_display_tokens(self, preflight_tokens: int) -> None:
        """Display-only seed of ``last_prompt_tokens`` from the 0 state; the -1 sentinel and real readings are preserved."""
        if self.last_prompt_tokens == 0 and preflight_tokens > 0:
            self.last_prompt_tokens = preflight_tokens

    def snapshot_preflight_display_tokens(self) -> int:
        """Capture the display token count before a speculative preflight seed."""
        return self.last_prompt_tokens

    def rollback_interrupted_preflight_display_tokens(self, snapshot: int) -> None:
        """Restore a speculative display seed without touching compaction state."""
        if self.awaiting_real_usage_after_compression and self.last_prompt_tokens == -1:
            return
        self.last_prompt_tokens = snapshot

    def note_usage_less_response(self) -> None:
        """A completed response carried no usage: until a real reading arrives, this provider cannot
        adjudicate context pressure, so rough estimates decide instead of waiting forever (#2153)."""
        self._provider_omits_usage = True

    def note_native_compaction_checkpoint(self) -> None:
        """Wait for real usage before trusting a newly checkpointed request.

        Native Responses compaction replaces durable history with an opaque
        encrypted checkpoint. Its serialized size is unrelated to the token
        count billed by the provider, so the first rough estimate after capture
        can jump by more than the whole context window. Reuse the one-response
        compaction latch and discard any stale local-compression baseline; the
        next provider response then pairs its real usage with the rough estimate
        for the checkpointed request.
        """
        self.awaiting_real_usage_after_compression = True
        self.last_compression_rough_tokens = 0

    def should_defer_preflight_to_real_usage(self, rough_tokens: int) -> bool:
        """True when a whole-context ROUGH estimate over threshold must wait ONE request for the
        provider's real usage. Callers skip this for usage-anchored figures (real prompt count +
        delta of what was appended since), which never defer. A rough figure defers right after a
        local or native compaction (the last real reading is stale — the latch) and on any
        transcript the anchor does not cover (first request, rewind/edit-resend, reloaded history):
        the next response re-anchors it. It never defers once the provider has proven it omits
        usage, or the estimate would be the only signal and compression could never fire (#2153);
        the overflow handler compacts reactively in every case."""
        if rough_tokens < self.threshold_tokens:
            return False
        if self.awaiting_real_usage_after_compression:
            return True
        # Estimate magnitude is not evidence of overflow, even past the full window.
        # Let the provider adjudicate; its overflow error still triggers reactive recovery.
        if self.last_real_prompt_tokens >= self.threshold_tokens:
            return False
        return not self._provider_omits_usage

    def should_compress(self, prompt_tokens: int | None = None, *, ignore_cooldown: bool = False) -> bool:
        """True when compression should run now (anti-thrash included; see :meth:`should_compress_info` for the reason)."""
        return self.should_compress_info(prompt_tokens, ignore_cooldown=ignore_cooldown)[0]

    def should_compress_info(self, prompt_tokens: int | None = None, *, ignore_cooldown: bool = False) -> tuple[bool, str | None]:
        """Return ``(should_compress, reason)``.
        ``reason`` is None unless blocked: ``"cooldown:<s>"``, ``"structural_backoff:<s>"``,
        ``"ineffective"``, or ``"rapid_refill"``. Callers surface a warning when non-None."""
        tokens = prompt_tokens if prompt_tokens is not None else self.last_prompt_tokens
        if tokens < self.threshold_tokens:
            return False, None
        self._refill_watch.note_over_threshold(tokens, self.threshold_tokens, self.context_length)
        if self._automatic_compression_blocked(ignore_cooldown=ignore_cooldown):
            # The reason is read after the verdict; a latch that lapsed in between (a backoff expiring now)
            # names no reason, and no latch blocks any more. Admit instead of reporting an unrecognised
            # block, which the verdict owner must treat as fatal.
            reason = self._compression_block_reason(ignore_cooldown=ignore_cooldown)
            if reason:
                return False, reason
        return True, None

    def _guard_snapshot(self) -> GuardSnapshot:
        return GuardSnapshot(
            summary_failure_cooldown_until=self._summary_failure_cooldown_until,
            structural_no_op_backoff_until=self._structural_no_op_backoff_until,
            ineffective_count=self._ineffective_compression_count,
            anti_thrash_recovery_deadline=self._anti_thrash_recovery_deadline,
            anti_thrash_recovery_seconds=self._ANTI_THRASH_RECOVERY_SECONDS,
            refill_tripped=self._refill_watch.tripped,
        )

    def evaluate_guard(
        self,
        *,
        trigger: Trigger | str = Trigger.PRE_API,
        now_monotonic: float | None = None,
        now_wall: float | None = None,
    ) -> GuardDecision:
        """Evaluate local compaction guard state for *trigger* via :func:`agent.compaction.guard.evaluate_local`."""
        tclass = _guard_trigger_class(trigger)
        if tclass is TriggerClass.MANUAL:
            return GuardDecision(allow=True, reason=None)
        mono = time.monotonic() if now_monotonic is None else now_monotonic
        wall = time.time() if now_wall is None else now_wall
        return self._session_guard_decision(ignore_cooldown=tclass is TriggerClass.OVERFLOW, now_monotonic=mono, now_wall=wall)

    def _session_guard_decision(self, *, ignore_cooldown: bool, now_monotonic: float, now_wall: float) -> GuardDecision:
        """The automatic latch verdict over this compressor's durable latches (the check
        ``CompactionSession.evaluate_guard`` makes). Latch-only, so it never builds :attr:`compaction_session`
        or resolves the deferred window; callers persist any ``new_*`` mutation."""
        return _guard_evaluate_local(
            self._guard_snapshot(), now_monotonic=now_monotonic, now_wall=now_wall, ignore_cooldown=ignore_cooldown,
        )

    def _compression_block_reason(self, *, ignore_cooldown: bool = False) -> str | None:
        """Block reason: ``"cooldown:<s>"``, ``"structural_backoff:<s>"``, ``"ineffective"``, or None (a cooldown the
        gate's ``ignore_cooldown`` bypassed is never the reason)."""
        return _guard_block_reason(
            self._guard_snapshot(), now_monotonic=time.monotonic(), ignore_cooldown=ignore_cooldown,
        )

    def _tripped(self) -> bool:
        """Only provider-confirmed ineffective compactions trip the breaker."""
        return _guard_is_tripped(self._ineffective_compression_count)

    def _refresh_durable_guards(self) -> None:
        """Re-read durable cooldown + breaker state; called only when a gate is about to block."""
        for label, refresh in (
            ("cooldown", lambda: self.get_active_compression_failure_cooldown(refresh=True)),
            ("ineffective-count", self._load_ineffective_compression_count),
        ):
            try:
                refresh()
            except Exception as exc:
                logger.debug("compression %s refresh failed: %s", label, exc)

    def _automatic_compression_blocked(self, *, ignore_cooldown: bool = False) -> bool:
        """Whether auto-compaction is in cooldown or tripped; ``ignore_cooldown`` skips only the summary-failure cooldown."""
        if not self._automatic_compression_blocked_locally(ignore_cooldown=ignore_cooldown):
            return False
        # Blocked locally: durable rows may have been cleared by another agent, so refresh before honouring.
        self._refresh_durable_guards()
        return self._automatic_compression_blocked_locally(ignore_cooldown=ignore_cooldown)

    def _automatic_compression_blocked_locally(self, *, ignore_cooldown: bool = False) -> bool:
        """Evaluate the automatic-compaction gate on in-memory state via ``agent.compaction.guard``."""
        decision = self._session_guard_decision(
            ignore_cooldown=ignore_cooldown, now_monotonic=time.monotonic(), now_wall=time.time(),
        )
        if decision.new_recovery_deadline is not None:
            self._set_anti_thrash_recovery_deadline(decision.new_recovery_deadline)
        if decision.new_ineffective_count is not None:
            self._record_ineffective_compression_verdict(decision.new_ineffective_count)
        if not self.quiet_mode:
            if decision.probe_released:
                logger.info(
                    "Anti-thrashing recovery: %.0fs elapsed since the guard tripped — allowing one "
                    "compaction probe (ineffective=%d fallback=%d).",
                    self._ANTI_THRASH_RECOVERY_SECONDS,
                    self._ineffective_compression_count,
                    self._fallback_compression_streak,
                )
            elif not decision.allow and decision.reason:
                if decision.reason == "ineffective":
                    logger.warning(
                        "Compression skipped — repeated compaction attempts did not restore healthy context. "
                        "ineffective=%d fallback=%d. Auto-compaction will retry once in %.0fs. Consider /new "
                        "to start fresh, or /compress <topic> for focused compression.",
                        self._ineffective_compression_count,
                        self._fallback_compression_streak,
                        decision.remaining_seconds,
                    )
                elif decision.reason.startswith("cooldown:"):
                    logger.debug("Compression deferred — summary LLM in cooldown for %.0fs more", decision.remaining_seconds)
                elif decision.reason.startswith("structural_backoff:"):
                    logger.debug("Compression deferred — structural no-op backoff for %.0fs more", decision.remaining_seconds)
        return not decision.allow

    def _walk_tail_budget(
        self, messages: list[dict[str, Any]], head_end: int, ceiling: int, min_tail: int, *, cut_at_break: bool,
        price: Optional[Callable[[int], int]] = None,
    ) -> tuple[int, int]:
        """Accumulate message tokens newest-first until ``ceiling`` (once ``min_tail`` rows are kept)."""
        return _cut_walk_tail_budget(
            messages, head_end, ceiling, min_tail,
            cut_at_break=cut_at_break, price=price or self._tail_row_pricer(messages),
        )

    def _tail_row_pricer(self, messages: list[dict[str, Any]]) -> Callable[[int], int]:
        """Per-row tail price ``index -> tokens``: the walk's accounting, shared by every gate that sizes a tail region."""
        newest_asst_idx = _last_assistant_index(messages)
        charge_all_thinking = self._stale_thinking_on_wire()
        native_budget = self._native_anthropic_budget()
        if native_budget:
            costs = native_budget(messages)
            return lambda i: costs[i]
        return lambda i: _estimate_msg_budget_tokens(messages[i], charge_all_thinking or i == newest_asst_idx)

    def _prune_boundary(
        self, result: list[dict[str, Any]], protect_tail_count: int, protect_tail_tokens: int | None,
    ) -> int:
        """First index of the protected tail; token budget (when given) beats the count floor."""
        if protect_tail_tokens is None or protect_tail_tokens <= 0:
            return len(result) - protect_tail_count
        # Token-budget walk; cap the message-count floor like tail-cut so a bulky recent run stays prunable.
        min_protect = min(protect_tail_count, len(result), _MAX_TAIL_MESSAGE_FLOOR)
        boundary, _ = self._walk_tail_budget(result, 0, protect_tail_tokens, min_protect, cut_at_break=True)
        # Apply the floor in count-space: `max` in index-space would invert (smaller index = MORE protected).
        return min(boundary, len(result) - min_protect)

    @staticmethod
    def _dedupe_tool_results(result: list[dict[str, Any]], calls: dict[int, tuple[str, str]]) -> int:
        """Pass 1: keep the newest copy of identical tool results, back-reference older ones."""
        pruned = 0
        content_hashes: set = set()
        for i in range(len(result) - 1, -1, -1):
            msg = result[i]
            content = msg.get("content") or ""
            # Non-string/multimodal-envelope shapes can't be hashed by text.
            if msg.get("role") != "tool" or not isinstance(content, str) or len(content) < _PRUNE_MIN_CHARS:
                continue
            h = hashlib.md5(content.encode("utf-8", errors="replace"), usedforsecurity=False).hexdigest()[:12]
            if h in content_hashes:
                result[i] = shortened_result(
                    msg, "[Duplicate tool output — same content as a more recent call]", calls.get(i, ("unknown", ""))[0])
                pruned += 1
            content_hashes.add(h)
        return pruned

    @staticmethod
    def _demote_tool_result_at(
        result: list[dict[str, Any]], idx: int, calls: dict[int, tuple[str, str]],
        min_prune_chars: int, protected_skills: Optional[set[str]] = None,
    ) -> bool:
        """Replace the tool result at ``idx`` with a 1-line summary; True if modified.
        ``protected_skills`` (lower-cased) spares matching skill_view bodies; None (pressure pass) overrides the guard."""
        msg = result[idx]
        if msg.get("role") != "tool":
            return False
        content = msg.get("content", "")
        if isinstance(content, list) or (isinstance(content, dict) and content.get("_multimodal")):
            # Shared strip policy with pass 3.5 (also drops the stale api_content sidecar).
            new_msg = _strip_images_from_tool_msg(msg)
            if new_msg is not None:
                result[idx] = new_msg
            return new_msg is not None
        if not _is_demotable_text(content, min_prune_chars):
            return False
        tool_name, tool_args = calls.get(idx, ("unknown", ""))
        if _is_protected_skill_row(tool_name, tool_args, protected_skills):
            return False
        result[idx] = shortened_result(
            msg, _summarize_tool_result(tool_name, tool_args, content, msg.get("effect_disposition")), tool_name)
        return True

    def _tail_soft_ceiling(self, token_budget: int) -> int:
        """Optional tail rows may overrun the budget by 1.5x so whole rows are kept, but never past
        ``TAIL_MAX_CONTEXT_FRACTION`` of the window — on a small window the overrun alone was a third
        of the request. Required anchors and atomic tool groups may still exceed it."""
        ceiling = int(token_budget * 1.5)
        ctx = self._known_context_length() or 0
        if ctx > 0:
            ceiling = min(ceiling, int(ctx * TAIL_MAX_CONTEXT_FRACTION))
        return max(ceiling, token_budget)

    def _prune_old_tool_results(
        self, messages: list[dict[str, Any]], protect_tail_count: int,
        protect_tail_tokens: int | None = None, min_prune_chars: int = _PRUNE_MIN_CHARS,
    ) -> tuple[list[dict[str, Any]], int]:
        """Project old tool-result bodies to bounded summaries without rewriting tool-call arguments.
        Returns ``(messages, count)``; token budget (when given) takes priority over the
        message-count floor."""
        if not messages:
            return messages, 0
        result = [m.copy() for m in messages]
        calls = tool_calls_by_result_index(result)
        prune_boundary = self._prune_boundary(result, protect_tail_count, protect_tail_tokens)
        # The pending tool round is output the model asked for and has not read yet: a stub makes it re-run the
        # call (side effects included) or answer blind. Passes 2-4 spare it, call args included, unless it alone
        # exceeds the tail's hard share of the input budget the threshold is computed from (the output reservation
        # is not room the round can keep) — the #61932 single-200KB-read case, which must still give way.
        spared = self._spared_pending_tool_round(result)
        prune_boundary = min(prune_boundary, spared.start) if spared else prune_boundary
        pruned = self._dedupe_tool_results(result, calls)
        # Just-loaded / tail-referenced skills keep full skill_view bodies through the ordinary passes.
        # Without this, a skill loaded moments before a compaction can be demoted to metadata while the
        # model still believes its instructions are in context. See #32106.
        protected_skills = _collect_protected_skill_names(result, prune_boundary)
        # Pass 2: summarize old tool results. Tool-call arguments are canonical execution
        # records and are never rewritten; summary input is bounded separately by
        # _render_tool_call_for_summary(). An unread round too big to spare can straddle the boundary: its
        # rows before it keep the same head/tail excerpt the pressure pass gives the rest (#137105).
        unread = _pending_tool_round(result)
        pruned += sum(
            (self._demote_unread_at if i in unread else self._demote_tool_result_at)(
                result, i, calls, min_prune_chars, protected_skills)
            for i in range(max(0, prune_boundary))
        )
        # Pass 3: retire image payloads inside the protected tail; re-sent embeds otherwise make
        # compression look ineffective and trip anti-thrash. Newest frames stay live.
        # Newest frames stay live for follow-up QA; unread spared results stay live too. See #92699.
        pruned += _retire_stale_tool_result_images(result, spared=spared)
        if protect_tail_tokens is not None and protect_tail_tokens > 0 and result:
            pruned += self._pressure_demote_tail(
                result, prune_boundary, protect_tail_tokens, calls, min_prune_chars, spared,
            )
        return result, pruned

    def _reset_proactive_prune_rearm(self) -> None:
        """Fully rearm the proactive prune and let a future lockout warn again.

        Every path that zeroes the rearm mark (compaction, session
        reset/end/rebind, model recalibration) is a reclamation or a fresh
        start, so the over-threshold no-op dedup key must not survive it —
        otherwise an identical lockout after a full compaction (rearm back
        at 0) would be silent (#101889).
        """
        self._proactive_prune_rearm_tokens = self._proactive_prune_cold_credit = 0
        self._last_reclaim_block_warn = None

    def _billed_basis_over_threshold(self, current_tokens: int | None) -> bool:
        """Whether a provider-billed reading says the session is over threshold.

        ``current_tokens`` is the provider's ``prompt_tokens`` (or the
        overhead-aware fallback estimate): it counts the system prompt and tool
        schemas, which the message-only estimate behind
        ``_proactive_prune_rearm_tokens`` does not. Used to stop schema
        overhead from parking the prune rearm gate above a real request that is
        already over ``threshold_tokens`` (#101889).
        """
        return (
            current_tokens is not None
            and self.threshold_tokens > 0
            and current_tokens >= self.threshold_tokens
        )

    def _warn_reclamation_no_op(
        self,
        reason: str,
        current_tokens: int | None,
        before: int | None = None,
    ) -> None:
        """Warn when an over-threshold session's reclamation path no-ops.

        A session sitting above ``threshold_tokens`` with every reclamation
        path declining is the failure mode from #101889: context keeps growing
        until the provider's hard limit rejects the request, with nothing in
        the log to explain it. Silent below the threshold (a declined prune
        there is ordinary hysteresis, not a lockout). Deduped on
        ``reason`` + the rearm snapshot so a busy tool loop logs once per
        distinct state, not once per iteration; the key is cleared whenever
        the session drops back under threshold or any reclamation resets the
        rearm mark (prune commit, compaction, session reset/rebind, model
        recalibration) so a later lockout warns again.
        """
        # The explicit None check is redundant with the predicate; it narrows
        # ``current_tokens`` for the type checker on the format below.
        if current_tokens is None or not self._billed_basis_over_threshold(
            current_tokens
        ):
            self._last_reclaim_block_warn = None
            return
        key = (reason, int(self._proactive_prune_rearm_tokens))
        if self._last_reclaim_block_warn == key:
            return
        self._last_reclaim_block_warn = key
        logger.warning(
            "Context is over the compression threshold (~%s of %s tokens) but "
            "reclamation did not run: %s (message-token estimate %s, prune "
            "rearm mark %s). The session may keep growing until the provider "
            "rejects the request — /compact to compress history now.",
            f"{int(current_tokens):,}",
            f"{int(self.threshold_tokens):,}",
            reason,
            "n/a" if before is None else f"{int(before):,}",
            f"{int(self._proactive_prune_rearm_tokens):,}",
        )

    def _compute_summary_budget(self, turns_to_summarize: list[dict[str, Any]]) -> int:
        """Scale the summary token budget with content size and context window."""
        content_tokens = estimate_messages_tokens_rough(turns_to_summarize)
        budget = int(content_tokens * _SUMMARY_RATIO)
        return max(_MIN_SUMMARY_TOKENS, min(budget, self.max_summary_tokens))

    # Summarizer-input limits: the budget is the summary model's window, not the main model's.
    _CONTENT_MAX = 6000       # total chars per message body
    _CONTENT_HEAD = 4000      # chars kept from the start
    _CONTENT_TAIL = 1500      # chars kept from the end
    _TOOL_ARGS_MAX = 1500     # tool call argument chars
    _TOOL_ARGS_HEAD = 1200    # kept from the start of tool args
    # Aggregate cap applied after per-message limits; class alias so subclasses/tests can override.
    _SUMMARY_INPUT_MAX_CHARS = _SUMMARY_INPUT_MAX_CHARS

    def _render_tool_args_for_summary(self, arguments: str) -> str:
        """Redacted, capped tool-call arguments for the summarizer."""
        # Redact the FULL args before cutting: delimited secrets (PEM BEGIN…END) only match whole, so a
        # pre-redaction cut would leave a key body straddling the cut unredacted in the persisted summary.
        args = _redact_compaction_text(arguments or "")
        return args[:self._TOOL_ARGS_HEAD] + "..." if len(args) > self._TOOL_ARGS_MAX else args

    def _render_tool_call_for_summary(self, tc: Any, index: Optional[int] = None) -> str:
        return render_tool_call_for_summary(tc, self._render_tool_args_for_summary, index)

    def _serialize_records_for_summary(self, turns: list[dict[str, Any]]) -> list[str]:
        """Serialize turns into labeled, redacted records with ``#N`` tool-call/result pairing."""
        # Lazy import: agent_runtime_helpers pulls heavy transitive imports.
        from agent.agent_runtime_helpers import strip_think_blocks
        parts, call_index, call_count = [], {}, 0
        for msg in turns:
            role = msg.get("role", "unknown")
            content = _voice_transcripts.user_row_content(msg)
            if isinstance(content, list):
                content = "\n".join(_summary_part_text(part) for part in content if isinstance(part, (dict, str)))
            content = _redact_compaction_text(content or "")
            content = _MEDIA_DIRECTIVE_RE.sub("[media attachment]", content)
            # Strip inline <think>-style blocks: scratch work wastes summarizer context and risks being kept as fact.
            if role == "assistant" and content:
                content = strip_think_blocks(None, content)
            if len(content) > self._CONTENT_MAX:
                content = elide_middle(content, self._CONTENT_HEAD, self._CONTENT_TAIL)
            if role == "tool":
                parts.append(format_tool_result_for_summary(msg, call_index, content))
                continue
            if role == "assistant" and msg.get("tool_calls", []):
                block, call_count = render_tool_calls_for_summary(
                    msg["tool_calls"], self._render_tool_call_for_summary, call_index, call_count,
                )
                content += block
            parts.append(f"[{role.upper()}]: {content}")
        return label_records_before_summary(turns, parts)

    def _serialize_for_summary(self, turns: list[dict[str, Any]]) -> str:
        """Serialize turns into labeled, redacted text for the summarizer."""
        return "\n\n".join(self._serialize_records_for_summary(turns))

    def _begin_compress_attempt(self, current_tokens: Optional[int], force: bool) -> dict[str, Any]:
        """Reset per-call result state (callers read it after compress()) and open telemetry."""
        self._last_summary_dropped_count = 0
        self._last_summary_fallback_used = False
        self._last_feasibility_skip = False
        self._last_summary_error = None
        self._last_aux_model_failure_error = None
        self._last_aux_model_failure_model = None
        self._last_compress_aborted = False
        self._last_compress_refused_would_grow = False
        self._last_summary_overload_degraded = False
        self._last_compression_made_progress = False
        # Do NOT reset the *_failure flags: the cooldown early-return doesn't re-assert them, so a
        # reset would fall through to the destructive static fallback (#29559). Success clears them.
        telemetry = self._begin_compression_telemetry(current_tokens=current_tokens)
        telemetry["chunk_count"] = 0
        # Manual /compress bypasses the failure cooldown and the structural no-op backoff (#93022).
        if force:
            self._clear_compression_failure_cooldown()
            self._structural_no_op_backoff_until = 0.0
        return telemetry

    def _structural_no_op_result(self, telemetry: dict[str, Any], failure_class: str, reason: str,
                                 n_messages: int = 0) -> None:
        """Nothing eligible to compress: transient backoff (#93022), never an ineffectiveness strike."""
        telemetry["failure_class"] = failure_class
        self._last_compression_savings_pct = 0.0
        self._record_structural_no_op(reason, n_messages)

    def lift_structural_backoff_if_grown(self, n_messages: int) -> None:
        """A structural no-op said "nothing eligible among N messages"; more messages is new evidence."""
        if self._structural_no_op_backoff_until and n_messages > self._structural_no_op_len:
            self._structural_no_op_backoff_until = 0.0

    def _drop_blank_echoes(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Remove blank platform echoes trailing the latest actionable user turn."""
        blank = self._blank_echo_indices_after(messages, self._find_last_user_message_idx(messages, 0))
        return [m for idx, m in enumerate(messages) if idx not in blank] if blank else messages

    def _log_compression_start(
        self, display_tokens: int, compress_start: int, compress_end: int, n_turns: int, tail_msgs: int,
    ) -> None:
        logger.info(
            "Context compression triggered (%d tokens >= %d threshold)", display_tokens, self.threshold_tokens,
        )
        logger.info(
            "Model context limit: %d tokens (%.0f%% = %d)",
            self.context_length, self.threshold_percent * 100, self.threshold_tokens,
        )
        logger.info(
            "Summarizing turns %d-%d (%d turns), protecting %d head + %d tail messages",
            compress_start + 1, compress_end, n_turns, compress_start, tail_msgs,
        )

    def _abort_on_summary_failure(
        self, telemetry: dict[str, Any], n_skipped: int, previous_summary_before_scan: Optional[str],
    ) -> bool:
        """Abort (messages unchanged) on a terminal failure or when configured to; True when aborted.
        Access/quota, network, truncated and empty-content failures ALWAYS abort (#29559); an overload
        aborts only until the sustained-overload escalation (#123167); otherwise
        ``abort_on_summary_failure`` decides between abort and the static fallback."""
        terminal_failure = next(
            ((failure_class, message) for flagged, (_flag, failure_class, message)
             in zip(self._terminal_summary_failure_flags(), _TERMINAL_SUMMARY_FAILURES) if flagged),
            None,
        )
        if terminal_failure is None and not self.abort_on_summary_failure:
            return False
        self._last_summary_dropped_count = 0  # nothing actually dropped
        self._last_summary_fallback_used = False
        self._last_compress_aborted = True
        failure_class, message = terminal_failure or (
            "summary_generation_aborted",
            "Summary generation failed — aborting compression (compression.abort_on_summary_failure=true). "
            "%d message(s) preserved unchanged. Conversation is frozen until the next /compress or /new.",
        )
        telemetry["failure_class"] = failure_class
        # Roll back the self-heal rehydration so the aborted attempt is a true no-op (#57835). Only the
        # attempt still owning summary work may roll back: a detached stale attempt (reachable here via
        # the deterministic summary pin) must not revert the fallback's _previous_summary.
        from agent.compaction.conversation_compression import _caller_attempt_is_current

        if _caller_attempt_is_current(self):
            self._previous_summary = previous_summary_before_scan
        if not self.quiet_mode:
            logger.warning(message, n_skipped)
        return True

    _COMPRESSION_NOTE = "[Note: Some earlier conversation turns have been compacted into a handoff summary to preserve context space. The current session state may still reflect earlier work, so build on that summary and state rather than re-doing work. Your persistent memory (MEMORY.md, USER.md) remains fully authoritative regardless of compaction.]"

    def _assemble_head(self, messages: list[dict[str, Any]], compress_start: int) -> list[dict[str, Any]]:
        """Protected head with the compaction note on the system prompt and stale handoffs stripped."""
        compressed = []
        for i in range(compress_start):
            # Head handoff already lives in _previous_summary: strip it (standalone dropped, merged
            # keeps prior-tail text). Merged rows hold real user text — never blanket-skip.
            msg = _fresh_compaction_message_copy(messages[i])
            if i == 0 and msg.get("role") == "system":
                existing = msg.get("content")
                if self._COMPRESSION_NOTE not in _content_text_for_contains(existing):
                    sep = "\n\n" if isinstance(existing, str) and existing else ""
                    msg["content"] = _append_text_to_content(existing, sep + self._COMPRESSION_NOTE)
            stripped = self._strip_context_summary_handoff_message(msg)
            if stripped is not None:
                compressed.append(stripped)
        return compressed

    def _fallback_summary_for_window(
        self, telemetry: dict[str, Any], turns_to_summarize: list[dict[str, Any]],
        n_dropped: int, feasibility_skip: bool,
    ) -> str:
        """Deterministic fallback so the model gets recoverable continuity anchors."""
        if not self.quiet_mode and feasibility_skip:
            logger.info("Pre-LLM summary skip — inserting deterministic fallback context summary")
        elif not self.quiet_mode:
            logger.warning("Summary generation failed — inserting deterministic fallback context summary")
        self._last_summary_dropped_count = n_dropped
        self._last_summary_fallback_used = True
        telemetry["fallback_used"] = True
        # Feasibility skip is deliberate, not aux-model breakage — keep the telemetry class distinct.
        # An escalated overload outranks the aux->main retry's earlier aux_model_fallback label.
        telemetry["failure_class"] = "summary_overload_degraded" if self._last_summary_overload_degraded else (
            telemetry.get("failure_class") or ("feasibility_skip" if feasibility_skip else "summary_generation_failed")
        )
        summary = self._build_static_fallback_summary(
            turns_to_summarize,
            # A stale error from an earlier failure must not be embedded in a feasibility-skip fallback.
            reason=None if feasibility_skip else self._last_summary_error,
        )
        # The fallback row replaces the older handoff in the transcript, and the next compaction drops
        # handoff rows from its window as "already folded into _previous_summary". Publish it like a
        # real summary so its anchors reach the next summarizer instead of the stale in-memory one.
        self._previous_summary = self._strip_summary_prefix(summary)
        return summary

    def _assemble_tail(
        self, messages: list[dict[str, Any]], compress_end: int, tail_start: int, summary_indices: set,
    ) -> list[dict[str, Any]]:
        """Protected tail with already-folded handoff rows dropped and merged handoffs unwrapped."""
        tail_messages: list[dict[str, Any]] = []
        # Start at tail_start, not compress_end: the rehydration scan may have advanced it (#57835).
        for i in range(max(compress_end, tail_start), len(messages)):
            if i in summary_indices and i >= tail_start and not messages[i].get("tool_calls"):
                continue  # already folded into _previous_summary; don't re-emit
            stripped = self._strip_context_summary_handoff_message(_fresh_compaction_message_copy(messages[i]))
            if stripped is not None:
                tail_messages.append(stripped)
        return tail_messages

    @staticmethod
    def _summary_placement(
        compressed: list[dict[str, Any]], tail_messages: list[dict[str, Any]], compress_start: int,
    ) -> tuple[str, bool, bool, Optional[int]]:
        """Pick the summary row's role so template-visible alternation holds.
        Returns ``(summary_role, merge_into_tail, force_user_leading, first_tail_visible_idx)``. Roles
        read the assembled (post-strip) head/tail and are TEMPLATE-VISIBLE: Mistral-strict templates
        skip tool rows for alternation, so alternate against what the template counts."""
        last_head_role: Optional[str] = "user"
        if compressed:
            # None = all-exempt head: the summary opens the visible sequence and must be "user".
            last_head_role = _last_template_visible_role(compressed)
        first_tail_visible_idx, first_tail_role = next(
            ((idx, role) for idx, role in enumerate(map(_template_visible_role, tail_messages)) if role is not None),
            (None, None),
        )
        # System-only head: the summary is the first visible message and Anthropic requires role=user
        # (#52160). Zero-user-turn guard (#58753): if no user row with non-empty TEXT survives, the
        # summary must be role="user" or OpenAI-compatible backends reject. Image-only rows don't count.
        force_user_leading = compress_start == 0 or last_head_role == "system" or not any(
            m.get("role") == "user" and bool(_content_text_for_contains(m.get("content")).strip())
            for m in (*compressed, *tail_messages)
        )
        # Alternate against head first, then tail; None (all-exempt head) means "user".
        summary_role = "user" if last_head_role in {None, "assistant", "tool"} or force_user_leading else "assistant"
        merge_into_tail = False
        # Flip on a tail collision only if that doesn't collide with the head. All-exempt head pins "user";
        # flipping would open the visible sequence with "assistant". Neither alternates: merge into the first tail row.
        if first_tail_role is not None and summary_role == first_tail_role:
            flipped = "assistant" if summary_role == "user" else "user"
            if flipped != last_head_role and last_head_role is not None and not force_user_leading:
                summary_role = flipped
            else:
                merge_into_tail = bool(tail_messages)
        return summary_role, merge_into_tail, force_user_leading, first_tail_visible_idx

    def _merge_summary_into_tail_row(
        self, msg: dict[str, Any], summary: str, summary_role: str, force_user_leading: bool,
    ) -> None:
        """Fold the summary into a carried tail row (in place) when no standalone role alternates."""
        old_content = msg.get("content", "")
        if force_user_leading and summary_role == "user":
            # Anthropic/Bedrock: summary must lead the first visible message; the real request
            # follows the end marker.
            prefix, suffix = summary + "\n\n" + _SUMMARY_END_MARKER + "\n\n", ""
            msg["content"] = _append_text_to_content(old_content, prefix, prepend=True)
        else:
            # Old tail content is kept as delimited reference BEFORE the summary; the end marker goes last.
            prefix = _MERGED_PRIOR_CONTEXT_HEADER + "\n"
            suffix = "\n\n" + _MERGED_SUMMARY_DELIMITER + "\n\n" + summary + "\n\n" + _SUMMARY_END_MARKER
            msg["content"] = _append_text_to_content(
                _append_text_to_content(old_content, suffix, prepend=False), prefix, prepend=True,
            )
        # Frontends use this to detect a summary-prefixed message.
        msg[COMPRESSED_SUMMARY_METADATA_KEY], msg[COMPRESSED_SUMMARY_HAS_USER_TURN_KEY] = True, bool(self._summary_has_user_turn)
        # The converters replay native sidecars instead of content: carry the added text into them.
        carry_summary_into_replay_sidecars(msg, prefix=prefix, suffix=suffix)

    def _finalize_compressed(
        self, compressed: list[dict[str, Any]], messages: list[dict[str, Any]], n_messages: int,
        spare_pending_images: bool, pruned_count: int = 0,
    ) -> list[dict[str, Any]]:
        """Post-assembly cleanup: orphan pairs, media, savings, markers, replay prune, mem trim."""
        # Sanitize before replay: a trailing user row would strip pending tool calls (#79278).
        compressed = self._sanitize_tool_pairs(compressed)
        spared = _pending_tool_round(compressed) if spare_pending_images else range(0)
        inflight_row = self._find_inflight_user_task(messages)
        inflight = self._task_for_restatement(messages, inflight_row)
        # A steer carries the turn: its ask and earlier steers need restating too (a pinned brief keeps its head row).
        turn = self._find_inflight_turn_requests(messages, inflight_row) if inflight is inflight_row else None
        if self.pin_task_turn and turn is not None and turn.ask is messages[self._protect_head_size(messages) - 1]:
            turn = None
        compressed = self._reappend_inflight_user_task(compressed, inflight)
        compressed = self._restate_inflight_turn_requests(compressed, turn)
        self.compression_count += 1
        # Replace image parts in all compressed messages before the newest image-bearing user turn with a
        # short text placeholder. Without this, tail messages keep their original multi-MB base-64 image
        # payloads forever, which can push every subsequent API request past the provider's body-size limit
        # and wedge the session. Port of Kilo-Org/kilocode#9434.
        compressed = _strip_historical_media(strip_stale_audio_and_video(compressed, spared=spared), spared=spared)

        # Like-for-like savings: current_tokens includes system prompt/tool schemas, new_estimate is
        # messages-only; comparing them fakes ~96% savings and kills the anti-thrashing guard.
        # Message-only savings are diagnostic; the verdict belongs to the next provider prompt count.
        pre_estimate = estimate_messages_tokens_rough(messages)
        saved_estimate = pre_estimate - estimate_messages_tokens_rough(compressed)
        savings_pct = (saved_estimate / pre_estimate * 100) if pre_estimate > 0 else 0
        self._last_compression_savings_pct = savings_pct
        if not self.quiet_mode:
            logger.info("Compressed: %d -> %d messages (~%d tokens saved, %.0f%%)", n_messages, len(compressed), saved_estimate, savings_pct)
            logger.info("Compression #%d complete", self.compression_count)

        # Invariant (#57491): no compacted message leaves compress() with a persistence marker.
        _strip_persistence_markers(compressed)
        _pruned_replay = _prune_stale_reasoning_replay(compressed)
        if _pruned_replay and not self.quiet_mode:
            logger.info("Pruned stale replay items from %d assistant message(s) during compaction", _pruned_replay)
        self._record_compression_effect(n_messages, compressed, pre_estimate, pruned_count, _pruned_replay)
        self._last_compression_made_progress = True

        # Compaction frees the biggest allocation: hand pages back to the OS (glibc/config-gated,
        # rate-limited, #70782). debug, not warning: compression must never fail because of a trim.
        try:
            # A successful compaction just freed the largest allocation a long session ever drops (the
            # compressed-away message dicts), which makes this the natural point to hand allocator pages
            # back to the OS. #76905's trim lifecycle covers the gateway/TUI housekeeping loops but not the
            # CLI compression path, so RSS keeps the pre-compaction high-water mark until exit. (#70782)
            from hermes_cli.mem_trim import trim_memory
            trim_memory(reason="post-compression", collect=False)  # a full GC freezes every thread (#146375)
        except Exception as exc:
            logger.debug("post-compression memory trim failed: %s: %s", type(exc).__name__, exc)

        self._reset_proactive_prune_rearm()
        return compressed

    def compress(
        self, messages: list[dict[str, Any]], current_tokens: Optional[int] = None, focus_topic: Optional[str] = None,
        force: bool = False, memory_context: str = "", bypass_cooldown: bool = False, fresh_summary: bool = False,
    ) -> list[dict[str, Any]]:
        """Summarize the middle turns: prune tool-result bodies (tool-call args untouched), protect head and a
        token-budget tail from the pruned copy, summarize, then clean orphaned tool pairs. ``force`` clears the failure cooldown and bypasses
        the feasibility skip; ``bypass_cooldown`` runs the summary LLM without clearing the cooldown.

        Args: focus_topic: Optional focus string for guided compression. When provided, the summariser will
        prioritise preserving information related to this topic and be more aggressive about compressing
        everything else. Inspired by Claude Code's ``/compact``. force: If True (manual ``/compress``), clear any
        summary-failure cooldown so it can retry right after an auto-compression abort, and bypass the pre-LLM
        feasibility skip. A ready prepared summary that fits is still spliced. memory_context: Optional
        provider-supplied context to preserve in the summary prompt. Whitespace-only values are ignored.
        bypass_cooldown: If True, run the summary LLM even while the summary-failure cooldown is armed,
        WITHOUT clearing it (#100661). Set by provider-proven overflow recovery, which is already bounded by
        the caller's attempt budget. fresh_summary: write a new summary even when a prepared one fits (``/compress
        here N`` chose its own boundary); a plain forced ``/compress`` splices a ready prepared summary.
        """
        # A detached stale attempt must not even reset per-call state the fallback owns. Staleness that
        # arises mid-compress is caught by the write-point gates below; this covers stale-at-entry.
        from agent.compaction.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        telemetry = self._begin_compress_attempt(current_tokens, force)
        telemetry["has_focus_topic"] = bool(focus_topic)
        n_messages = len(messages)
        # Only need head + 3 tail messages minimum (token budget decides the real tail size)
        _min_for_compress = self._protect_head_size(messages) + 3 + 1
        if n_messages <= _min_for_compress:
            self._structural_no_op_result(
                telemetry, "insufficient_messages", f"only {n_messages} messages (need > {_min_for_compress})",
                n_messages,
            )
            return messages
        display_tokens = current_tokens if current_tokens else self.last_prompt_tokens or estimate_messages_tokens_rough(messages)
        spare_pending_images = bool(self._spared_pending_tool_round(messages))
        # Unpruned copy for no-op/abort returns (history stays lossless) and finalize; head/tail are
        # assembled and measured from the pruned copy (#61932).
        canonical_messages = self._drop_blank_echoes(messages)
        # Phases 1-2: prune (cheap, no LLM call), drop blank echoes, determine boundaries on the pruned
        # copy so a pressure-demoted tail can compress (#61932)
        messages, pruned_count, compress_start, compress_end = self._plan_compaction_window(messages)
        if pruned_count and not self.quiet_mode:
            logger.info("Pre-compression: pruned %d old tool result(s)", pruned_count)
        n_messages = len(messages)
        if compress_start >= compress_end:
            self._record_compression_regions(
                head_messages=messages[:compress_start], middle_messages=[], tail_messages=messages[compress_end:],
            )
            self._structural_no_op_result(
                telemetry, "no_compressible_window",
                f"compress_start ({compress_start}) >= compress_end ({compress_end}) - transcript fits within tail budget",
                n_messages,
            )
            return canonical_messages
        prepared = self._take_prepared_summary(
            messages, compress_start, fresh=bool(fresh_summary or focus_topic or bypass_cooldown),
            provider_context=bool(memory_context.strip()),
        )
        compress_end = prepared.compress_end if prepared is not None else compress_end
        # Summarize first, archive after: the summarizer reads the ORIGINAL rows; _commit_window writes later.
        plan, messages = messages, summary_view(messages, canonical_messages, compress_start, compress_end)
        turns_to_summarize = messages[compress_start:compress_end]
        scan = self._scan_window_handoffs(messages, compress_start, compress_end, turns_to_summarize)
        turns_to_summarize = scan.turns_to_summarize
        self._record_compression_regions(
            head_messages=messages[:compress_start], middle_messages=turns_to_summarize, tail_messages=messages[compress_end:],
        )
        telemetry["chunk_count"] = 1 if turns_to_summarize else 0
        if not turns_to_summarize:
            # Window is only handoff rows (#59496): skip the aux call; _previous_summary is KEPT —
            # it came from this transcript.
            self._structural_no_op_result(
                telemetry, "empty_post_handoff_window",
                f"window {compress_start}-{compress_end} holds only already-summarized handoffs",
                n_messages,
            )
            return canonical_messages
        if not self.quiet_mode:
            self._log_compression_start(
                display_tokens, compress_start, compress_end, len(turns_to_summarize), n_messages - scan.tail_start,
            )

        # Phase 3: Generate structured summary (or skip the LLM when the middle is too small to matter)
        # Choke point for staleness that arose during phases 1-2: everything below writes shared state
        # (feasibility counters, fallback diagnostics, finalize's cursor/rearm resets), and the inner
        # _summarize_window/_generate_summary gates cover staleness arising during the LLM call itself.
        from agent.compaction.conversation_compression import _raise_if_stale_attempt

        _raise_if_stale_attempt(self)
        feasibility_skip = not (force or prepared) and (
            self._fallback_streak_skip(telemetry)
            or self._feasibility_skip(telemetry, turns_to_summarize, compress_start, compress_end)
        )
        summary = None  # pre-LLM summary skip (feasibility or benched model): no LLM call; Phase 4 inserts the deterministic fallback
        # The row _finalize_compressed restates after the summary: the summary sections must not quote it too.
        self._restated_inflight_row = self._task_for_restatement(
            canonical_messages, self._find_inflight_user_task(canonical_messages))
        try:
            if prepared:
                # The pass ran this window through _generate_summary; adopt its result as an inline call would.
                summary = self._adopt_prepared_summary(prepared)
            elif not feasibility_skip:
                summary = self._summarize_window(
                    messages, turns_to_summarize, scan, focus_topic, memory_context, bypass_cooldown,
                )
                if not summary and self._abort_on_summary_failure(
                    telemetry, compress_end - compress_start, scan.previous_summary_before,
                ):
                    return canonical_messages
            if not summary:
                summary = self._fallback_summary_for_window(
                    telemetry, turns_to_summarize, compress_end - compress_start, feasibility_skip,
                )
        finally:
            self._restated_inflight_row = None
        # Phase 4: the summary exists, so archive what the compaction drops or shortens, then assemble.
        messages, pruned_count = self._commit_window(canonical_messages, plan, pruned_count, compress_start, compress_end)
        compressed = self._assemble_with_archive_list(messages, compress_start, compress_end, scan, summary)
        return self._finalize_compressed(compressed, canonical_messages, n_messages, spare_pending_images, pruned_count)

    def _assemble_compressed(
        self, messages: list[dict[str, Any]], compress_start: int, compress_end: int, scan: _HandoffScan, summary: str,
    ) -> list[dict[str, Any]]:
        """Head + summary + tail from the pruned copy: its tool-result demotions are what let an oversized
        head/tail compress at all (#61932); tool-call arguments are never rewritten by pruning."""
        compressed = self._assemble_head(messages, compress_start)
        tail_messages = self._assemble_tail(messages, compress_end, scan.tail_start, scan.summary_indices)
        summary, compressed, tail_messages = with_skill_safety_rule(summary, compressed, tail_messages)
        summary_role, merge_into_tail, force_user_leading, first_tail_visible_idx = (
            self._summary_placement(compressed, tail_messages, compress_start)
        )
        summarized = messages[compress_start:scan.tail_start]  # what the summary replaces (a handoff can sit past the window): it keeps their data_use
        if not merge_into_tail:
            # Anchor timestamp to the summarized span so background compaction does not bump MAX(messages.timestamp) to now (#166359).
            summary_ts = max((float(ts) for m in messages[compress_start:compress_end] if isinstance(m, dict)
                              and not isinstance(ts := m.get("timestamp"), bool) and isinstance(ts, (int, float)) and ts > 0), default=None)
            compressed.append({"role": summary_role, "content": summary + "\n\n" + _SUMMARY_END_MARKER,
                               COMPRESSED_SUMMARY_METADATA_KEY: True, COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: bool(self._summary_has_user_turn),
                               **({"timestamp": summary_ts} if summary_ts is not None else {})})
            stamp_data_use(compressed[-1], sorted(data_use_requirement(summarized)))
        merge_target_idx = first_tail_visible_idx if force_user_leading and first_tail_visible_idx is not None else 0
        # Never emit leading exempt tool rounds ahead of a merged user turn on a system-only head (#121880).
        tail_offset = summary_tail_offset(compressed, merge_into_tail, force_user_leading, first_tail_visible_idx)
        for tail_idx, msg in enumerate(tail_messages[tail_offset:], start=tail_offset):
            if isinstance(msg, dict):
                msg[_COMPACTION_TAIL_MARKER] = True  # archive_and_compact treats originals as superseded (#86366)
            if merge_into_tail and tail_idx == merge_target_idx:
                self._merge_summary_into_tail_row(msg, summary, summary_role, force_user_leading)
                stamp_data_use(msg, sorted(data_use_requirement([msg, *summarized, *tail_messages[:tail_offset]])))
            compressed.append(msg)
        return compressed


# Compressors a pre-update process already built stay instances of the class ``isinstance`` checks name.
ContextCompressor = _prior_owned("ContextCompressor", type) or ContextCompressor  # type: ignore[misc]


def is_user_originated_turn(message: Any) -> bool:
    """True for human-authored user turns (not compaction scaffolding); dispatchers must use this, not a bare role check."""
    return user_originated_turn_view(message) is not None
