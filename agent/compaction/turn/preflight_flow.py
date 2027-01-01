"""Per-turn compaction flow: the convergence guard, the engine readings every site shares, and the entry points.

The passes live in topic modules beside this one: ``turn_start`` (idle and preflight compaction before the
loop), ``pre_api`` (the gate before each request), ``post_tool`` (after tool results), ``projection`` (the
recoverable tool-result prune tried before a summary), ``overflow_holds`` (when a rejected request defers rather
than exhausts) and ``tool_novelty`` (the guard's fingerprints). Callers import every name from here.

No release or canary shipped the topic modules, and importing this one loads only the standard library: a
process that outlived ``hermes update`` and still holds older compaction modules never gets a stale copy of it
through an old path's shim, and consults its cached modules only when a function runs. So every first-party
dependency of these modules is imported inside the function that uses it, and ``__getattr__`` loads a topic on
first use. Predicates and estimators that tests patch on ``agent.turn_context`` are read through that module at
call time so patches intercept.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from agent.compaction.guard import GuardDecision
    from agent.compaction.turn.admission import EngineAdmission, RequestFacts

    from .overflow_holds import cooldown_resend_deferral, note_overflow_progress, overflow_noop_deferral_reason
    from .post_tool import compress_after_tool_results
    from .pre_api import run_preflight_gate
    from .projection import (
        _commit_projected_sizes, _proactive_tool_result_prune, _repriced_anchors, _session_compression_lock,
        publish_committed_prune,
    )
    from .turn_start import (
        _codex_native_auto_compaction, idle_compaction_admission, idle_reference_timestamp, run_turn_start_compaction,
    )

_TOPICS = {
    "overflow_holds": (
        "_overflow_deferral_streak", "cooldown_resend_deferral", "note_overflow_progress", "overflow_noop_deferral_reason",
    ),
    "post_tool": ("compress_after_tool_results",),
    "pre_api": ("run_preflight_compression", "run_preflight_gate"),
    "projection": (
        "_commit_projected_sizes", "_proactive_tool_result_prune", "_project_instead_of_summary", "_repriced_anchors",
        "_session_compression_lock", "_unstamped_request_context", "publish_committed_prune",
    ),
    "tool_novelty": ("MIN_LINE_CHARS", "_mask_screenshot_paths", "_normalized_lines"),
    "turn_start": (
        "_codex_native_auto_compaction", "_run_preflight_passes", "idle_compaction_admission",
        "idle_reference_timestamp", "run_turn_start_compaction",
    ),
}
_TOPIC_OF = {name: topic for topic, names in _TOPICS.items() for name in names}


def __getattr__(name: str) -> Any:
    topic = _TOPIC_OF.get(name)
    if topic is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return vars(importlib.import_module(f"agent.compaction.turn.{topic}"))[name]


_turn_context_logger = logging.getLogger("agent.turn_context")
logger = logging.getLogger("agent.conversation_loop")


# In-turn convergence guard: stop elective summaries that only buy re-reads (#163542).
#
# A turn that needs several large tool outputs visible at once (six ~8K-token files in a 64K window) cannot fit them
# under the elective threshold. Each summary drops some, the model reads them again, and that refill triggers the
# next summary: a livelock that never answers. Headroom checks miss it because every summary clears plenty of room.
#
# The progress test is the tool output itself. Every normalized line seen this turn is fingerprinted: re-reads, exact
# or with slightly different arguments, return the same lines, and the few that differ (offset hints, repeat-read
# notes) stay under the novelty share. An elective compaction after a cycle of almost all already-seen output is a
# strike; genuinely new output resets the count. ``PAUSE_STRIKES`` consecutive strikes pause elective compaction for
# the rest of THIS turn, but only while the request plus its output reserve still fits the model window: past that it
# runs as before, so a provider that clips instead of rejecting never answers from a truncated prompt. Overflow
# recovery and manual /compress never consult this guard, and every user turn builds a fresh one with its loop state.

# Consecutive non-progress elective compactions that pause elective compaction for the turn.
PAUSE_STRIKES = 2
# A cycle is progress when its unseen tool output reaches this many characters...
NOVEL_MIN_CHARS = 64
# ...and this share of all tool output the cycle produced (varied-argument hints stay below it).
NOVEL_MIN_FRACTION = 0.05
# Bounded fingerprint memory. Forgetting the oldest entries can only make old content look new,
# which errs toward "progress" (never a false pause).
MAX_FINGERPRINTS = 32_768

PAUSE_WARNING = (
    "⚠ Automatic summaries keep dropping content that this turn then re-reads ({strikes} in a row with no new "
    "tool output). Pausing automatic summaries for the rest of this turn so the working set can fit; "
    "overflow recovery and /compress still work."
)

class TurnCompactionGuard:
    """Per-turn decision owner for elective compaction convergence (lives on the loop state)."""

    def __init__(self) -> None:
        self._seen: dict[int, None] = {}
        self._novel_chars = 0
        self._total_chars = 0
        self.strikes = 0
        self.paused = False
        self.waits = 0  # other paths' compactions this turn waited out (``turn.deferral``)

    def observe_tool_rows(self, rows: Iterable[Any]) -> None:
        """Fingerprint the tool results one round appended (deduping within each row)."""
        from .tool_novelty import _normalized_lines

        for row in rows:
            if isinstance(row, dict) and row.get("role") == "tool":
                seen_in_row: set[int] = set()
                for line in _normalized_lines(row.get("content")):
                    self._observe_line(line, seen_in_row)

    def _observe_line(self, line: str, seen_in_row: set[int]) -> None:
        key = int.from_bytes(hashlib.blake2b(line.encode("utf-8", "replace"), digest_size=8).digest(), "big")
        if key in seen_in_row:
            return
        seen_in_row.add(key)
        self._total_chars += len(line)
        if key in self._seen:
            return
        self._novel_chars += len(line)
        self._seen[key] = None
        if len(self._seen) > MAX_FINGERPRINTS:
            del self._seen[next(iter(self._seen))]

    def admits_skip(self, agent: Any, request_tokens: Any) -> bool:
        """Whether this request may be sent without the elective compaction it would otherwise get:
        only while paused AND the request plus its output reserve fits the model window."""
        from agent.compaction.persistence.locks import request_fits_with_output_reserve
        return self.paused and request_fits_with_output_reserve(agent, request_tokens)

    def note_compaction(self, agent: Any, *, elective: bool, committed: bool = True) -> None:
        """Score the cycle a committed elective compaction ends; pause (and warn once) on the K-th
        strike. Uncommitted/aborted calls, cycles with negligible tool output, and provider-proven
        overflow recoveries are not scored as re-read strikes."""
        if not elective or not committed:
            return
        if self._total_chars < NOVEL_MIN_CHARS:
            self._novel_chars = self._total_chars = 0
            return
        progressed = self._novel_chars >= max(NOVEL_MIN_CHARS, self._total_chars * NOVEL_MIN_FRACTION)
        self._novel_chars = self._total_chars = 0
        self.strikes = 0 if progressed else self.strikes + 1
        if self.strikes >= PAUSE_STRIKES and not self.paused:
            self.paused = True
            agent._emit_warning(PAUSE_WARNING.format(strikes=self.strikes))


@dataclass
class CompactionOutcome:
    """Locals rebuilt by turn-start compaction (``build_turn_context`` reads them back)."""

    messages: list[dict[str, Any]]
    active_system_prompt: str | None
    conversation_history: list[dict[str, Any]] | None
    current_turn_user_idx: int
    # A preflight pass (threshold or engine-driven) actually rebuilt ``messages``.
    compressed: bool = False
    # Preflight proved an immediate retry ineffective (no progress / insufficient).
    blocked: bool = False


@dataclass
class PreflightGateVerdict:
    """``action``: ``"fallthrough"`` (make the API call), ``"continue"`` (window grown or
    history compacted — the call/budget was refunded, re-enter the turn loop and
    re-measure), ``"break"`` (turn ends: compression timeout or non-actionable compaction
    handoff — ``final_response``/``failed``/``_turn_exit_reason`` set), ``"defer_unsent"``
    (wait for another pass before returning an unsent turn), or ``"return"``
    (``result`` is the turn's result dict). The other fields are the loop locals the gate
    rebinds; ``_last_preflight_pressure`` is re-armed only by a compression pass."""

    action: Literal["fallthrough", "continue", "break", "defer_unsent", "return"]
    pending_moa_prepared_request: Any
    messages: Any
    active_system_prompt: Any
    conversation_history: Any
    api_call_count: Any
    compression_attempts: Any
    final_response: Any
    failed: Any
    _turn_exit_reason: Any
    _compression_timeout_exhausted: Any
    _preflight_compression_blocked: Any
    _provider_overflow_recovery_pending: Any
    _last_preflight_pressure: Any
    result: dict[str, Any] | None = None


# ── What a turn reads from its engine ──
#
# Optional engine hooks, each looked up on its own: a plugin or duck-typed engine may publish one without the
# rest. A test double may answer any of them with a mock, so only a real int counts as a number.


def _real_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _awaiting_real_usage(compressor: Any) -> bool:
    """A fresh compaction or native checkpoint must reach the provider before a local estimate counts
    (``ContextEngine.awaiting_real_usage_after_compression``)."""
    return bool(getattr(compressor, "awaiting_real_usage_after_compression", False))


def _active_cooldown(compressor: Any) -> Any:
    """The engine's active summary-failure cooldown record, or None (``CooldownEngine``)."""
    return getattr(compressor, "get_active_compression_failure_cooldown", lambda: None)()


def _cooldown_seconds(cooldown: Any) -> float:
    remaining = cooldown.get("remaining_seconds") if isinstance(cooldown, dict) else None
    return max(0.0, float(remaining)) if isinstance(remaining, (int, float)) and not isinstance(remaining, bool) else 0.0


def _cooldown_block_reason(cooldown: Any) -> str | None:
    """The ``cooldown:<s>`` block reason for an active summary-failure cooldown record, or None."""
    return f"cooldown:{_cooldown_seconds(cooldown):.0f}" if cooldown else None


def _defers_to_real_usage(agent: Any, compressor: Any, tokens: int) -> bool:
    """A whole-context rough estimate the provider's next real count must confirm. A usage-anchored figure
    (real usage + the delta appended since) never defers; the anchor flag is stamped per request by the
    request assembly."""
    if vars(agent).get("_request_pressure_anchored") is True:
        return False
    return bool(getattr(compressor, "should_defer_preflight_to_real_usage", lambda _tokens: False)(tokens))


def _last_compaction_tokens(compressor: Any) -> int:
    """What the previous pass actually produced, 0 when unknown."""
    return _real_int(getattr(compressor, "last_compression_rough_tokens", 0)) or 0


def _lift_structural_backoff(compressor: Any, rows: int) -> None:
    """A structural no-op ("nothing eligible among N messages") is a verdict about that transcript; the gateway
    daemon keeps the compressor across turns, so a grown transcript re-arms it."""
    lift = getattr(compressor, "lift_structural_backoff_if_grown", None)
    if callable(lift):
        lift(rows)


def _display_snapshot(compressor: Any) -> int | None:
    """The display reading an interrupted turn rolls back to; None keeps that rollback disarmed."""
    snapshot = getattr(compressor, "snapshot_preflight_display_tokens", None)
    return _real_int(snapshot()) if callable(snapshot) else None


def _seed_display(compressor: Any, tokens: int) -> None:
    """Display-only seed: a real provider reading wins and the -1 sentinel stays protected. Also feeds the
    tool-loop gate on usage-less responses."""
    seed = getattr(compressor, "maybe_seed_preflight_display_tokens", None)
    if callable(seed):
        seed(tokens)


def _wants_maintenance(compressor: Any, messages: list[Any]) -> bool:
    """Whether the engine asks for a pass below the threshold (``should_compress_preflight``)."""
    wants = getattr(compressor, "should_compress_preflight", None)
    if not callable(wants):
        return False
    try:
        return bool(wants(messages))
    except Exception as exc:  # health: allow BLE001 -- a buggy engine must never break an otherwise-healthy turn
        _turn_context_logger.debug("should_compress_preflight raised %s; skipping engine-driven preflight maintenance", exc)
        return False


def _known_window(compressor: Any) -> int:
    """The engine's context window, 0 when it declares none."""
    return max(0, _real_int(getattr(compressor, "context_length", None)) or 0)


def _prune_hook(compressor: Any, *, explicit_accept: bool = False) -> Any:
    """The engine's ``prune_tool_results_only`` hook, or None. ``explicit_accept``: only an engine that
    declares ``accept`` by name (a ``**kwargs`` hook would ignore the fit check and commit anyway)."""
    from agent.compaction.summary import accepts_keyword_argument

    prune = getattr(compressor, "prune_tool_results_only", None)
    if not callable(prune) or (explicit_accept and not accepts_keyword_argument(prune, "accept", explicit=True)):
        return None
    return prune


def _lacks_session_store(compressor: Any) -> bool:
    """The built-in prunes only a session with a store row. It opts in to that gate, so a plugin engine that
    keeps its own originals is never held to the built-in's private fields."""
    return bool(getattr(compressor, "prune_needs_session_store", False)) and (
        getattr(compressor, "_session_db", None) is None or not getattr(compressor, "_session_id", "")
    )


def _anchored_tokens(agent: Any, messages: list[Any]) -> int | None:
    """The provider's last prompt count plus a rough delta for only the rows appended since, or None."""
    from agent.compaction.context_accounting import anchored_context_tokens

    return anchored_context_tokens(messages, getattr(agent, "_usage_anchor", None))


# ── Helpers shared by every compression-attempt site ──


def _clear_overflow_warn(agent: Any) -> None:
    """Re-arm the context-overflow warning dedup: compression runs or the request is back under its limit, so a
    later blocked turn warns again (#62625). A host without the notice hooks has nothing to re-arm."""
    clear = getattr(agent, "_clear_context_overflow_warn", None)
    if callable(clear):
        clear()


def _reset_retry_state_after_compaction(agent: Any) -> None:
    """Give the compacted request a fresh chance: clear retry/empty-response state."""
    agent._empty_content_retries = 0
    agent._thinking_prefill_retries = 0
    agent._last_content_with_tools = None
    agent._last_content_tools_all_housekeeping = False
    agent._mute_post_response = False


def _request_verdict(
    agent: Any, compressor: Any, tokens: int, *, overflow: bool = False, facts: RequestFacts | None = None,
) -> tuple[GuardDecision, EngineAdmission]:
    """``(verdict, engine admission)`` for one request: the agent's ``CompactionSession.before_request``,
    handed the engine's lazily-taken latch reading (``EngineAdmission``) and the host facts. The one place
    every automatic turn site decides whether to compact."""
    from agent.compaction.guard import Trigger
    from agent.compaction.turn.admission import EngineAdmission, decision_session, request_verdict

    admission = EngineAdmission(compressor, tokens, overflow=overflow)
    # ``CompactionSession.before_request``, through the leaf that implements it (rolling-update safe).
    verdict = request_verdict(
        decision_session(agent), tokens, now_monotonic=time.monotonic(), now_wall=time.time(),
        trigger=Trigger.OVERFLOW if overflow else Trigger.PRE_API, admission=admission, facts=facts,
    )
    return verdict, admission


def _announce(agent: Any, compressor: Any, phase: str, default_message: str, tokens: int, **facts: Any) -> None:
    """Emit the engine's status line for an automatic pass that is about to run."""
    from agent.context_engine import automatic_compaction_status_message

    status = automatic_compaction_status_message(
        compressor, phase=phase, default_message=default_message, approx_tokens=tokens, model=agent.model, **facts,
    )
    if status:
        agent._emit_status(status)


def _apply_grown_window(agent: Any, compressor: Any, grown: int) -> None:
    """A managed local runtime granted a bigger window: recalibrate the compressor."""
    compressor.update_model(
        agent.model, grown, base_url=agent.base_url or "", api_key=agent.api_key or "",
        provider=agent.provider or "", api_mode=agent.api_mode or "",
    )
    agent._buffer_status(
        f"📈 Context window grown to {grown // 1024}K "
        f"(local model; conversation continues uncompressed)"
    )


def _refund_api_call(agent: Any, api_call_count: int) -> int:
    """Refund the call count and iteration budget for a pass that should not consume it:
    one that never reached the provider (preflight) or a provider-switch fallback hop."""
    api_call_count -= 1
    agent._api_call_count = api_call_count
    agent.iteration_budget.refund()
    return api_call_count


def _reanchor(agent: Any, messages: list[Any], user_message: Any) -> int:
    """Compaction rebuilt ``messages``: re-anchor this turn's user index so the
    api_content stamp, injection site and persist-override row hit the same dict."""
    from agent.turn_context import reanchor_current_turn_user_idx

    # The staged uid is immutable: a projection without it (a context engine that rebuilt the rows) leaves the
    # turn unproven (-1), so no override lands; build_api_messages still sends the turn's context on the wire.
    idx = reanchor_current_turn_user_idx(messages, user_message, agent._current_turn_message_uid)
    agent._persist_user_message_idx = idx
    return idx


def _compaction_committed(agent: Any, result_messages: Any, input_messages: Any) -> bool:
    """True iff ``_compress_context`` committed a summary (not aborted/unchanged)."""
    try:
        status = agent._last_compression_outcome.status
    except AttributeError:
        status = None
    return status == "committed" if isinstance(status, str) else result_messages is not input_messages


def _pass_noop_signal(agent: Any, *, unchanged: bool) -> str | None:
    """Why an automatic pass left the rows ``unchanged`` without failing: ``"lock"`` when another path holds
    the compaction lock, the transient guard's block reason when one no-oped it, else None."""
    from agent.compaction.conversation_compression import compression_blocked_transiently, compression_skipped_due_to_lock

    if not unchanged:
        return None
    if compression_skipped_due_to_lock(agent):
        return "lock"
    return agent._compression_blocked_transient if compression_blocked_transiently(agent) else None
