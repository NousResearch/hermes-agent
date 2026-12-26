"""The turn loop's threaded state record (``_LoopState``), moved out of the package
``__init__`` verbatim so the loop driver keeps its file under the health gate's line cap.

Dependency-free apart from ``agent.turn_retry_state`` and ``agent.compaction.turn.preflight_flow``
(both import ``agent.conversation_loop`` only inside functions, never at module level), so the
``__init__`` imports it at module top without a cycle."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from agent.turn_retry_state import RouteAttemptTally


@dataclass
class _LoopState:
    """Every local the turn loop threads through the phase helpers in ``agent/turn_*.py``.

    Helpers take the loop locals they need as keyword arguments named like these fields and
    return a verdict whose non-``action``/``result`` fields carry the same names;
    :func:`_run_phase` passes and copies them back by name, so a new helper input/output
    needs a field here and nothing else. Per-iteration slots are rebound by the phases
    before any later phase reads them, exactly as the former inline locals were."""

    # Fixed for the turn.
    user_message: Any
    system_message: Any
    original_user_message: Any
    conversation_history: Any
    effective_task_id: Any
    turn_id: Any
    _should_review_memory: Any
    _plugin_user_context: Any
    _ext_prefetch_cache: Any
    _spoken_reply_note: Any
    # Turn-scoped state (rebound by the phases).
    messages: Any
    active_system_prompt: Any
    current_turn_user_idx: Any
    _preflight_compression_blocked: Any
    # Compression attempt cap shared by the pre-API gate, 413 handlers and post-tool compaction:
    # a consecutive-ineffective-attempt backstop, rearmed only after a provider response
    # reports a prompt below threshold.
    max_compression_attempts: Any
    api_call_count: int = 0
    final_response: Any = None
    interrupted: bool = False
    failed: bool = False
    codex_ack_continuations: int = 0
    length_continue_retries: int = 0
    # Backstop for the refunding restarts (redirect / rebuilt-for-fallback). Unlike
    # ``retry_count`` (rebound to 0 each iteration) this survives across iterations until a
    # response arrives, so a runaway interrupt/redirect that keeps re-arming a restart flag
    # cannot refund the iteration budget forever and hold the turn lease indefinitely.
    restart_count: int = 0
    _outer_error_count: int = 0  # outer-loop exceptions this turn (#92450), see _MAX_OUTER_LOOP_ERRORS
    truncated_tool_call_retries: int = 0
    truncated_response_parts: list[tuple[str, bool]] = field(default_factory=list)
    compression_attempts: int = 0
    _last_preflight_pressure: Optional[int] = None
    # A provider overflow outweighs the rough-estimate calibration that defers preflight after
    # compaction: stays armed until the rebuilt request is below the threshold.
    _provider_overflow_recovery_pending: bool = False
    # A compression host-timeout ended the turn; finalize reuses the gateway context-recovery
    # contract (error/partial/compression_exhausted) (#98722).
    _compression_timeout_exhausted: bool = False
    _turn_exit_reason: str = "unknown"  # diagnostic: why the loop ended
    # Answer held back by a verification gate (best user-facing result if the continuation
    # exhausts the budget) and whether it was streamed as interim; ``_response_was_previewed``
    # is set ONLY if it becomes the final response (#65919).
    _pending_verification_response: Any = None
    _pending_verification_response_previewed: bool = False
    # MoA guidance retained across a pre-API compression, rebased next iteration (no second fan-out).
    pending_moa_prepared_request: Any = None
    # Failed requests on the current route this turn (on_session_end ``failure_attempts``).
    route_attempts: RouteAttemptTally = field(default_factory=RouteAttemptTally)
    # Pauses elective in-turn compaction after repeated summaries that bought only re-reads (#163542).
    turn_compaction_guard: TurnCompactionGuard = field(default_factory=TurnCompactionGuard)
    # Per-iteration slots.
    request_logger: Any = None
    api_messages: Any = None
    tools_for_api: Any = None
    _moa_prepared_request: Any = None
    approx_tokens: Any = None
    request_pressure_tokens: Any = None
    total_chars: Any = None
    thinking_spinner: Any = None
    api_start_time: Any = None
    retry_count: int = 0
    max_retries: Any = None
    _retry: Any = None
    finish_reason: str = "stop"
    response: Any = None  # None when every retry failed
    api_kwargs: Any = None  # None until built; read by the except handlers
    api_request_id: Any = None
    _original_api_kwargs: Any = None
    _llm_middleware_trace: Any = None
    api_duration: Any = None
    assistant_message: Any = None
    _iteration_budget_charged: bool = False
    _iteration_start: tuple[int, bool] = (0, False)  # call count and grace flag before it (``turn.deferral``)
    # The turn's recall-visibility state: the live builder always seeds TurnContext.turn_recall (_CTX_FIELDS).
    # Last and optional so a keyword builder that predates it keeps working: None judges each request afresh.
    _turn_recall: Any = None



