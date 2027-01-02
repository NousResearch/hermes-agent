"""Per-attempt recovery bookkeeping (``TurnRetryState``) for the conversation turn loop.
Dependency-free so it imports without a cycle."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class RouteAttemptTally:
    """Failed logical requests on one route this turn (``on_session_end`` ``failure_attempts``).

    Owned by the turn loop state, so it outlives the per-iteration ``TurnRetryState`` and the
    retry budget, which repairs, transport rebuilds and auto-recovery cycles reset; only a new
    route visit (``route_verdicts.route_visit``) restarts it. Transport-internal replays inside
    one request (stream reconnects, the non-streaming re-issue after a 5xx) are not counted."""

    route_visit: int | None = None
    count: int = 0

    def record(self, route_visit: int) -> int:
        if route_visit != self.route_visit:
            self.route_visit, self.count = route_visit, 0
        self.count += 1
        return self.count


@dataclass
class TurnRetryState:
    """One-shot recovery guards + restart signals for a single API-call attempt.

    A fresh instance is created per ``api_call_count`` iteration; each guard fires at
    most once, and ``restart_with_*`` signals tell the loop to rebuild and retry.
    Loop-control (``retry_count``, ``max_retries``) stays as plain loop locals."""

    # Per-provider OAuth / credential refresh guards
    codex_auth_retry_attempted: bool = False
    anthropic_auth_retry_attempted: bool = False
    nous_auth_retry_attempted: bool = False
    nous_paid_entitlement_refresh_attempted: bool = False
    # Nous free tier: one model move onto the tier's own model after a ``model_not_free``
    # refusal, and one route re-read after a wrong-host refusal (``anon_on_paid_host``).
    welcome_model_switch_attempted: bool = False
    welcome_route_heal_attempted: bool = False
    # Provider-profile runtime refresh (``refresh_runtime_credentials``): one 401 refresh, and a
    # separate one for a non-auth error the profile reads as a stale credential.
    provider_auth_refresh_attempted: bool = False
    provider_stale_refresh_attempted: bool = False
    vertex_auth_retry_attempted: bool = False

    # Format / payload recovery guards
    thinking_sig_retry_attempted: bool = False
    # Route-scoped one-shot repairs: the route visit (``route_verdicts.route_visit``) each was spent on.
    # A route change resets the verdicts and starts a new visit, which re-arms them.
    invalid_encrypted_content_retry_visit: int | None = None
    native_compaction_reject_retry_visit: int | None = None
    image_shrink_retry_attempted: bool = False
    audio_too_large_retry_attempted: bool = False
    payload_image_shrink_attempts: int = 0
    multimodal_tool_content_retry_attempted: bool = False
    reasoning_mandatory_retry_visit: int | None = None
    # The rung's retry went out at a level the route's 400 listed; and the drop after that was refused too.
    reasoning_clamp_visit: int | None = None
    reasoning_clamp_drop_visit: int | None = None
    too_many_images_retry_attempted: bool = False
    oauth_1m_beta_retry_attempted: bool = False
    llama_cpp_grammar_retry_attempted: bool = False

    # Transport / rate-limit recovery
    primary_recovery_attempted: bool = False
    has_retried_429: bool = False
    # Shared rate-limit pacing (agent/request_pacing.py): this call's place in the queue, the request in hand,
    # when its refusals began to cost no attempt (others on the login were served) and the longest pause asked for.
    pacing_order: int | None = None
    pacing_ticket: Any = None
    pacing_spared_since: float = 0.0
    pacing_asked_s: float = 0.0
    # Credit-limited 402 ("can only afford N tokens") already retried with a lowered output cap.
    affordable_402_clamp_attempted: bool = False
    # Persistent 401/403 already escalated to the fallback chain once this attempt.
    auth_failover_attempted: bool = False
    # Post-exhaustion auto-recovery cycles spent on this API call (agent.auto_recovery_cycles caps it).
    auto_recovery_cycles_used: int = 0
    # Seconds this API call already spent waiting for the network (agent.offline_wait_minutes caps it).
    offline_waited_s: float = 0.0

    # Restart signals (read by the outer loop after the attempt)
    restart_with_compressed_messages: bool = False
    restart_with_length_continuation: bool = False
    # A fallback activation (incl. content-filter stream stalls) rolled partial content
    # off ``messages``; re-issue the call against the new provider.
    restart_with_rebuilt_messages: bool = False
    # A user correction cancelled the in-flight request: append a role-safe checkpoint +
    # user message, rebuild the payload, and retry the same logical iteration.
    restart_with_redirected_messages: bool = False
