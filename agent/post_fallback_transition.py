"""The one owner of what a turn resets after ``_try_activate_fallback`` moves it to the next provider.

Every turn-loop site that may hand the turn to a fallback calls ``activate_fallback_transition``
with the way it resumes. On a switch it applies that resume's resets here and returns the typed
``PostFallbackTransition``; the site reads its counters from the fact instead of zeroing them
itself. ``None`` means no fallback took over, and the site goes on with its own terminal path.

A module no older release had: a process updated in place loads it fresh from disk next to the
stale ``agent.*`` modules it already holds. So it imports only the standard library and
``_refund_api_call``, which every release that has ``agent.compaction.turn.preflight_flow`` defines.
``agent.refused_routes``, imported on a switch, is as new and loads fresh too.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from agent.compaction.turn.preflight_flow import _refund_api_call

if TYPE_CHECKING:
    from agent.turn_retry_state import TurnRetryState


class FallbackResume(enum.Enum):
    """How the turn goes on after the switch. Each value is a distinct restart bound and refund."""

    # ``break`` out of the retry loop into ``apply_retry_restarts`` (bounded by ``restart_count``),
    # which re-runs ``prepare_iteration`` against the fallback: restart armed, retry and
    # compression counters zeroed.
    RESTART_ATTEMPT = "restart_attempt"
    # Empty-response exhaustion: ``continue`` the outer loop so preflight re-runs against the
    # fallback's window. The empty call is refunded (#77305) and the empty-retry streak cleared.
    OUTER_CONTINUE = "outer_continue"
    # Codex reasoning-only stall: hand back ``CODEX_FALLBACK_ACTIVATED``; the codex streaks are
    # cleared and, when the stall used the last iteration, the fallback gets one grace call.
    CODEX_STALL_HANDOFF = "codex_stall_handoff"
    # Codex app-server failed before the generic loop started: the caller re-runs the same user
    # turn on the generic loop. Nothing in the loop exists yet to reset.
    RERUN_TURN = "rerun_turn"


def _is_int(value: object) -> bool:
    return type(value) is int  # ``bool`` is an ``int`` subclass and is not a count


@dataclass(frozen=True, slots=True)
class PostFallbackTransition:
    """What a successful fallback switch left the turn with. Counters a resume does not own are
    ``None``: the site keeps its own value."""

    resume: FallbackResume
    retry_count: Optional[int] = None
    compression_attempts: Optional[int] = None
    api_call_count: Optional[int] = None
    grace_call: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.resume, FallbackResume):
            raise TypeError(f"resume must be a FallbackResume, got {type(self.resume).__name__}")
        for name in ("retry_count", "compression_attempts", "api_call_count"):
            value = getattr(self, name)
            if value is not None and not _is_int(value):
                raise TypeError(f"{name} must be an int or None, got {type(value).__name__}")
            if value is not None and value < 0:
                raise ValueError(f"{name} must not be negative, got {value}")
        if type(self.grace_call) is not bool:
            raise TypeError(f"grace_call must be a bool, got {type(self.grace_call).__name__}")
        restart = self.resume is FallbackResume.RESTART_ATTEMPT
        if restart != (self.retry_count == 0 and self.compression_attempts == 0):
            raise ValueError("retry_count and compression_attempts are 0 exactly on RESTART_ATTEMPT")
        if (self.resume is FallbackResume.OUTER_CONTINUE) != (self.api_call_count is not None):
            raise ValueError("api_call_count is carried exactly on OUTER_CONTINUE (the refunded count)")
        if self.grace_call and self.resume is not FallbackResume.CODEX_STALL_HANDOFF:
            raise ValueError("only CODEX_STALL_HANDOFF grants a grace call")

    @property
    def restart_armed(self) -> bool:
        """``_retry.restart_with_rebuilt_messages`` was set: the caller must ``break``."""
        return self.resume is FallbackResume.RESTART_ATTEMPT

    @property
    def restart_counters(self) -> tuple[int, int]:
        """``(retry_count, compression_attempts)`` a ``RESTART_ATTEMPT`` site resumes with."""
        if self.retry_count is None or self.compression_attempts is None:
            raise ValueError(f"{self.resume.name} does not reset the retry counters")
        return self.retry_count, self.compression_attempts

    @property
    def refunded_api_call_count(self) -> int:
        """The turn's call count after the ``OUTER_CONTINUE`` refund."""
        if self.api_call_count is None:
            raise ValueError(f"{self.resume.name} does not refund the API call")
        return self.api_call_count


def activate_fallback_transition(
    agent: Any, resume: FallbackResume, *, retry: Optional[TurnRetryState] = None,
    api_call_count: Optional[int] = None, **activation: Any,
) -> Optional[PostFallbackTransition]:
    """Try the next fallback (``activation`` goes to ``_try_activate_fallback`` as given) and, on a
    switch, apply *resume*'s resets. ``None`` when the chain is exhausted or the switch deferred.

    ``retry`` is required for ``RESTART_ATTEMPT``; ``api_call_count`` (this turn's count, the
    failed call included) for ``OUTER_CONTINUE`` and ``CODEX_STALL_HANDOFF``. Like the sites they
    replace, they are only read once a fallback took over: an exhausted chain never touches them."""
    if not isinstance(resume, FallbackResume):
        raise TypeError(f"resume must be a FallbackResume, got {type(resume).__name__}")
    from agent.refused_routes import live_route, mark_refused_route
    reason = activation.get("reason")
    refused = live_route(agent) if getattr(reason, "value", None) == "content_policy_blocked" else None
    if not agent._try_activate_fallback(**activation):
        return None
    if refused:
        mark_refused_route(agent, refused)  # skipped until the refused content leaves the conversation
    if resume in (FallbackResume.OUTER_CONTINUE, FallbackResume.CODEX_STALL_HANDOFF) and not _is_int(api_call_count):
        raise TypeError(f"{resume.name} needs api_call_count as an int, got {type(api_call_count).__name__}")
    if resume is FallbackResume.RESTART_ATTEMPT:
        if retry is None:
            raise ValueError("RESTART_ATTEMPT needs the turn's retry state")
        # ``prepare_iteration`` is the single owner that rebinds the system prompt to the new
        # route; the armed restart re-enters it and rebuilds the request.
        retry.primary_recovery_attempted = False
        retry.restart_with_rebuilt_messages = True
        return PostFallbackTransition(resume, retry_count=0, compression_attempts=0)
    if resume is FallbackResume.OUTER_CONTINUE:
        assert api_call_count is not None
        agent._empty_content_retries = 0
        # A provider switch, not a model turn: refund it so a mid-turn fallback doesn't eat the
        # iteration budget (#77305).
        return PostFallbackTransition(resume, api_call_count=_refund_api_call(agent, api_call_count))
    if resume is FallbackResume.CODEX_STALL_HANDOFF:
        assert api_call_count is not None
        # The trigger may have consumed the turn budget; without a grace call the loop exits
        # before the fallback is ever asked.
        grace = api_call_count >= agent.max_iterations or agent.iteration_budget.remaining <= 0
        if grace:
            agent._budget_grace_call = True
        agent._codex_incomplete_retries = 0
        agent._codex_reasoning_only_streak = 0
        return PostFallbackTransition(resume, grace_call=bool(grace))
    return PostFallbackTransition(resume)
