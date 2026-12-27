"""Per-agent TTL memory of fallback rung outcomes: the fallback chain's "healing" gap.

The chain is walked in order, so a rung that just failed (429/quota/5xx/connection) is tried
FIRST again on the next turn. This records each rung's last outcome keyed by
``(provider, model)`` and lets the walk skip a rung whose failure is hard and recent:
rate limit ~10 min, server/connection/timeout ~5 min, auth until the chain config changes.
A success clears the rung, TTL expiry re-admits it.

The map lives on the agent (``agent._fallback_rung_health``) and is in-process only: nothing
is persisted, so a restart forgets every rung. A cached agent keeps it across turns; sharing
it process-wide (a gateway that rebuilds agents) and persisting it per session are follow-ups.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from typing import Any, Iterable, Optional

from agent.error_classifier import FailoverReason

logger = logging.getLogger(__name__)

RATE_LIMIT_TTL_S = 600.0   # 429 / quota throttling
TRANSIENT_TTL_S = 300.0    # 5xx, connection refused, timeout
# ``auth`` has no TTL: the rung is re-admitted only by a success or a chain config change
# (``clear_auth_failures``), because waiting cannot fix a rejected credential.

_TTLS: dict[str, Optional[float]] = {
    "rate_limit": RATE_LIMIT_TTL_S,
    "server": TRANSIENT_TTL_S,
    "connection": TRANSIENT_TTL_S,
    "timeout": TRANSIENT_TTL_S,
    "auth": None,
}

_LABELS = {
    "rate_limit": "rate-limited",
    "server": "server error",
    "connection": "unreachable",
    "timeout": "timed out",
    "auth": "auth failed",
}

# Classification -> failure class. A reason that says nothing about the ROUTE's health
# (context overflow, a rejected payload, a content-policy block on one prompt) maps to None:
# remembering it would bench a rung that is fine.
_REASON_CLASSES: dict[FailoverReason, str] = {
    FailoverReason.rate_limit: "rate_limit",
    FailoverReason.upstream_rate_limit: "rate_limit",
    FailoverReason.auth: "auth",
    FailoverReason.auth_permanent: "auth",
    FailoverReason.model_entitlement: "auth",
    # A 402 needs an account change (top-up) like an auth failure needs a credential change.
    FailoverReason.billing: "auth",
    FailoverReason.overloaded: "server",
    FailoverReason.server_error: "server",
    FailoverReason.upstream_blocked: "server",
    FailoverReason.timeout: "timeout",
}

_HEALTH_ATTR = "_fallback_rung_health"


class _RungOutcome:
    __slots__ = ("at", "detail", "failure_class")

    def __init__(self, failure_class: str, at: float, detail: str = "") -> None:
        self.failure_class = failure_class
        self.at = at
        self.detail = detail


_lock = threading.Lock()


def _key(provider: Any, model: Any) -> tuple[str, str]:
    return (str(provider or "").strip().lower(), str(model or "").strip())


def monotonic_now() -> float:
    """Monotonic seconds; tests inject their own clock through the ``now=`` arguments."""
    return time.monotonic()


def _state(agent: Any) -> dict[tuple[str, str], _RungOutcome]:
    """The agent's outcome map, created on first use (agents are plain objects, no slots)."""
    state = getattr(agent, _HEALTH_ATTR, None)
    if not isinstance(state, dict):
        state = {}
        setattr(agent, _HEALTH_ATTR, state)
    return state


def failure_class_for_reason(reason: Optional[FailoverReason]) -> Optional[str]:
    """Failure class for a classified failover reason, or None when it says nothing about the
    route's health (the rung stays eligible)."""
    return _REASON_CLASSES.get(reason) if reason is not None else None


def record_rung_failure(
    agent: Any, provider: Any, model: Any, failure_class: Optional[str], *,
    now: Optional[float] = None, detail: str = "",
) -> None:
    """Remember that the rung just failed. A None/unknown class is ignored (nothing to bench)."""
    if not failure_class or failure_class not in _TTLS:
        return
    key = _key(provider, model)
    if not key[0] or not key[1]:
        return
    with _lock:
        _state(agent)[key] = _RungOutcome(
            failure_class, now if now is not None else monotonic_now(), detail,
        )


def record_rung_success(agent: Any, provider: Any, model: Any) -> bool:
    """Clear the rung: it answered, so any remembered failure is void. True when one was cleared."""
    key = _key(provider, model)
    with _lock:
        return _state(agent).pop(key, None) is not None


def rung_skip_reason(agent: Any, provider: Any, model: Any, *, now: Optional[float] = None) -> Optional[str]:
    """Why the rung should be skipped right now (a short phrase with the retry hint), or None when
    it is eligible: no failure remembered, or its TTL expired (the entry is dropped on read)."""
    key = _key(provider, model)
    current = now if now is not None else monotonic_now()
    with _lock:
        state = _state(agent)
        outcome = state.get(key)
        if outcome is None:
            return None
        ttl = _TTLS.get(outcome.failure_class)
        if ttl is None:
            return f"{_LABELS.get(outcome.failure_class, outcome.failure_class)}, needs a config change"
        remaining = outcome.at + ttl - current
        if remaining <= 0:
            del state[key]
            return None
    return f"{_LABELS.get(outcome.failure_class, outcome.failure_class)}, retry in ~{_format_remaining(remaining)}"


def _format_remaining(seconds: float) -> str:
    if seconds < 90:
        return f"{max(1, math.ceil(seconds))} s"
    return f"{math.ceil(seconds / 60)} min"


def clear_rung_health(agent: Any) -> None:
    """Forget every rung for this agent (tests, a full chain reset)."""
    with _lock:
        _state(agent).clear()


def clear_auth_failures(agent: Any) -> None:
    """Re-admit every rung benched by an auth/billing failure: a chain config change means the
    credential or endpoint may have changed, and waiting can never fix it."""
    with _lock:
        state = _state(agent)
        for key in [k for k, v in state.items() if v.failure_class == "auth"]:
            del state[key]


def forget_rungs(agent: Any, entries: Iterable[dict[str, Any]]) -> None:
    """Drop memory for rungs no longer in the chain (a config edit removed them)."""
    keep = {_key(e.get("provider"), e.get("model")) for e in entries or [] if isinstance(e, dict)}
    with _lock:
        state = _state(agent)
        for key in [k for k in state if k not in keep]:
            del state[key]
