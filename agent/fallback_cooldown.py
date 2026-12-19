"""Primary rate-limit cooldown arming and per-session model rejection markers, shared by the
fallback walk (chat_completion_helpers) and restore_primary_runtime (agent_runtime_helpers)."""
import collections
import logging
import math
import threading
import time
from typing import Any

import hermes_time

from agent.error_classifier import FailoverReason

logger = logging.getLogger(__name__)

_RATE_LIMIT_FAILOVER_REASONS = frozenset({FailoverReason.rate_limit, FailoverReason.billing, FailoverReason.upstream_rate_limit})

# Fallback chain exhausted on a non-rate-limit failure (#24996): arm a short
# cooldown so the NEXT turn's restore_primary_runtime stays gated instead of
# resetting _fallback_index=0 and re-marshaling the whole context across every
# provider again (memory/swap exhaustion on constrained hosts). Rate-limit /
# billing reasons keep their own longer cooldown.
_FALLBACK_EXHAUSTED_COOLDOWN_S = 5.0


def _fallback_chain_exhausted(agent, reason: FailoverReason | None) -> bool:
    """Chain exhausted (always False). A non-empty chain walked on a non-rate-limit failure arms a
    short cooldown so next turn's restore_primary_runtime stays gated instead of replaying the whole
    context across every provider again."""
    if agent._fallback_chain and reason not in _RATE_LIMIT_FAILOVER_REASONS:
        agent._rate_limited_until = max(
            getattr(agent, "_rate_limited_until", 0) or 0, hermes_time.deadline_clock() + _FALLBACK_EXHAUSTED_COOLDOWN_S)
    return False


def _provider_reset_delay(reset_at) -> float | None:
    """Seconds until the provider-declared reset, or None when missing/invalid/expired."""
    from agent.credential_pool import _parse_absolute_timestamp
    parsed = _parse_absolute_timestamp(reset_at)
    delay = parsed - time.time() if parsed is not None else None
    if delay is not None and math.isfinite(delay) and delay > 0:
        return delay
    return None


def switch_deferred_by_reset(agent, reason: FailoverReason | None, reset_at) -> bool:
    """Opt-in ``fallback.min_switch_reset_seconds`` (default 0 = off, #117484): when the primary's
    rate limit reopens sooner than N seconds, switching model mid-task costs more than waiting, so
    the fallback walk is skipped and the retry loop's own backoff rides out the window. Only for
    rate-limit failovers leaving the primary with a valid future ``reset_at``."""
    if reason not in _RATE_LIMIT_FAILOVER_REASONS or getattr(agent, "_fallback_activated", False):
        return False
    try:
        from hermes_cli.config import load_config
        threshold = float((load_config() or {}).get("fallback", {}).get("min_switch_reset_seconds") or 0)
    except Exception:
        return False
    if threshold <= 0:
        return False
    delay = _provider_reset_delay(reset_at)
    if delay is None or delay >= threshold:
        return False
    logging.info("Rate limit resets in %.0f s (< fallback.min_switch_reset_seconds=%.0f): staying on the primary", delay, threshold)
    return True


def _on_primary_route(agent) -> bool:
    """True when the agent's live route IS the ``_primary_runtime`` snapshot: provider, model and
    endpoint, the triple that keys a fallback entry (``_fallback_entry_key``). A provider name
    alone is not an identity: two ``custom`` endpoints (or one provider's other model) share it."""
    from hermes_cli.route_identity import normalize_route_base_url
    rt = getattr(agent, "_primary_runtime", None) or {}
    if not str(rt.get("provider") or "").strip():
        return False

    def ident(provider, model, base_url):
        return (str(provider or "").strip().lower(), str(model or "").strip(), normalize_route_base_url(base_url or ""))

    live = ident(getattr(agent, "provider", ""), getattr(agent, "model", ""), getattr(agent, "base_url", ""))
    return live == ident(rt.get("provider"), rt.get("model"), rt.get("base_url"))


def _arm_rate_limit_cooldown(
    agent, reason: FailoverReason | None, reset_at=None,
) -> int | None:
    """Arm the primary cooldown until the provider reset, or use exponential backoff.

    ``reset_at`` is an absolute wall-clock timestamp while ``_rate_limited_until`` uses the suspend-inclusive deadline clock;
    convert through a duration so wall-clock epoch values never enter the deadline comparison.
    Missing, invalid, or expired provider resets retain the 60s → 2m → ... → 4h fallback.
    Only arm when leaving the primary: chain-switching from an active fallback means the primary
    was not the failing source. Return the armed cooldown in seconds, or None when not armed.
    """
    if reason not in _RATE_LIMIT_FAILOVER_REASONS:
        return None
    if getattr(agent, "_fallback_activated", False) and not _on_primary_route(agent):
        return None
    backoff_count = getattr(agent, "_rate_limit_backoff_count", 0)
    agent._rate_limit_backoff_count = backoff_count + 1
    provider_delay = _provider_reset_delay(reset_at)
    if provider_delay is not None:
        backoff_seconds = math.ceil(provider_delay)
        source = "provider reset"
    else:
        backoff_seconds = min(60 * (2 ** backoff_count), 14400)
        source = "exponential fallback"
    agent._rate_limited_until = hermes_time.deadline_clock() + backoff_seconds
    logging.info(
        "Rate-limit backoff level %d: cooldown %d s (%.1f min, backoff#%d, %s)",
        backoff_count, backoff_seconds, backoff_seconds / 60, backoff_count + 1, source,
    )
    return backoff_seconds


def _mark_entitlement_rejected_model(agent, api_error) -> bool:
    """Record a Codex ChatGPT-account 400 that rejects the current model for this account.

    Pool rotation runs first (recover_with_credential_pool benches (credential, model) and
    moves to the next entitled entry, #71970); this runs only once no pool entry is left for
    the model, so the (provider, model) pair is treated as dead for the session: the fallback
    walk skips it and restore_primary_runtime stops switching back — otherwise every turn
    re-fails on the primary, announces an unverified "Primary model restored", and oscillates
    forever (#106475).
    """
    if getattr(api_error, "status_code", None) != 400:
        return False
    from agent.error_classifier import CODEX_ACCOUNT_MODEL_ENTITLEMENT_MARKER
    haystack = str(getattr(api_error, "message", "") or api_error).lower()
    if CODEX_ACCOUNT_MODEL_ENTITLEMENT_MARKER not in haystack:
        return False
    provider = str(getattr(agent, "provider", "") or "").strip().lower()
    model = str(getattr(agent, "model", "") or "").strip()
    if not provider or not model:
        return False
    pool = getattr(agent, "_credential_pool", None)
    if pool is not None and pool.has_available(model=model):
        return False  # another pool entry is still eligible for this model; rotation owns it
    rejected = getattr(agent, "_entitlement_rejected_models", None)
    if rejected is None:
        rejected = agent._entitlement_rejected_models = set()
    if (provider, model) in rejected:
        return True
    rejected.add((provider, model))
    logger.warning(
        "Model entitlement rejection: this account is not entitled to %s via %s; "
        "treating it as unavailable for this session",
        model, provider,
    )
    agent._buffer_diagnostic_status(
        f"🚫 This account is not entitled to {model} via {provider}; it will be skipped "
        "until restart. Switch to an entitled model via /model or `hermes model`."
    )
    return True


def primary_still_benched(agent) -> bool:
    """True when a rebuilt agent would retry a benched primary (#167360): the agent was built on a
    resolution-time fallback (the gateway re-resolves the primary every turn), or an active fallback
    holds a primary cooldown or rejection that restore_primary_runtime enforces."""
    if getattr(agent, "_pre_agent_fallback", False) is True:
        return True
    rt = getattr(agent, "_primary_runtime", None)
    if getattr(agent, "_fallback_activated", False) is not True or not isinstance(rt, dict):
        return False
    if (getattr(agent, "_rate_limited_until", 0) or 0) > hermes_time.deadline_clock():
        return True
    provider, model = str(rt.get("provider") or "").strip().lower(), str(rt.get("model") or "").strip()
    from hermes_cli.chat_catalog import is_known_non_chat_model
    return bool(model) and (_is_entitlement_rejected(agent, provider, model) or is_known_non_chat_model(model))


def _is_entitlement_rejected(agent, provider: str, model: str) -> bool:
    """True when (provider, model) — as configured or normalized — was rejected as unentitled
    for this account (see _mark_entitlement_rejected_model)."""
    rejected = getattr(agent, "_entitlement_rejected_models", None) or ()
    if not rejected:
        return False
    if (provider, model) in rejected:
        return True
    from hermes_cli.model_normalize import normalize_model_for_provider
    return (provider, normalize_model_for_provider(model, provider)) in rejected


# ── Chain-exhausted / per-key pause breaker (rate-limit fix, stage 2) ────────────────────────
# The provider pauses every key on a route at once and says so in the 429 body
# ("cause: chain_exhausted" + "pausedKeyCount" + "retryAtMs"). That is a route-level outage for
# the window, so:
#   * classify it non-retryable (see error_classifier._status_429) so the retry ladder is not burned,
#   * record it per route and open a breaker capped at the provider reset (or 300 s / 120 s default),
#   * skip routes that are breaker-open in the fallback walk.
# Policy lives under ``rate_limit`` so rollout is gradual (see profiles/*/config.yaml).

_RATE_LIMIT_POLICY_DEFAULTS: dict[str, Any] = {
    "use_provider_retry_at_ms": False,
    "chain_exhausted_action": "fallback",  # "fallback" (default) | "wait" (hold the route, fail fast with the reset)
    "breaker_enforced": False,
    "breaker_threshold": 3,
    "breaker_window_seconds": 600.0,
    "breaker_max_cooldown_seconds": 300.0,
    "breaker_default_cooldown_seconds": 120.0,
}
_BREAKER_SETTINGS = ("enforced", "threshold", "window_seconds", "max_cooldown_seconds", "default_cooldown_seconds")


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "on")
    if isinstance(value, (int, float)):
        return bool(value)
    return default


def _as_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return parsed if math.isfinite(parsed) else default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _rate_limit_policy(agent: Any) -> dict[str, Any]:
    """Read the ``rate_limit`` block (flat + ``breaker`` sub-block) with safe defaults.

    Config read failures and malformed values fall back to the safe default: no provider-epoch-ms
    wait, immediate fallback, breaker logged but not enforced.
    """
    policy = dict(_RATE_LIMIT_POLICY_DEFAULTS)
    block: Any = {}
    try:
        from hermes_cli.config import load_config
        block = (load_config() or {}).get("rate_limit") or {}
    except Exception:
        block = {}
    if not isinstance(block, dict):
        block = {}
    for key in ("use_provider_retry_at_ms", "chain_exhausted_action"):
        if key in block:
            policy[key] = block[key]
    breaker = block.get("breaker")
    if not isinstance(breaker, dict):
        breaker = {}
    for key in _BREAKER_SETTINGS:
        if key in breaker:
            policy[f"breaker_{key}"] = breaker[key]
    policy["use_provider_retry_at_ms"] = _as_bool(policy["use_provider_retry_at_ms"], False)
    policy["chain_exhausted_action"] = str(policy["chain_exhausted_action"] or "fallback").strip().lower()
    if policy["chain_exhausted_action"] not in ("fallback", "wait"):
        policy["chain_exhausted_action"] = "fallback"
    policy["breaker_enforced"] = _as_bool(policy["breaker_enforced"], False)
    policy["breaker_threshold"] = max(1, _as_int(policy["breaker_threshold"], 3))
    policy["breaker_window_seconds"] = max(1.0, _as_float(policy["breaker_window_seconds"], 600.0))
    policy["breaker_max_cooldown_seconds"] = max(0.0, _as_float(policy["breaker_max_cooldown_seconds"], 300.0))
    policy["breaker_default_cooldown_seconds"] = max(0.0, _as_float(policy["breaker_default_cooldown_seconds"], 120.0))
    return policy


def route_key(provider: Any, model: Any, base_url: Any) -> tuple[str, str, str]:
    """Route identity: provider, model and endpoint. The provider is NOT the identity alone
    (two ``custom`` endpoints share a provider name)."""
    from hermes_cli.route_identity import normalize_route_base_url
    return (
        str(provider or "").strip().lower(),
        str(model or "").strip(),
        normalize_route_base_url(base_url or ""),
    )


_CHAIN_EXHAUSTED_BREAKER: dict[tuple[str, str, str], dict[str, Any]] = {}
_CHAIN_EXHAUSTED_BREAKER_LOCK = threading.Lock()
# Last chain-exhausted events, oldest-first, bounded: ops scripts and the pool medic read this
# instead of scraping logs for "pausedKeyCount".
_CHAIN_EXHAUSTED_EVENTS: "collections.deque[dict[str, Any]]" = collections.deque(maxlen=50)
_PAUSED_KEY_COUNT_ALERT_THRESHOLD = 8
_PAUSED_KEY_COUNT_ALERT_COOLDOWN_S = 300.0
_PAUSED_KEY_COUNT_ALERTS: "collections.deque[tuple[float, tuple[str, str, str]]]" = collections.deque(
    maxlen=100
)


def recent_chain_exhausted_events(limit: int = 20) -> list[dict[str, Any]]:
    """Newest-first copy of recorded chain-exhausted events (route, paused keys, reset)."""
    with _CHAIN_EXHAUSTED_BREAKER_LOCK:
        return [dict(event) for event in list(_CHAIN_EXHAUSTED_EVENTS)[-limit:][::-1]]


def _breaker_state_locked(route: tuple[str, str, str]) -> dict[str, Any]:
    """Per-route breaker record. Caller MUST hold ``_CHAIN_EXHAUSTED_BREAKER_LOCK``.

    (Takes no lock itself: ``record_chain_exhausted`` already holds it, and a non-reentrant
    Lock here would deadlock the first event.)
    """
    return _CHAIN_EXHAUSTED_BREAKER.setdefault(
        route, {"events": [], "open_until": 0.0, "last_reset_at": None, "paused_key_count": None}
    )


def record_chain_exhausted(
    agent: Any,
    reset_at: Any = None,
    *,
    route: tuple[str, str, str] | None = None,
    paused_key_count: Any = None,
) -> dict[str, Any]:
    """Record a chain_exhausted 429 and (re)open the route's breaker.

    Cooldown = min(provider reset delay, breaker_max_cooldown_seconds), else
    breaker_default_cooldown_seconds. A provider reset nearer than the default shortens the block,
    so a route that returns in 40 s is not held for two minutes.
    """
    policy = _rate_limit_policy(agent)
    key = route or route_key(
        getattr(agent, "provider", ""), getattr(agent, "model", ""), getattr(agent, "base_url", "")
    )
    now = time.time()
    paused = None
    if isinstance(paused_key_count, int) and not isinstance(paused_key_count, bool) and paused_key_count > 0:
        paused = paused_key_count
    delay = _provider_reset_delay(reset_at)
    cooldown = min(delay, policy["breaker_max_cooldown_seconds"]) if delay is not None else policy["breaker_default_cooldown_seconds"]
    with _CHAIN_EXHAUSTED_BREAKER_LOCK:
        state = _breaker_state_locked(key)
        window = policy["breaker_window_seconds"]
        state["events"] = [t for t in state["events"] if now - t <= window]
        state["events"].append(now)
        if paused is not None:
            state["paused_key_count"] = paused
        if reset_at is not None:
            state["last_reset_at"] = reset_at
        opened = len(state["events"]) >= policy["breaker_threshold"]
        if opened:
            # Open only at the threshold: earlier events are counted but must not hold the route.
            state["open_until"] = now + cooldown
            state["open_reason"] = "chain_exhausted"
        elif state["open_until"] <= now:
            state["open_until"] = 0.0
            state["open_reason"] = None
        payload = {
            "route": key,
            "tracked_at": round(now, 3),
            "events_in_window": len(state["events"]),
            "threshold": policy["breaker_threshold"],
            "cooldown_seconds": round(cooldown, 1),
            "open_until": round(state["open_until"], 3),
            "paused_key_count": paused,
            "reset_at": reset_at,
        }
        _CHAIN_EXHAUSTED_EVENTS.append(payload)
        if paused is not None and paused >= _PAUSED_KEY_COUNT_ALERT_THRESHOLD:
            last_alerted = _PAUSED_KEY_COUNT_ALERTS[-1] if _PAUSED_KEY_COUNT_ALERTS else (0.0, None)
            if now - last_alerted[0] >= _PAUSED_KEY_COUNT_ALERT_COOLDOWN_S:
                _PAUSED_KEY_COUNT_ALERTS.append((now, key))
                logger.warning(
                    "RATE LIMIT ALERT: %d keys paused on %s/%s (threshold %d); first key returns in ~%.0fs%s",
                    paused, key[0], key[1], _PAUSED_KEY_COUNT_ALERT_THRESHOLD,
                    cooldown if delay is not None else policy["breaker_default_cooldown_seconds"],
                    f"; breaker open until {state['open_until']:.0f}" if opened else "",
                )
                payload["alert"] = True
    if opened:
        logger.warning(
            "Chain-exhausted breaker OPEN for %s/%s (%d events in %.0f s, cooldown %.0fs, %s keys paused)",
            key[0], key[1], len(state["events"]), window, cooldown,
            f"{paused}" if paused is not None else "unknown",
        )
    else:
        logger.info(
            "Chain-exhausted event %d/%d for %s/%s (cooldown %.0fs until %.0f)",
            len(state["events"]), policy["breaker_threshold"], key[0], key[1], cooldown, state["open_until"],
        )
    return payload


def is_route_chain_exhausted(agent: Any, route: tuple[str, str, str] | None = None) -> bool:
    """True while the route's breaker is open (and only when enforcement is on).

    Auto-closes when the cooldown elapses, so an early provider recovery does not leave the route
    wrongly skipped for the rest of the session.
    """
    policy = _rate_limit_policy(agent)
    if not policy["breaker_enforced"]:
        return False
    key = route or route_key(
        getattr(agent, "provider", ""), getattr(agent, "model", ""), getattr(agent, "base_url", "")
    )
    with _CHAIN_EXHAUSTED_BREAKER_LOCK:
        state = _CHAIN_EXHAUSTED_BREAKER.get(key)
        if state is None:
            return False
        now = time.time()
        if state["open_until"] > now:
            return True
        # Auto-close once the cooldown elapses (drop the marker, keep the event window for
        # monitoring). open_until == 0.0 means "closed", not "expired", so it must not pop.
        if state["open_until"] > 0:
            _CHAIN_EXHAUSTED_BREAKER.pop(key, None)
        return False


def earliest_chain_exhausted_reset() -> float | None:
    """Earliest instant any route's breaker reopens (epoch), or None when nothing is open."""
    now = time.time()
    with _CHAIN_EXHAUSTED_BREAKER_LOCK:
        open_until = [s["open_until"] for s in _CHAIN_EXHAUSTED_BREAKER.values() if s["open_until"] > now]
    return min(open_until) if open_until else None


def clear_route_chain_exhausted(agent: Any, route: tuple[str, str, str] | None = None) -> bool:
    """Close the breaker for a route (call after a successful call on that route if one is added)."""
    key = route or route_key(
        getattr(agent, "provider", ""), getattr(agent, "model", ""), getattr(agent, "base_url", "")
    )
    with _CHAIN_EXHAUSTED_BREAKER_LOCK:
        return _CHAIN_EXHAUSTED_BREAKER.pop(key, None) is not None
