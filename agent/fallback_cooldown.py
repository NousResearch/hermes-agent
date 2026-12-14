"""Fallback timing and eager routing decisions, plus per-session model rejection markers."""
import logging
import math
import time
from typing import NamedTuple

import hermes_time

from agent.error_classifier import ClassifiedError, FailoverReason, names_quota_exhaustion
from agent.retry_utils import LIVE_RETRY_WAIT_CAP_S

logger = logging.getLogger(__name__)

_RATE_LIMIT_FAILOVER_REASONS = frozenset({FailoverReason.rate_limit, FailoverReason.billing, FailoverReason.upstream_rate_limit})
_TRANSPORT_FAILURE_REASONS = frozenset({FailoverReason.timeout, FailoverReason.overloaded})


class PrimaryRateLimitWait(NamedTuple):
    delay: float
    charge_retry: bool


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
        from hermes_cli.config_schema import FallbackSection

        threshold = FallbackSection.from_config(load_config()).min_switch_reset_seconds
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


def _primary_rate_limit_retry_delay(
    agent, api_error, classified: ClassifiedError, error_context, live_reset_at: float | None, *,
    retry_count: int, max_retries: int,
) -> float | None:
    """A short provider wait that may displace an eager switch, without extending the retry loop."""
    budget = getattr(agent, "_rate_limit_retry_before_fallback", 0)
    if not budget or classified.reason != FailoverReason.rate_limit or not classified.retryable:
        return None
    ceiling = min(max_retries, agent._api_max_retries)
    if retry_count >= ceiling:
        return None
    context = classified.error_context or {}
    if classified.status_code != 429 or context.get("statusless_structured") or context.get("quota_exhausted"):
        return None
    if getattr(agent, "_fallback_activated", False) or not _on_primary_route(agent):
        return None

    from agent.credential_pool_model_cooldowns import usage_allowance_spent

    delay = _provider_reset_delay(live_reset_at)
    if delay is None or delay > LIVE_RETRY_WAIT_CAP_S:
        return None

    if usage_allowance_spent(error_context) or names_quota_exhaustion(classified.message):
        return None
    headers = getattr(getattr(api_error, "response", None), "headers", None)
    if agent.provider == "nous":
        from agent.nous_rate_guard import is_genuine_nous_rate_limit, is_long_welcome_rate_limit
        from hermes_cli.anon_auth import is_anonymous_agent

        if is_genuine_nous_rate_limit(headers=headers, last_known_state=agent._rate_limit_state) or (
            is_long_welcome_rate_limit(context) and is_anonymous_agent(agent)
        ):
            return None
    return delay


def _has_locally_eligible_fallback(agent) -> bool:
    """Find an untried candidate not ruled out locally, without advancing the chain."""
    from agent.chat_completion_helpers import _fallback_entry_key, _should_skip_fallback_candidate

    unavailable = getattr(agent, "_unavailable_fallback_keys", None)
    for index in range(agent._fallback_index, len(agent._fallback_chain)):
        entry = agent._fallback_chain[index]
        key = _fallback_entry_key(entry)
        if not _should_skip_fallback_candidate(agent, entry, key, key[0], key[1], unavailable, preview=True):
            return True
    return False


def _candidate_pool_exhausted(agent, fb_provider: str, fb_model: str) -> bool:
    """True when all candidate credentials are benched past the retry loop's longest wait."""
    pool = getattr(agent, "_credential_pool", None)
    if pool is None or (getattr(pool, "provider", "") or "").strip().lower() != fb_provider:
        try:
            from agent.credential_pool import load_pool
            pool = load_pool(fb_provider)
        except Exception:
            return False
    if pool is None or not pool.has_credentials() or pool.has_available(model=fb_model):
        return False
    until = pool.next_available_at(model=fb_model)
    return until is None or until - time.time() > 600


def _eager_fallback_status(
    classified: ClassifiedError, is_upstream: bool, is_transport_failure: bool,
) -> str:
    """Status line announcing an eager fallback switch."""
    if is_upstream:
        upstream_name = (classified.error_context or {}).get("upstream_provider", "aggregator")
        return f"⚠️ Upstream {upstream_name} rate-limited — switching to fallback model..."
    if classified.reason == FailoverReason.billing:
        if classified.billing_unverified:
            return (
                "⚠️ Provider reported usage/credit exhaustion "
                "(unverified — may be a content-filter rejection) "
                "— switching to fallback provider..."
            )
        return "⚠️ Billing or credits exhausted — switching to fallback provider..."
    if is_transport_failure:
        return "⚠️ Provider unreachable — switching to fallback provider..."
    return "⚠️ Rate limited — switching to fallback provider..."


def try_eager_fallback(
    agent, api_error, classified: ClassifiedError, error_context, *,
    wrapped_output_cap_budget: int | None, retry_count: int, max_retries: int,
    rate_limit_retries_used: int, live_reset_at: float | None,
) -> tuple[bool, PrimaryRateLimitWait | None]:
    """Return an activated fallback or the provider wait before a primary retry."""
    is_rate_limited = classified.reason in _RATE_LIMIT_FAILOVER_REASONS
    is_transport_failure = classified.reason in _TRANSPORT_FAILURE_REASONS
    if not ((is_rate_limited and wrapped_output_cap_budget is None) or
            (is_transport_failure and retry_count >= 2)):
        return False, None
    context = classified.error_context or {}
    if context.get("usage_window") or context.get("hook_declines_fallback"):
        return False, None
    if agent._fallback_index >= len(agent._fallback_chain):
        return False, None

    from agent.conversation_loop import _ra
    is_upstream = classified.reason == FailoverReason.upstream_rate_limit
    # An upstream-aggregator throttle can't be healed by rotating the aggregator's key.
    if not is_upstream and _ra()._pool_may_recover_from_rate_limit(agent._credential_pool):
        return False, None
    reset_at = error_context.get("reset_at") if isinstance(error_context, dict) else None
    delay = _primary_rate_limit_retry_delay(
        agent, api_error, classified, error_context, live_reset_at,
        retry_count=retry_count, max_retries=max_retries,
    )
    if delay is not None:
        # The time-only veto still wins when the counted budget is spent.
        if switch_deferred_by_reset(agent, classified.reason, reset_at):
            return False, PrimaryRateLimitWait(delay, charge_retry=False)
        budget = min(agent._rate_limit_retry_before_fallback, agent._api_max_retries - 1, max_retries - 1)
        if rate_limit_retries_used < budget and _has_locally_eligible_fallback(agent):
            return False, PrimaryRateLimitWait(delay, charge_retry=True)
    agent._buffer_diagnostic_status(_eager_fallback_status(classified, is_upstream, is_transport_failure))
    return agent._try_activate_fallback(reason=classified.reason, reset_at=reset_at), None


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
