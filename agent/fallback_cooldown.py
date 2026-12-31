"""Primary rate-limit cooldown arming and per-session model rejection markers, shared by the
fallback walk (chat_completion_helpers) and restore_primary_runtime (agent_runtime_helpers)."""
import logging
import math
import time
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

# Least time between two questions to a provider plugin about its plan, per agent.
PLUGIN_QUOTA_CHECK_MIN_INTERVAL_SECONDS = 300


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


def is_rate_limit_cooldown_active(agent, now: float | None = None) -> bool:
    """True while the primary's armed cooldown has not reached its deadline. The one reader of
    ``_rate_limited_until`` as a decision; missing, ``None`` and ``0`` all mean no cooldown.
    ``now`` is a ``hermes_time.deadline_clock()`` reading."""
    current = hermes_time.deadline_clock() if now is None else now
    return (getattr(agent, "_rate_limited_until", 0) or 0) > current


def primary_still_benched(agent) -> bool:
    """True when a rebuilt agent would retry a benched primary (#167360): the agent was built on a
    resolution-time fallback (the gateway re-resolves the primary every turn), or an active fallback
    holds a primary cooldown or rejection that restore_primary_runtime enforces."""
    if getattr(agent, "_pre_agent_fallback", False) is True:
        return True
    rt = getattr(agent, "_primary_runtime", None)
    if getattr(agent, "_fallback_activated", False) is not True or not isinstance(rt, dict):
        return False
    if is_rate_limit_cooldown_active(agent):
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


def plugin_quota_reopened_early(agent, primary_provider, load_primary_pool) -> bool:
    """True when a provider plugin reports that its plan has room again before the declared reset.

    A plan limit arms ``_rate_limited_until`` until the reset the provider declared, which can be days
    out, but the plan can reopen sooner. Ask the plugin's own ``fetch_account_usage`` hook, at most once
    per interval per agent, and only when more than one interval of cooldown is left (a short rate limit
    just runs out). Fails closed: no hook, no answer, no account-wide window, or any window that is spent
    or unknown keeps the cooldown. That includes a window for one model, because its label cannot be
    matched reliably to the primary's model. Pooled logins are not covered: the pool holds its own
    cooldown, which this check does not lift.
    """
    now = hermes_time.deadline_clock()
    if getattr(agent, "_rate_limited_until", 0) - now <= PLUGIN_QUOTA_CHECK_MIN_INTERVAL_SECONDS:
        return False
    if now - getattr(agent, "_plugin_reopen_checked_at", float("-inf")) < PLUGIN_QUOTA_CHECK_MIN_INTERVAL_SECONDS:
        return False
    try:
        from providers import get_provider_profile
        from providers.base import ProviderProfile
        profile = get_provider_profile(primary_provider)
        if profile is None or type(profile).fetch_account_usage is ProviderProfile.fetch_account_usage:
            return False
        agent._plugin_reopen_checked_at = now
        pool = load_primary_pool()
        if pool is not None and pool.has_credentials():
            return False
        from agent.account_usage import fetch_account_usage
        snapshot = fetch_account_usage(primary_provider)
        if snapshot is None or snapshot.unavailable_reason:
            return False
        windows = tuple(snapshot.windows)
        return any(w.scope == "account" for w in windows) and all(
            w.used_percent is not None and 0 <= w.used_percent < 100 for w in windows
        )
    except Exception:
        logger.debug("Early plan-reset check failed; keeping the cooldown", exc_info=True)
        return False
