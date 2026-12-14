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


def _fallback_chain_exhausted(agent, reason: FailoverReason | None) -> bool:
    """Chain exhausted (always False). A non-empty chain walked on a non-rate-limit failure arms a
    short cooldown so next turn's restore_primary_runtime stays gated instead of replaying the whole
    context across every provider again."""
    if agent._fallback_chain and reason not in _RATE_LIMIT_FAILOVER_REASONS:
        agent._rate_limited_until = max(
            getattr(agent, "_rate_limited_until", 0) or 0, hermes_time.deadline_clock() + _FALLBACK_EXHAUSTED_COOLDOWN_S)
    return False


def _valid_future_reset_at(raw, now: float | None = None) -> float | None:
    """Parse *raw* as a finite future Unix epoch (seconds), else None."""
    from agent.credential_pool import _parse_absolute_timestamp

    if isinstance(raw, bool):
        return None
    parsed = _parse_absolute_timestamp(raw)
    now = time.time() if now is None else now
    if parsed is not None and math.isfinite(parsed) and parsed > now:
        return parsed
    return None


def _classified_declines_reset_at(classified) -> bool:
    """True when a provider hook explicitly sets ``reset_at: None`` to suppress generic
    HTTP ``Retry-After`` or text-scraped reset timestamps (e.g. a monthly allowance 429
    carrying a short retry-after header unrelated to the real reset window)."""
    cls_ctx = getattr(classified, "error_context", None)
    return isinstance(cls_ctx, dict) and "reset_at" in cls_ctx and cls_ctx["reset_at"] is None


def classified_reset_at(classified) -> float | None:
    """Parse a valid future ``classified.error_context["reset_at"]`` (both hooked and built-in
    verdicts such as ``_status_429`` for ``exhausted_copy``), returning None when absent,
    explicitly suppressed, invalid, non-finite, or already elapsed."""
    if _classified_declines_reset_at(classified):
        return None
    cls_ctx = getattr(classified, "error_context", None)
    raw = cls_ctx.get("reset_at") if isinstance(cls_ctx, dict) else None
    return _valid_future_reset_at(raw)


def fallback_reset_at(error_context, classified) -> float | None:
    """Resolve a valid future ``reset_at`` Unix epoch (seconds) for fallback cooldowns
    and limit-reset surfaces.

    When a provider hook explicitly supplies ``classified.error_context["reset_at"]``
    (``hook_sets_reset_at=True``), its value takes precedence over generic exception-extracted
    ``error_context["reset_at"]`` (with explicit ``None`` suppressing fallback entirely).
    Built-in verdicts without ``hook_sets_reset_at`` defer exclusively to ``error_context["reset_at"]``
    so generic extraction precedence and error-extraction isolation stay unchanged.
    """
    if _classified_declines_reset_at(classified):
        return None
    cls_ctx = getattr(classified, "error_context", None)
    err_raw = error_context.get("reset_at") if isinstance(error_context, dict) else None
    now = time.time()
    if isinstance(cls_ctx, dict) and cls_ctx.get("hook_sets_reset_at"):
        if (hook_parsed := _valid_future_reset_at(cls_ctx.get("reset_at"), now)) is not None:
            return hook_parsed
    return _valid_future_reset_at(err_raw, now)


def resolve_limit_reset_epoch(error_context, classified=None) -> float | None:
    """Resolve limit-reset epoch seconds for UI/chat notices, honoring an authoritative hook
    reset or explicit ``reset_at: None`` suppression and falling back to ``error_context["reset_at"]``."""
    from agent.credential_pool import _parse_absolute_timestamp

    if _classified_declines_reset_at(classified):
        return None
    if (resolved := fallback_reset_at(error_context, classified)) is not None:
        return resolved
    raw = error_context.get("reset_at") if isinstance(error_context, dict) else None
    if isinstance(raw, bool):
        return None
    parsed = _parse_absolute_timestamp(raw)
    return parsed if parsed is not None and math.isfinite(parsed) else None


def merge_classified_reset_context(error_context, classified):
    """Apply an authoritative provider hook's ``classified.error_context["reset_at"]`` to a
    credential-pool error context: explicit ``reset_at: None`` strips raw reset fields and
    stamps ``suppress_reset_at=True`` so pool normalization does not re-scrape reset delays
    from message text; a valid future hook reset replaces raw reset fields. Built-in verdicts
    pass ``error_context`` through unchanged."""
    if _classified_declines_reset_at(classified):
        base = (
            {k: v for k, v in error_context.items() if k not in ("reset_at", "resets_at", "retry_until")}
            if isinstance(error_context, dict) else {}
        )
        return {**base, "suppress_reset_at": True}
    cls_ctx = getattr(classified, "error_context", None)
    if isinstance(cls_ctx, dict) and cls_ctx.get("hook_sets_reset_at"):
        if (hook_reset := _valid_future_reset_at(cls_ctx.get("reset_at"))) is not None:
            base = (
                {k: v for k, v in error_context.items() if k not in ("resets_at", "retry_until")}
                if isinstance(error_context, dict) else {}
            )
            return {**base, "reset_at": hook_reset}
    return error_context


def _provider_reset_delay(reset_at) -> float | None:
    """Seconds until the provider-declared reset, or None when missing/invalid/expired."""
    from agent.credential_pool import _parse_absolute_timestamp
    parsed = _parse_absolute_timestamp(reset_at)
    delay = parsed - time.time() if parsed is not None else None
    if delay is not None and math.isfinite(delay) and delay > 0:
        return delay
    return None


def switch_deferred_by_reset(
    agent, reason: FailoverReason | None, reset_at, *, retryable: bool = True,
) -> bool:
    """Opt-in ``fallback.min_switch_reset_seconds`` (default 0 = off, #117484): when the primary's
    rate limit reopens sooner than N seconds, switching model mid-task costs more than waiting, so
    the fallback walk is skipped and the retry loop's own backoff rides out the window. Only for
    retryable rate-limit failovers leaving the primary with a valid future ``reset_at``."""
    if not retryable or reason not in _RATE_LIMIT_FAILOVER_REASONS or getattr(agent, "_fallback_activated", False):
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
