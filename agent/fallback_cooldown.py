"""Primary rate-limit cooldown arming, holds on failed fallbacks and per-session model rejection markers, shared by the
fallback walk (chat_completion_helpers) and restore_primary_runtime (agent_runtime_helpers)."""
import logging
import math
import threading
import time
from collections.abc import Iterator

import hermes_time

from agent.error_classifier import _FREE_TIER_REFUSAL_PATTERNS, TRANSIENT_REASONS, FailoverReason

logger = logging.getLogger(__name__)

_RATE_LIMIT_FAILOVER_REASONS = frozenset({FailoverReason.rate_limit, FailoverReason.billing, FailoverReason.upstream_rate_limit})

# Fallback chain exhausted on a non-rate-limit failure (#24996): arm a short
# cooldown so the NEXT turn's restore_primary_runtime stays gated instead of
# resetting _fallback_index=0 and re-marshaling the whole context across every
# provider again (memory/swap exhaustion on constrained hosts). Rate-limit /
# billing reasons keep their own longer cooldown.
_FALLBACK_EXHAUSTED_COOLDOWN_S = 5.0

# Seconds a fallback that failed waits behind the others (#176659); a rate limit or billing wall that states
# its reset waits for that instead, up to _FALLBACK_HOLD_MAX_S. Reasons about the request, not the route, hold nothing.
_FALLBACK_HOLD_MAX_S = 3600.0
_FALLBACK_HOLD_S = {
    **dict.fromkeys((FailoverReason.overloaded, FailoverReason.server_error, FailoverReason.timeout,
                     FailoverReason.upstream_blocked), 300.0),
    **dict.fromkeys((FailoverReason.rate_limit, FailoverReason.upstream_rate_limit), 600.0),
    # Needs the user (a top-up, a new login), which no config edit announces: look again every hour.
    **dict.fromkeys((FailoverReason.billing, FailoverReason.auth, FailoverReason.auth_permanent, FailoverReason.model_not_found,
                     FailoverReason.region_blocked, FailoverReason.ssl_cert_verification), _FALLBACK_HOLD_MAX_S),
    FailoverReason.model_entitlement: math.inf,
}
# Per chat, not per agent: messaging and the API server build a new agent for the next message (oldest chat dropped first).
_CHAT_HOLDS: dict[str, dict[tuple[str, ...], tuple[float, dict]]] = {}
_CHAT_HOLDS_MAX = 512
_CHAT_HOLDS_LOCK = threading.Lock()
# A billing refusal in these words is about the plan, not the balance: no window reopens it.
_PLAN_REFUSAL_PATTERNS = (
    *_FREE_TIER_REFUSAL_PATTERNS, "plan does not include", "requires a subscription", "upgrade for access", "account is deactivated")


def _hold_key(entry: dict) -> tuple[str, ...]:
    """The whole route: two endpoints, or two keys, of one provider and model fail separately."""
    from agent.chat_completion_helpers import _fallback_entry_key
    return (*_fallback_entry_key(entry), str(entry.get("key_env") or entry.get("api_key_env") or entry.get("api_key") or ""))


def _chat_holds(agent, create: bool = False) -> dict[tuple[str, ...], tuple[float, dict]] | None:
    """The chat's holds: route -> (deadline, the entry as it was). An edited entry is no longer held."""
    session_id = getattr(agent, "session_id", None)
    if not isinstance(session_id, str) or not session_id:
        return None
    with _CHAT_HOLDS_LOCK:
        if create and session_id not in _CHAT_HOLDS:
            while len(_CHAT_HOLDS) >= _CHAT_HOLDS_MAX:
                del _CHAT_HOLDS[next(iter(_CHAT_HOLDS))]
            _CHAT_HOLDS[session_id] = {}
        return _CHAT_HOLDS.get(session_id)


def _active_fallback_entry(agent) -> dict | None:
    """The chain entry the agent runs on, None on the primary or a model the user picked."""
    entry = getattr(agent, "_explicit_route_entry", None)
    return entry if getattr(agent, "_fallback_activated", False) is True and isinstance(entry, dict) else None


def hold_failed_fallback(agent, reason: FailoverReason | None, reset_at=None) -> None:
    """Remember that the active fallback just failed, so the next walks try the others first."""
    entry = _active_fallback_entry(agent)
    if entry is None or reason is None or reason not in _FALLBACK_HOLD_S:
        return
    seconds = _FALLBACK_HOLD_S[reason]
    delay = _provider_reset_delay(reset_at) if reason in _RATE_LIMIT_FAILOVER_REASONS else None
    if delay is not None:
        seconds = min(delay, _FALLBACK_HOLD_MAX_S)
    elif reason is FailoverReason.billing:
        stashed_reason, words = getattr(agent, "_fallback_trigger", None) or (None, "")
        if stashed_reason is reason and any(p in words.lower() for p in _PLAN_REFUSAL_PATTERNS):
            seconds = math.inf
    if (holds := _chat_holds(agent, create=True)) is not None:
        holds[_hold_key(entry)] = (hermes_time.deadline_clock() + seconds, dict(entry))
    logger.info("Fallback %s/%s failed (%s): tried after the others %s", entry.get("provider"), entry.get("model"), reason.value,
                "until its config entry changes" if seconds == math.inf else f"for {seconds:.0f} s")


def release_answering_fallback(agent) -> None:
    """The active fallback answered: it takes its configured place again."""
    holds = _chat_holds(agent)
    if holds and (entry := _active_fallback_entry(agent)) is not None:
        holds.pop(_hold_key(entry), None)


def forget_fallback_holds(agent) -> None:
    """The user edited the chain: every entry gets its try again."""
    if holds := _chat_holds(agent):
        holds.clear()


def _is_on_hold(agent, entry: dict) -> bool:
    until, held = (_chat_holds(agent) or {}).get(_hold_key(entry), (0.0, None))
    return until > hermes_time.deadline_clock() and held == entry


def has_passed_over_fallback(agent) -> bool:
    """True while this turn skipped an entry on hold and has not come back to it."""
    passed = getattr(agent, "_fallback_passed_over", None)
    return isinstance(passed, list) and bool(passed)


def fallback_candidates(agent, reason: FailoverReason | None, last_resort: bool = False) -> Iterator[dict]:
    """The chain entries to try next. One on hold is passed over while a later one is not; it still gets its try before
    the turn fails: when none of those takes the turn, or when the last of them fails. A transient failure there keeps
    the turn on it for the recovery ladder first, as for any last fallback; ``last_resort`` says the ladder is spent."""
    chain = agent._fallback_chain
    if agent._fallback_index == 0 or getattr(agent, "_fallback_passed_over", None) is None:
        agent._fallback_passed_over = []
    passed, passing = agent._fallback_passed_over, False
    while agent._fallback_index < len(chain):
        entry = chain[agent._fallback_index]
        agent._fallback_index += 1
        if _is_on_hold(agent, entry) and not all(_is_on_hold(agent, later) for later in chain[agent._fallback_index:]):
            passed.append(entry)
            passing = True
        else:
            yield entry
    if passing or last_resort or reason not in TRANSIENT_REASONS:
        while passed:
            yield passed.pop(0)


def reopen_walk_behind_active_fallback(agent) -> None:
    """Turn start with the primary still benched: the turn begins on the active fallback, so the entries before it in
    the chain get their try if it fails, or the chat stays on it until the primary returns."""
    entry = _active_fallback_entry(agent)
    if entry is not None:
        agent._fallback_passed_over = [
            fb for fb in agent._fallback_chain[:agent._fallback_index] if _hold_key(fb) != _hold_key(entry)]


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
