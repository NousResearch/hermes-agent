"""Normalize the provider error context a credential-pool row records on exhaustion."""

from __future__ import annotations

import time
from typing import Any, Iterable, Optional

from agent.credential_pool_timestamps import _parse_absolute_timestamp
from agent.redact import redact_sensitive_text
from agent.retry_utils import reset_delay_from_message

# Kinds of a cooldown, recorded beside it (``extra["cooldown_kind"]`` for a credential-wide bench,
# ``model_cooldown_kinds`` for a per-model one) so a reload keeps the timer the failure earned (#18697):
# the provider named when the limit resets ("window"), an allowance is spent with no time given
# ("quota": the long bench), or a throttle/overload that names nothing ("transient": a short backoff).
# "entitlement" (a plan lacks the model) is only ever per model.
COOLDOWN_KIND_WINDOW = "window"
COOLDOWN_KIND_QUOTA = "quota"
COOLDOWN_KIND_TRANSIENT = "transient"
COOLDOWN_KIND_ENTITLEMENT = "entitlement"
COOLDOWN_KINDS = frozenset({COOLDOWN_KIND_WINDOW, COOLDOWN_KIND_QUOTA, COOLDOWN_KIND_TRANSIENT, COOLDOWN_KIND_ENTITLEMENT})

# A transient throttle benches 30s, then 2 min, then 5 min for each repeat on the same key. OpenRouter's
# free-model throttles reset in ~3s (30s clears a burst without re-hitting it); users who patched the
# old hour locally settled on 2 min (a six-key Anthropic pool stopped draining) and 5 min, the cap.
TRANSIENT_BACKOFF_SECONDS = (30, 2 * 60, 5 * 60)
# A key quiet this long since its last transient bench starts the backoff over.
TRANSIENT_STREAK_RESET_SECONDS = 15 * 60

_FAILURE_REASON_BILLING = "billing"
_FAILURE_REASON_BILLING_UNVERIFIED = "billing_unverified"
_FAILURE_REASON_USAGE_WINDOW = "usage_window"
_THROTTLE_FAILURE_REASONS = frozenset({"rate_limit", "overloaded"})

# Shorter values are too likely to collide with ordinary words in the error text.
_MIN_KNOWN_SECRET_LEN = 8


def redact_error_text(text: str, known_secrets: Iterable[Optional[str]] = ()) -> str:
    """Mask *text* for persistence: the row's own secrets verbatim, then the pattern redactor.

    The pattern pass alone misses opaque keys (custom providers, random hex), so a provider echoing
    the rejected key back would still reach auth.json. force=True: a persistence boundary must not
    depend on security.redact_secrets.
    """
    secrets = {s.strip() for s in known_secrets if isinstance(s, str) and len(s.strip()) >= _MIN_KNOWN_SECRET_LEN}
    for secret in sorted(secrets, key=len, reverse=True):
        text = text.replace(secret, "***")
    return redact_sensitive_text(text, force=True)


def extract_allowance_scope_context(context: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Return validated allowance-scope classifier hints, or ``{}`` when absent/invalid.

    ``allowance_free_exempt`` is preserved only alongside a non-empty ``allowance_scope``.
    """
    if not isinstance(context, dict):
        return {}
    scope = context.get("allowance_scope")
    if not isinstance(scope, str) or not scope.strip():
        return {}
    out: dict[str, Any] = {"allowance_scope": scope.strip().lower()}
    if context.get("allowance_free_exempt") is True:
        out["allowance_free_exempt"] = True
    return out


def _normalize_error_context(
    error_context: Optional[dict[str, Any]], known_secrets: Iterable[Optional[str]] = ()
) -> dict[str, Any]:
    if not isinstance(error_context, dict):
        return {}
    known_secrets = tuple(known_secrets)
    normalized: dict[str, Any] = {}
    # Providers echo the rejected key back ("Invalid API key: sk-..."), and both fields land in
    # auth.json (last_error_reason / last_error_message), which the sanitizer keeps (#71994);
    # "reason" carries the whole message when a body's "error" is a bare string.
    for key in ("reason", "message"):
        value = error_context.get(key)
        if isinstance(value, str) and value.strip():
            normalized[key] = redact_error_text(value.strip(), known_secrets)
    if error_context.get("account_window_open"):
        normalized["account_window_open"] = True
    reset_at = (
        error_context.get("reset_at")
        or error_context.get("resets_at")
        or error_context.get("retry_until")
    )
    parsed_reset_at = _parse_absolute_timestamp(reset_at)
    message = error_context.get("message")
    if parsed_reset_at is None and isinstance(message, str):
        retry_delay_seconds = reset_delay_from_message(message)
        if retry_delay_seconds is not None:
            parsed_reset_at = time.time() + retry_delay_seconds
    if parsed_reset_at is not None:
        normalized["reset_at"] = parsed_reset_at
    normalized.update(extract_allowance_scope_context(error_context))
    return normalized


def bench_kind(
    status_code: Optional[int], normalized_error: dict[str, Any], failure_reason: Optional[str] = None,
) -> Optional[str]:
    """The cooldown kind a pool-benching failure earns, from its normalized context and the classifier's
    *failure_reason*; ``None`` for failures that are not rate limits (auth, 403s, 5xx): their TTL table
    stands. A Claude window the provider says is open is a throttle whatever else a header named (#131360).
    """
    if normalized_error.get("account_window_open"):
        return COOLDOWN_KIND_TRANSIENT
    if normalized_error.get("reset_at") is not None:
        return COOLDOWN_KIND_WINDOW
    if failure_reason == _FAILURE_REASON_BILLING_UNVERIFIED:
        return None  # an ambiguous body keeps its own short cooldown (#82154)
    if status_code == 402 or failure_reason in (_FAILURE_REASON_BILLING, _FAILURE_REASON_USAGE_WINDOW):
        return COOLDOWN_KIND_QUOTA
    if status_code != 429 and failure_reason not in _THROTTLE_FAILURE_REASONS:
        return None
    from agent.error_classifier import names_quota_exhaustion  # the classifier's wording, not a second table
    text = " ".join(str(normalized_error.get(k) or "") for k in ("reason", "message"))
    return COOLDOWN_KIND_QUOTA if names_quota_exhaustion(text) else COOLDOWN_KIND_TRANSIENT


def next_transient_strike(extra: dict[str, Any], now: float) -> int:
    """The 1-based repeat count of a transient bench on a key: one more than the last, unless the key
    has been quiet for ``TRANSIENT_STREAK_RESET_SECONDS``."""
    last_at, strikes = extra.get("transient_at"), extra.get("transient_strikes")
    if not isinstance(last_at, (int, float)) or not isinstance(strikes, int) or now - last_at > TRANSIENT_STREAK_RESET_SECONDS:
        return 1
    return strikes + 1


def transient_bench_seconds(strikes: Any) -> int:
    """Bench length of the *strikes*-th transient throttle in a row (a kindless count reads as the first)."""
    step = strikes if isinstance(strikes, int) and strikes > 0 else 1
    return TRANSIENT_BACKOFF_SECONDS[min(step, len(TRANSIENT_BACKOFF_SECONDS)) - 1]


def bench_fields(
    row_extra: dict[str, Any], status_code: Optional[int], normalized_error: dict[str, Any],
    failure_reason: Optional[str],
) -> tuple[Optional[str], Optional[float], dict[str, Any]]:
    """``(kind, reset_at, extra)`` for a bench (credential-wide, or one model's): the verdict and the kind
    ride in ``extra`` so the cooldown is sized by what actually failed (a billing 403 must not get the
    sole-credential transient cooldown, a throttle must not get the hour); absent either, a stale one is
    cleared. A transient bench counts its repeat on this key. A Claude window the provider says is open
    (#131360) keeps a reset some other header named only when it ends before the transient bench."""
    now = time.time()
    extra = dict(row_extra)
    kind = bench_kind(status_code, normalized_error, failure_reason)
    for key, value in (("failure_reason", failure_reason), ("cooldown_kind", kind)):
        if value:
            extra[key] = value
        else:
            extra.pop(key, None)
    reset_at = normalized_error.get("reset_at")
    if kind == COOLDOWN_KIND_TRANSIENT:
        extra["transient_strikes"] = next_transient_strike(row_extra, now)
        extra["transient_at"] = now
        if reset_at is not None and reset_at > now + transient_bench_seconds(extra["transient_strikes"]):
            reset_at = None
    return kind, reset_at, extra
