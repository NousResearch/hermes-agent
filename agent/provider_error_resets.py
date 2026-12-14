"""Legacy error-context resets and binding reset hints for bounded live retries."""

from __future__ import annotations

import re
import time
from typing import Any, Optional

from agent.credential_pool_model_cooldowns import record_plan_window
from agent.credential_pool_timestamps import _parse_absolute_timestamp
from agent.retry_utils import parse_retry_after_seconds


# OpenAI-style relative windows: "6m0s", "1.5s", "20ms", "1h2m3s" (also a bare number of seconds).
_DURATION_COMPONENT_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
# Lowest-priority reset sources, after Retry-After and x-ratelimit-reset: OpenAI's per-bucket
# durations and Anthropic's per-bucket ISO-8601 timestamps. Plain OpenAI/Anthropic 429s often
# carry only these, and without them the retry status never names the reset window.
_VENDOR_RESET_HEADERS = (
    ("x-ratelimit-reset-requests", "x-ratelimit-remaining-requests"),
    ("x-ratelimit-reset-tokens", "x-ratelimit-remaining-tokens"),
    ("anthropic-ratelimit-requests-reset", "anthropic-ratelimit-requests-remaining"),
    ("anthropic-ratelimit-tokens-reset", "anthropic-ratelimit-tokens-remaining"),
)
# Anthropic's unified headers describe the account-level 5h/7d windows and whether they are
# actually blocking the account. They rank below every other reset source, and only the
# unified-status carries their meaning: the resets of an "allowed" window are not binding.
_UNIFIED_STATUS_HEADER = "anthropic-ratelimit-unified-status"
_UNIFIED_RESET_HEADERS = ("anthropic-ratelimit-unified-5h-reset", "anthropic-ratelimit-unified-7d-reset")


def _unified_status(headers: Any) -> str:
    status = headers.get(_UNIFIED_STATUS_HEADER)
    return status.strip().lower() if isinstance(status, str) else ""


def _duration_string_seconds(text: str) -> Optional[float]:
    raw = text.strip().lower()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    parts = _DURATION_COMPONENT_RE.findall(raw)
    if not parts or "".join(n + u for n, u in parts) != raw:
        return None
    return sum(float(n) * _DURATION_UNIT_SECONDS[u] for n, u in parts)


def _header_reset_seconds(value: str) -> Optional[float]:
    """Seconds until a vendor reset header's instant, or None when absent/past/unparseable."""
    seconds = _duration_string_seconds(value)
    if seconds is None:
        absolute = _parse_absolute_timestamp(value)
        seconds = None if absolute is None else absolute - time.time()
    return seconds if seconds is not None and seconds > 0 else None



def _names_token_limit(payload: dict | None) -> bool:
    """Use the provider's limiting dimension, not an estimate of the request's token count."""
    if payload is None:
        return False
    kind = payload.get("type")
    if kind in ("tokens", "requests"):
        return kind == "tokens"
    message = payload.get("message")
    return isinstance(message, str) and re.search(r"\bon tokens per min(?:ute)?\b", message, re.IGNORECASE) is not None


def _bucket_can_be_blocking(remaining: Any) -> bool:
    """An empty bucket or one without a usable remaining count may be blocking."""
    try:
        return not (float(remaining) > 0)
    except (TypeError, ValueError):
        return True


def _set_vendor_reset(
    context: dict[str, Any], headers: Any, latest: float | None, *, token_limited: bool,
) -> float | None:
    for name, remaining in _VENDOR_RESET_HEADERS:
        legacy_needs_reset = "reset_at" not in context
        if not legacy_needs_reset and latest is None:
            break
        value = headers.get(name)
        if not isinstance(value, str) or (seconds := _header_reset_seconds(value)) is None:
            continue
        epoch = time.time() + seconds
        if legacy_needs_reset:
            context["reset_at"] = epoch
        # One request can cost more than the tokens left in a nonempty bucket.
        if latest is not None and (_bucket_can_be_blocking(headers.get(remaining)) or (token_limited and "tokens" in name)):
            latest = max(latest, epoch)
    return latest


def _set_unified_reset(
    context: dict[str, Any], headers: Any, latest: float | None,
) -> float | None:
    """Unified windows are binding only when rejected; legacy uses the earliest future one."""
    status = _unified_status(headers)
    if status == "allowed":
        # The pool still needs this fact when a more specific reset won.
        context["account_window_open"] = True
    legacy_needs_reset = "reset_at" not in context
    if status not in ("blocked", "rejected") or (not legacy_needs_reset and latest is None):
        return latest
    now = time.time()
    earliest = None
    for name in _UNIFIED_RESET_HEADERS:
        reset = _parse_absolute_timestamp(headers.get(name))
        if reset is not None and reset > now:
            earliest = min(earliest, reset) if earliest is not None else reset
            if latest is not None:
                latest = max(latest, reset)
    if legacy_needs_reset and earliest is not None:
        context["reset_at"] = earliest
    return latest


def apply_provider_resets(
    context: dict[str, Any], headers: Any, payload: dict | None, body: Any, *,
    collect_live_retry: bool,
) -> float | None:
    """Keep the legacy first-wins reset and optionally collect the latest binding epoch."""
    latest = max(0.0, _parse_absolute_timestamp(context.get("reset_at")) or 0.0) if collect_live_retry else None
    for value in (
        headers,
        payload.get("retry_after") if payload is not None else None,
        body.get("retry_after") if isinstance(body, dict) and body is not payload else None,
    ):
        if "reset_at" in context and latest is None:
            break
        if (seconds := parse_retry_after_seconds(value)) is not None:
            epoch = time.time() + seconds
            context.setdefault("reset_at", epoch)
            if latest is not None:
                latest = max(latest, epoch)
    if not headers:
        return latest

    header_reset = headers.get("x-ratelimit-reset")
    if header_reset:
        context.setdefault("reset_at", header_reset)
    record_plan_window(context, headers)
    if latest is not None:
        latest = max(latest, _parse_absolute_timestamp(header_reset or headers.get("X-RateLimit-Reset")) or 0.0)
        if _unified_status(headers) in ("blocked", "rejected"):
            latest = max(latest, _parse_absolute_timestamp(headers.get("anthropic-ratelimit-unified-reset")) or 0.0)
    latest = _set_vendor_reset(context, headers, latest, token_limited=collect_live_retry and _names_token_limit(payload))
    return _set_unified_reset(context, headers, latest)


def metadata_header(payload: dict[str, Any], name: str) -> Any:
    """A header an aggregator copied into ``error.metadata.headers``, matched case-insensitively."""
    headers = (payload.get("metadata") or {}).get("headers") if isinstance(payload.get("metadata"), dict) else None
    if not isinstance(headers, dict):
        return None
    return next((value for key, value in headers.items() if str(key).lower() == name), None)
