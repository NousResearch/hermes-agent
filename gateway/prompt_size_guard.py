"""Pre-flight prompt-size guard for inbound gateway API requests.

Opt-in guard for OpenAI-compatible gateway API endpoints (``/v1/chat/completions``,
``/v1/responses``, ``/v1/runs``). When ``gateway.max_prompt_tokens`` is set to a positive
integer, an inbound request whose composed prompt exceeds that limit is rejected with a
structured HTTP 413 response (``error.code == "prompt_too_large"``) BEFORE provider
dispatch, so no upstream API call is made and the caller can chunk the prompt.

The guard defaults to ``0`` (disabled). When disabled, no token estimation runs and every
request proceeds untouched.

Token counting reuses existing accounting sources rather than adding a second tokenizer:

- ``exact``: a provider-reported prompt-token count carried on the request itself
  (``usage.prompt_tokens``, ``prompt_tokens``, or ``exact_prompt_tokens``). Inbound HTTP
  requests rarely carry one pre-dispatch, so this mainly serves internal callers.
- ``estimate``: ``agent.model_metadata.estimate_messages_tokens_rough``, the pre-flight
  estimator already used by context compression. The result is tagged with its source so
  callers never confuse an estimate with a provider count.

The check is exposed as a pure function ``check_prompt_size(request, limit)``.
``guard_inbound_request`` resolves ``gateway.max_prompt_tokens`` and fails open: if the
guard cannot evaluate, it logs a warning and returns ``None`` so the request proceeds.
The boundary is strict ``>``: a prompt at exactly ``limit`` tokens is allowed.

Every rejection emits one single-line JSON warning log (``event=prompt_size_rejection``)
with allowlisted fields only (never prompt content) and increments the in-process
``gateway_prompt_rejections_total`` counter labeled by caller and model.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from typing import Any, Optional

logger = logging.getLogger(__name__)

# 0 disables the guard (opt-in default). Set gateway.max_prompt_tokens to a positive integer
# to enforce a pre-flight limit.
DEFAULT_MAX_PROMPT_TOKENS = 0

REJECTION_METRIC_NAME = "gateway_prompt_rejections_total"

_rejection_counts: dict[tuple[str, str], int] = {}
_rejection_counts_lock = threading.Lock()


def _utc_timestamp() -> str:
    """ISO-8601 UTC timestamp with millisecond precision."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def caller_identity(audit: Optional[dict[str, Any]]) -> str:
    """Derive a caller label from ``_request_audit_context`` metadata."""
    if not audit:
        return "unknown"
    for key in ("peer_principal", "remote", "peer_ip", "forwarded_for", "real_ip"):
        value = audit.get(key)
        if value:
            return str(value)
    return "unknown"


def rejection_context(
    audit: Optional[dict[str, Any]],
    *,
    request_id: Any = "",
    model: Any = "",
    profile: Any = "",
) -> dict[str, str]:
    """Build allowlisted metadata attached to a rejection log event (ids and labels only)."""
    audit = audit or {}
    return {
        "request_id": str(request_id or ""),
        "caller": caller_identity(audit),
        "model": str(model or "") or "unknown",
        "profile": str(profile or ""),
        "user_agent": str(audit.get("user_agent", "") or ""),
    }


def record_rejection(
    *,
    route: str = "",
    prompt_tokens: int = 0,
    limit: int = 0,
    source: str = "",
    context: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Emit one structured rejection log record and increment the rejection counter.

    Only allowlisted fields are logged so prompt content cannot reach the log line even if
    a caller passes unexpected keys in ``context``. Never raises.
    """
    try:
        prompt_tokens_n, limit_n = int(prompt_tokens), int(limit)
    except (TypeError, ValueError):
        prompt_tokens_n, limit_n = 0, 0
    payload: dict[str, Any] = {
        "event": "prompt_size_rejection",
        "timestamp": _utc_timestamp(),
        "route": route or "?",
        "prompt_tokens": prompt_tokens_n,
        "limit": limit_n,
        "excess_tokens": max(0, prompt_tokens_n - limit_n),
        "token_source": source,
    }
    ctx = context or {}
    caller = str(ctx.get("caller") or "unknown")
    model = str(ctx.get("model") or "unknown")
    payload["caller"] = caller
    payload["model"] = model
    payload["request_id"] = str(ctx.get("request_id") or "")
    for key in ("profile", "user_agent"):
        if ctx.get(key):
            payload[key] = str(ctx[key])
    try:
        logger.warning(json.dumps(payload, separators=(",", ":"), sort_keys=True))
    except Exception:
        pass
    try:
        with _rejection_counts_lock:
            _rejection_counts[(caller, model)] = _rejection_counts.get((caller, model), 0) + 1
    except Exception:
        pass
    return payload


def rejection_metric_snapshot() -> list[dict[str, Any]]:
    """Return ``gateway_prompt_rejections_total`` rows sorted by descending count."""
    with _rejection_counts_lock:
        items = list(_rejection_counts.items())
    rows = [
        {"caller": caller, "model": model, "count": count}
        for (caller, model), count in items
    ]
    rows.sort(key=lambda row: (-row["count"], row["caller"], row["model"]))
    return rows


def reset_rejection_metrics() -> None:
    """Clear in-process rejection counters (intended for tests)."""
    with _rejection_counts_lock:
        _rejection_counts.clear()


def format_rejection_metrics_prometheus() -> str:
    """Render ``gateway_prompt_rejections_total`` in Prometheus text exposition format."""
    def _esc(value: str) -> str:
        return value.replace("\\", "\\\\").replace('"', '\\"')

    lines = [
        f"# HELP {REJECTION_METRIC_NAME} Inbound requests rejected by the prompt-size guard.",
        f"# TYPE {REJECTION_METRIC_NAME} counter",
    ]
    for row in rejection_metric_snapshot():
        lines.append(
            f'{REJECTION_METRIC_NAME}{{caller="{_esc(row["caller"])}",'
            f' model="{_esc(row["model"])}"}} {row["count"]}'
        )
    return "\n".join(lines) + "\n"


def normalize_max_prompt_tokens(value: Any) -> int:
    """Validate a configured prompt-size limit.

    ``None`` or empty string returns ``DEFAULT_MAX_PROMPT_TOKENS`` (``0``, disabled).
    ``0`` explicitly disables the guard. Positive integers set the token threshold.
    Booleans, floats, negative integers, and non-numeric strings raise ``ValueError``.
    """
    if value is None:
        return DEFAULT_MAX_PROMPT_TOKENS
    if isinstance(value, bool):
        raise ValueError(
            f"max_prompt_tokens must be a non-negative integer of tokens, not a boolean ({value!r})."
        )
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return DEFAULT_MAX_PROMPT_TOKENS
        if not text.lstrip("+-").isdigit():
            raise ValueError(
                f"max_prompt_tokens must be a non-negative integer of tokens (0 disables), not {value!r}."
            )
        value = int(text)
    if isinstance(value, float):
        raise ValueError(
            f"max_prompt_tokens must be a non-negative integer of tokens (0 disables), not {value!r}."
        )
    if not isinstance(value, int):
        raise ValueError(
            f"max_prompt_tokens must be a non-negative integer of tokens (0 disables), not {value!r}."
        )
    if value < 0:
        raise ValueError(
            f"max_prompt_tokens must be a non-negative integer of tokens (0 disables), not {value!r}."
        )
    return value


def resolve_max_prompt_tokens(config: Optional[dict[str, Any]] = None) -> int:
    """Read ``gateway.max_prompt_tokens`` (default ``0``, disabled).

    Never raises: an unreadable or invalid value logs a warning and falls back to ``0``
    so a bad config value does not accidentally reject legitimate requests.
    """
    if config is None:
        try:
            from hermes_cli.config import load_config

            config = load_config()
        except Exception as exc:
            logger.warning(
                "prompt-size-guard: config unreadable (%s); disabling guard (default %d)",
                exc,
                DEFAULT_MAX_PROMPT_TOKENS,
            )
            return DEFAULT_MAX_PROMPT_TOKENS
    raw: Any = None
    try:
        from hermes_cli.config import cfg_get

        raw = cfg_get(config, "gateway", "max_prompt_tokens")
        return normalize_max_prompt_tokens(raw)
    except Exception as exc:
        logger.warning(
            "prompt-size-guard: invalid gateway.max_prompt_tokens %r; disabling guard (default %d) (%s)",
            raw,
            DEFAULT_MAX_PROMPT_TOKENS,
            exc,
        )
        return DEFAULT_MAX_PROMPT_TOKENS


def _request_get(request: Any, key: str, default: Any = None) -> Any:
    if isinstance(request, dict):
        return request.get(key, default)
    return getattr(request, key, default)


def _exact_prompt_tokens(request: Any) -> Optional[int]:
    """Return a provider-reported positive prompt-token count if present on the request."""
    candidates: list[Any] = []
    usage = _request_get(request, "usage")
    if isinstance(usage, dict):
        candidates.append(usage.get("prompt_tokens"))
    for key in ("prompt_tokens", "exact_prompt_tokens"):
        candidates.append(_request_get(request, key))
    for value in candidates:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        if value > 0:
            return int(value)
    return None


def _compose_messages(request: Any) -> list[Any]:
    """Compose optional ``system`` text ahead of ``messages``."""
    messages = _request_get(request, "messages")
    composed = list(messages) if isinstance(messages, (list, tuple)) else []
    system = _request_get(request, "system")
    if isinstance(system, str) and system.strip():
        composed.insert(0, {"role": "system", "content": system})
    return composed


def estimate_request_tokens(request: Any) -> int:
    """Estimate request prompt tokens using ``agent.model_metadata.estimate_messages_tokens_rough``."""
    from agent.model_metadata import estimate_messages_tokens_rough

    return estimate_messages_tokens_rough(_compose_messages(request))


def check_prompt_size(request: Any, limit: Any) -> dict[str, Any]:
    """Pure pre-flight check returning ``{allowed, prompt_tokens, limit, source}``.

    When ``limit`` normalizes to ``0``, the guard is disabled and returns immediately with
    ``source="disabled"`` without running the estimator. Otherwise ``source`` is ``"exact"``
    when the request carries a provider-reported count or ``"estimate"`` when computed by
    the rough estimator. Boundary is strict ``>``: ``prompt_tokens == limit`` is allowed.
    """
    limit_n = normalize_max_prompt_tokens(limit)
    if limit_n == 0:
        return {
            "allowed": True,
            "prompt_tokens": 0,
            "limit": 0,
            "source": "disabled",
        }
    exact = _exact_prompt_tokens(request)
    if exact is not None:
        prompt_tokens, source = exact, "exact"
    else:
        prompt_tokens, source = estimate_request_tokens(request), "estimate"
    return {
        "allowed": prompt_tokens <= limit_n,
        "prompt_tokens": prompt_tokens,
        "limit": limit_n,
        "source": source,
    }


def guard_inbound_request(
    request: Any,
    *,
    limit: Optional[int] = None,
    route: str = "",
    context: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Run the prompt-size guard for one inbound request.

    Resolves ``gateway.max_prompt_tokens`` when ``limit`` is not supplied. When disabled
    (limit ``0``), returns immediately without running token estimation or emitting logs.
    On rejection, records one structured JSON log event and increments the counter once.
    Fails open (logs warning and returns ``None``) on any internal error.
    """
    try:
        effective_limit = resolve_max_prompt_tokens() if limit is None else limit
        result = check_prompt_size(request, effective_limit)
    except Exception as exc:
        logger.warning(
            "prompt-size-guard: check failed open on route %s (%s)", route or "?", exc
        )
        return None
    if not result["allowed"]:
        record_rejection(
            route=route,
            prompt_tokens=result["prompt_tokens"],
            limit=result["limit"],
            source=result["source"],
            context=context,
        )
    return result
