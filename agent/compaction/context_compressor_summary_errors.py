"""Summary error/refusal classification and timeout cooldown ladder for ``agent/compaction/``."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Optional

from agent.auxiliary_client import CODEX_STREAM_STALL_MARKER, _coerce_llm_message, _message_field
from agent.error_classifier import ClassifiedError, FailoverReason, classify_api_error

_SUMMARY_PERMANENT_QUOTA_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "quota exceeded",
    "quota_exceeded",
    "out of funds",
    "out of credits",
    "out of credit",
    "out of extra usage",
)

_SUMMARY_MISSING_CREDENTIAL_MARKERS: tuple[str, ...] = (
    "no api key was found",
    "no api key found",
    "no credentials were found",
)

_HYGIENE_PREAGENT_ONLY_COOLDOWN_MARKERS: tuple[str, ...] = (
    "session hygiene compression timed out",
    "hygiene compression deferred: turn-hold budget expired",
)

# RuntimeError marker raised when the summarizer's generation stopped on the output-token cap
# (``finish_reason == "length"``). Keep raise sites and classifier in sync.
_TRUNCATED_SUMMARY_MARKER = "finish_reason=length"

_SUMMARY_REFUSAL_PREFIX_RE = re.compile(
    r"^\s*(?:(?:sorry|i(?:['’]m| am)\s+sorry|i\s+apologi[sz]e|as\s+an\s+ai)"
    r"\s*[,;:]?\s*(?:but\s+)?)?(?:i|we)\s+"
    r"(?:can(?:\s*not|['’]t)|could\s*not|couldn['’]t|won['’]t|will\s+not|must\s+decline|"
    r"refuse\s+to|am\s+unable\s+to|am\s+not\s+able\s+to)\b"
    r"|^\s*(?:i['’]?m|i\s+am)\s+(?:unable|not\s+able)\b",
    re.IGNORECASE,
)

# Summary failures that abort compress() regardless of abort_on_summary_failure, in precedence
# order: (flag attribute, telemetry failure_class, user-facing warning with %d preserved messages).
_TERMINAL_SUMMARY_FAILURES = (
    (
        "_last_summary_auth_failure",
        "summary_auth_failure",
        "Summary generation failed with a terminal access or quota error — aborting compression. %d "
        "message(s) preserved unchanged; the session was NOT rotated. Check the provider credential, "
        "permission, quota, or inference endpoint, then retry with /compress or start fresh with /new.",
    ),
    (
        "_last_summary_network_failure",
        "summary_network_failure",
        "Summary generation failed with a network/connection error — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. This is transient: retry with /compress once "
        "connectivity recovers, or continue the conversation as-is.",
    ),
    (
        "_last_summary_truncated_failure",
        "summary_truncated_failure",
        "Summary generation failed (output hit the token cap; summary is incomplete) — aborting compression. "
        "%d message(s) preserved unchanged; the session was NOT rotated. A truncated summary would silently "
        "lose context: retry with /compress, or raise the summarizer's output budget.",
    ),
    (
        "_last_summary_empty_content_failure",
        "summary_empty_content_failure",
        "Summary generation failed (LLM returned empty content) — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. This indicates upstream provider degradation: "
        "retry with /compress once the provider recovers, or continue the conversation as-is.",
    ),
    (
        "_last_summary_overload_failure",
        "summary_overload_failure",
        "Summary generation failed because the provider is overloaded — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. Retry with /compress once capacity recovers, "
        "or continue the conversation as-is.",
    ),
    (
        "_last_summary_server_failure",
        "summary_server_failure",
        "Summary generation failed with a provider server error — aborting compression. %d message(s) "
        "preserved unchanged; the session was NOT rotated. Retry with /compress once the provider recovers, "
        "or continue the conversation as-is.",
    ),
)

_TIMEOUT_COOLDOWN_LADDER = (60, 300, 900)
_CONSECUTIVE_OVERLOAD_ABORT_ESCALATION = 3


def _is_hygiene_preagent_only_cooldown(error: object) -> bool:
    """Return True for a cooldown that belongs only to pre-agent hygiene."""
    text = str(error or "").strip().casefold()
    return any(marker in text for marker in _HYGIENE_PREAGENT_ONLY_COOLDOWN_MARKERS)


def _response_finish_reason(response: Any) -> str:
    """Lowercased ``choices[0].finish_reason`` of a dict- or object-shaped response; ``""`` when unreadable."""
    try:
        if isinstance(response, dict):
            first = (response.get("choices") or [{}])[0]
            reason = first.get("finish_reason") if isinstance(first, dict) else getattr(first, "finish_reason", None)
        else:
            choices = getattr(response, "choices", None) or []
            reason = getattr(choices[0], "finish_reason", None) if choices else None
        return str(reason).strip().lower() if reason else ""
    except Exception:
        return ""


def _is_summary_refusal(content: str) -> bool:
    """Return whether a complete response is a refusal instead of a summary."""
    normalized = " ".join(content.split())
    if not _SUMMARY_REFUSAL_PREFIX_RE.match(normalized):
        return False
    if re.search(r"(?m)^##\s", content):
        return False
    return any(term in normalized[:400].casefold() for term in ("summar", "checkpoint"))


def _response_refusal_text(response: Any) -> str:
    """Explicit provider ``choices[0].message.refusal`` (str, or dict with message/reason/text); ``""`` when absent."""
    refusal = _message_field(_coerce_llm_message(response), "refusal")
    if isinstance(refusal, dict):
        refusal = refusal.get("message") or refusal.get("reason") or refusal.get("text")
    return refusal.strip() if isinstance(refusal, str) else ""


def _is_refusal_response(response: Any, content: str) -> bool:
    """Single refusal predicate for both summarizer paths."""
    return bool(_response_refusal_text(response)) or _is_summary_refusal(content)


def _exc_status_code(exc: Exception) -> Any:
    """HTTP status carried on the exception itself or on its ``response``."""
    return getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", None)


def _is_summary_access_or_quota_error(exc: Exception, verdict: Optional[ClassifiedError] = None) -> bool:
    """Return True for non-retryable summary auth, permission, or quota errors."""
    try:
        from agent.secret_scope import UnscopedSecretError
    except Exception:  # pragma: no cover - import guard
        UnscopedSecretError = ()  # type: ignore[assignment]
    if UnscopedSecretError and isinstance(exc, UnscopedSecretError):
        return True
    reason = (verdict or classify_api_error(exc)).reason
    if reason is FailoverReason.rate_limit:
        return False
    if reason in {FailoverReason.auth, FailoverReason.auth_permanent}:
        return True
    err_text = str(exc).lower()
    return (
        any(marker in err_text for marker in _SUMMARY_MISSING_CREDENTIAL_MARKERS)
        or _exc_status_code(exc) in {401, 402, 403}
        or any(marker in err_text for marker in _SUMMARY_PERMANENT_QUOTA_MARKERS)
    )


def _short_error_text(e: Exception, limit: int = 220) -> str:
    """Error text (or class name) capped for durable cooldown rows and telemetry."""
    text = str(e).strip() or e.__class__.__name__
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


@dataclass
class _SummaryFailureKind:
    """Transient-failure classes of a summary call (several may hold at once)."""

    model_not_found: bool
    timeout: bool
    json_decode: bool
    streaming_closed: bool
    empty_content: bool
    truncated: bool
    overloaded: bool
    server_error: bool

    def fallback_reason(self) -> str:
        """Reason string for the one-shot main-model retry log line, most specific first."""
        reasons = (
            (self.json_decode, "returned invalid JSON"),
            (self.truncated, "returned a truncated summary (output token cap)"),
            (self.empty_content, "returned empty content"),
            (self.overloaded, "was overloaded"),
            (self.model_not_found, "unavailable"),
            (self.streaming_closed, "closed stream prematurely"),
            (self.timeout, "timed out"),
            (self.server_error, "returned a server error"),
        )
        return next((reason for flagged, reason in reasons if flagged), "failed")


def _classify_summary_failure(e: Exception, verdict: ClassifiedError) -> _SummaryFailureKind:
    """Classify a summary-call exception by status code / message shape."""
    status = _exc_status_code(e)
    err = str(e).lower()
    stall = isinstance(e, TimeoutError) and CODEX_STREAM_STALL_MARKER in str(e)  # health: allow HX014 -- moved verbatim from context_compressor.py
    return _SummaryFailureKind(
        model_not_found=status in {404, 503}  # health: allow HX014 -- moved verbatim from context_compressor.py
        or any(m in err for m in ("model_not_found", "does not exist", "no available channel")),  # health: allow HX014 -- moved verbatim from context_compressor.py
        timeout=stall or status in {408, 429, 502, 504} or "timeout" in err or "timed out" in err,  # health: allow HX014 -- moved verbatim from context_compressor.py
        json_decode=isinstance(e, json.JSONDecodeError) or "expecting value" in err,  # health: allow HX014 -- moved verbatim from context_compressor.py
        streaming_closed=(
            verdict.reason is FailoverReason.ssl_cert_verification or bool(verdict.error_context.get("transport"))
        )
        and not stall,
        empty_content=getattr(e, "code", None) == "gemini_prompt_blocked"
        or (
            isinstance(e, RuntimeError)
            and any(
                m in err  # health: allow HX014 -- moved verbatim from context_compressor.py
                for m in (
                    "empty content",
                    "refusal content",
                    "llm returned none response",
                    "llm returned invalid response",
                )
            )
        ),
        truncated=isinstance(e, RuntimeError) and _TRUNCATED_SUMMARY_MARKER in err,  # health: allow HX014 -- moved verbatim from context_compressor.py
        overloaded=verdict.reason is FailoverReason.overloaded
        or any(marker in err for marker in ("overloaded", "at capacity", "over capacity")),  # health: allow HX014 -- moved verbatim from context_compressor.py
        server_error=verdict.reason is FailoverReason.server_error,
    )


def _next_timeout_cooldown(compressor: Any, counter: str = "_consecutive_timeout_failures") -> int:
    """Bump ``compressor.<counter>`` and return the ladder rung for it."""
    n = getattr(compressor, counter, 0) + 1
    setattr(compressor, counter, n)
    return _TIMEOUT_COOLDOWN_LADDER[min(n, len(_TIMEOUT_COOLDOWN_LADDER)) - 1]
