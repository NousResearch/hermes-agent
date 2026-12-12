"""Capability-only continuation and deployment deduplication for auxiliary vision."""

from agent.auxiliary_error_policy import Failure
from agent.backend_identity import BackendIdentity, FailureScope, should_skip_candidate
from agent.error_classifier import FailoverReason


_EXCLUDED_REASONS = frozenset({
    FailoverReason.auth, FailoverReason.auth_permanent, FailoverReason.billing,
    FailoverReason.rate_limit, FailoverReason.upstream_rate_limit, FailoverReason.model_not_found,
    FailoverReason.timeout, FailoverReason.server_error, FailoverReason.overloaded,
    FailoverReason.image_corrupt,
})
_EXCLUDED_TEXT = (
    "quota", "credit", "billing", "payment", "balance", "rate limit", "rate_limit",
    "unauthorized", "unauthenticated", "authentication", "invalid api key", "invalid_api_key",
    "bad-credentials", "invalid token", "token expired", "token revoked", "access token",
    "permission denied", "access denied", "model not found", "model_not_found", "unknown model",
    "no such model", "model does not exist",
)


def is_vision_capability_failure(failure: Failure) -> bool:
    """Require an explicit image/route refusal; mixed credential/capacity errors stay terminal."""
    status = failure.verdict.status_code
    text = str(failure.error).lower()
    if status not in {None, 400, 415, 422} or failure.verdict.reason in _EXCLUDED_REASONS:
        return False
    if any(word in text for word in _EXCLUDED_TEXT):
        return False
    if failure.verdict.error_context.get("route_rejects_model"):
        return True
    return any(word in text for word in (
        "image_url", "image input", "image content", "images", "vision", "multimodal",
    )) and any(word in text for word in (
        "does not support", "doesn't support", "not supported", "unsupported", "unknown variant",
        "expected `text`", 'expected "text"', "text-only", "text only", "is not a multimodal model",
    ))


VisionAttempt = tuple[BackendIdentity, str]


def claim_vision_candidate(
    attempted: list[VisionAttempt], configured: BackendIdentity, resolved: BackendIdentity, *, api_mode: str,
) -> bool:
    """Claim deployment aliases on one wire API, anchoring omitted URLs to the resolved host."""
    configured = BackendIdentity.build(
        provider=configured.provider, model=configured.model,
        base_url=configured.base_url or resolved.base_url,
    )
    if any(api_mode == prior_api and should_skip_candidate(candidate, prior, FailureScope.MODEL)
           for candidate in (configured, resolved) for prior, prior_api in attempted):
        return False
    attempted.extend((candidate, api_mode) for candidate in (configured, resolved))
    return True
