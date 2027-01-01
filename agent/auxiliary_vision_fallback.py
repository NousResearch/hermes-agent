"""Capability-only continuation and deployment deduplication for auxiliary vision."""

import re

from agent.auxiliary_error_policy import Failure
from agent.backend_identity import BackendIdentity, FailureScope, should_skip_candidate
from agent.error_classifier import FailoverReason, names_quota_exhaustion


# A 400 can mention unsupported images *and* a credential or account problem.
# Give those signals precedence even when the SDK classified it as a format error.
_TERMINAL = re.compile(
    r"quota|credit|billing|payment|balance|rate[ _-]?limit|too many requests|account|forbidden|"
    r"unauthori[sz]ed|authenticat|\bauth\b|credentials?|api[ _-]?key|access token|invalid token|"
    r"token (?:expired|revoked)|permission|access denied|not[ _-]found|unknown model|no such model|"
    r"does not exist|invalid model|content policy|guardrail|invalid image|image too large|"
    r"unsupported (?:parameter|format)|image_url (?:scheme|format)"
)
# Require an access condition: model names, route labels and SDK codes can
# contain words like "premium" or "tier" without restricting the caller.
_ACCESS = r"(?:plan|subscription|tier|membership|upgrade|entitlement)"
_ENTITLEMENT = re.compile(
    r"\b(?:(?:on|for|under) (?:your |this |the )?(?:current |free[ -]|paid )?(?:plan|subscription|tier|membership)s?"
    r"(?=$|[.,;:!?\"')]|\s*$)|plan\s*:\s*\w+|"
    r"(?:plan|subscription|tier|membership) (?:does not|doesn't) (?:include|support|allow)|"
    rf"(?:requires?|needs?|without|missing|no) (?:an? )?(?:paid |active |premium )?{_ACCESS}|"
    rf"(?:{_ACCESS}|premium) (?:is )?(?:required|needed|missing|expired)|"
    r"not entitled|(?:must|need to) (?:upgrade|subscribe)|without upgrading)\b",
    re.MULTILINE,
)
_IMAGE = r"(?:image_url|images?|image inputs?|image content|vision|multimodal(?: inputs?)?)"
# Require the complete modality, not a prefix of e.g. "unsupported image format".
_REFUSAL = re.compile(
    rf"\b{_IMAGE} (?:is |are )?(?:unsupported|not supported)\b|"
    rf"\b(?:does not support|doesn't support|unsupported) (?:the )?{_IMAGE}"
    r"(?=$|[.,;!\"'`]| (?:on|by|for) (?:this|the) (?:model|route|endpoint)\b)|"
    r"\bis not a multimodal model\b|\btext[ -]only model\b|"
    r"unknown variant [\"'`]?image_url[\"'`]?, expected [\"'`]?text\b"
)


def is_vision_capability_failure(failure: Failure) -> bool:
    """Only an image-input or route mismatch can advance the main vision chain."""
    verdict = failure.verdict
    context = verdict.error_context
    if verdict.status_code not in {None, 400, 415, 422} or verdict.reason not in {
            FailoverReason.format_error, FailoverReason.unknown}:
        return False
    if failure.rejects_parameter or any(context.get(k) for k in (
            "interrupted", "transport", "quota_exhausted", "hook_declines_fallback")):
        return False
    text = str(failure.error).lower()
    # SDKs can put the restriction in the structured message or code only.
    signals = f"{text}\n{verdict.message}\n{getattr(failure.error, 'code', '')}".lower()
    if _TERMINAL.search(signals) or names_quota_exhaustion(signals) or _ENTITLEMENT.search(signals.replace("_", " ")):
        return False
    return bool(context.get("route_rejects_model") or _REFUSAL.search(text))


VisionAttempt = tuple[BackendIdentity, str]


def claim_vision_candidate(
    attempted: list[VisionAttempt], configured: BackendIdentity, resolved: BackendIdentity, *, api_mode: str,
) -> bool:
    """Claim deployment aliases on one wire API, anchoring omitted URLs to the resolved host."""
    configured = BackendIdentity.build(
        provider=configured.provider, model=configured.model,
        base_url=configured.base_url or resolved.base_url, credential=resolved.credential,
    )
    if any(api_mode == prior_api and should_skip_candidate(candidate, prior, FailureScope.MODEL)
           for candidate in (configured, resolved) for prior, prior_api in attempted):
        return False
    attempted.extend((candidate, api_mode) for candidate in (configured, resolved))
    return True
