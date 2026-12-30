"""Provider safety-filter refusals classify as content_policy_blocked, never as a retryable outage."""

import httpx
import openai
import pytest

from agent.error_classifier import FailoverReason, classify_api_error


class _APIError(Exception):
    def __init__(self, message, status_code=None, body=None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body or {}


def _err(message, **fields):
    """An OpenAI-style ``{"error": {...}}`` body carrying *message*."""
    return {"error": {"message": message, **fields}}


def _xai(text):
    """xAI's flat 403 body. It sends the same ``code`` for refusals and for account-level denials."""
    return {"code": "permission-denied", "error": text}


_XAI_REFUSALS = (
    "I'm sorry, I can't help with that request.",
    "I can't help with that request.",
    "Content violates usage guidelines. Failed check: SAFETY_CHECK_TYPE_CYBER",
)
_XAI_NO_SUBSCRIPTION = "You do not have an active Grok subscription"
_ALIBABA_OUT = "Upstream error from Alibaba: Output data may contain inappropriate content."
_CYBER = "This content was flagged for possible cybersecurity risk. If this seems wrong, try rephrasing your request."
_TOU = "Request rejected in accordance with our terms of use and policies."
_SAFETY = ("Your request was rejected by the safety system. If you believe this is an error, contact us at "
           "help.openai.com and include the request ID req_123.")
_FLAGGED = "Your input was flagged"
_USAGE = ("Invalid prompt: your prompt was flagged as potentially violating our usage policy. Please try again "
          "with a different prompt.")
_ZAI = "System detected potentially unsafe or sensitive content in input or generation."
_GOOGLE = "Request blocked due to safety violations (harmful content). Please modify your input and retry."
_NEWAPI = "Internal server error. Please try again later. (request id: 2026120116251656541766aDkhDqmh)"
_CODEX_SAFETY = "This request was blocked by our safety systems. Reason: Potentially unintended activity."


@pytest.mark.parametrize("status, message, body", [
    # Output guardrail relayed by OpenRouter / the Nous Portal as an in-band 502 marked provider_unavailable.
    (502, _ALIBABA_OUT, None),
    (None, _ALIBABA_OUT, None),
    # Input guardrail: DashScope's documented 400 (code data_inspection_failed).
    (400, "Error code: 400 - {'error': {'message': 'Input data may contain inappropriate content.', "
          "'type': 'data_inspection_failed', 'code': 'data_inspection_failed'}}", None),
    # z-ai content filter 403 (2026-09-12: 61 of these were routed as auth).
    (403, "Error code: 403 - Request blocked by content filter: [SECRET:google-oauth-client-secret]", None),
    # opencode's provider-error corpus (anomalyco/opencode#64844, #64910 and the cases beside them).
    (400, _USAGE, _err(_USAGE, type="invalid_request_error", code="invalid_prompt")),
    (400, "Output blocked by content filtering policy",
     _err("Output blocked by content filtering policy", type="invalid_request_error")),
    (403, _FLAGGED, _err(_FLAGGED, code=403, metadata={"error_type": "content_policy_violation"})),
    (403, _FLAGGED, _err(_FLAGGED, code=403, metadata={"error_type": "content_policy_violation"})["error"]),
    (None, _FLAGGED, _err(_FLAGGED, code="image_content_policy_violation")),
    (None, "Claude refused to respond",
     _err("Claude refused to respond", type="invalid_request_error", error_type="refusal")),
    (400, _CYBER, _err(_CYBER, type="invalid_request_error", code="cyber_policy")),
    (None, "Request blocked.", _err("Request blocked.", code="cyber_policy")),  # stream frame, code only
    (400, "Green net check failed for text (input).", {"code": "DataInspectionFailed", "message": "Green net check"}),
    (400, _SAFETY, _err(_SAFETY, type="image_generation_user_error", code="moderation_blocked")),
    (400, _SAFETY, _err(_SAFETY, type="AI_APICallError")),  # Vercel AI Gateway drops the code
    (403, _TOU, _err(_TOU, code=403, status="PERMISSION_DENIED")),  # Gemini: was auth
    (403, f"Upstream request failed: [403] {_TOU}", _err(f"Upstream request failed: [403] {_TOU}", type="server_error")),
    (400, _ZAI, _err(_ZAI, code="1301")),
    (500, "x", _err("x", error_type="refusal")),
    (500, "x", _err("x", code="moderation_blocked")),
    (403, "Request refused", {"type": "content_policy_violation"}),
    (403, "Request refused", _err("Request refused", code=403, type="content_policy_violation")),
    (400, _GOOGLE, _err(_GOOGLE, code="safety")),
    # NewAPI relays report their word filter as a 500 whose message reads like an outage (opencode#67585).
    (500, _NEWAPI, _err(_NEWAPI, type="api_error", param="", code="sensitive_words_detected")),
    *[(403, f"Error code: 403 - {_xai(text)}", _xai(text)) for text in _XAI_REFUSALS],  # were auth
    # OpenAI Codex explicit safety refusal (#179911), including status-less APIError.
    (None, _CODEX_SAFETY, None),
    (400, _CODEX_SAFETY, _err(_CODEX_SAFETY)),
])
def test_provider_refusal_is_a_content_policy_block_not_an_outage(status, message, body):
    """A safety refusal repeats for the unchanged request, so it must not ride the retry ladder,
    rotate credentials, or read as a bad key (403) / malformed request (400)."""
    result = classify_api_error(_APIError(message, status, body), provider="openrouter", model="m")
    assert result.reason == FailoverReason.content_policy_blocked
    assert result.retryable is False
    assert result.should_rotate_credential is False


@pytest.mark.parametrize("status, message, body, expected", [
    (401, "Incorrect API key provided", _err("Incorrect API key provided", code="invalid_api_key"), FailoverReason.auth),
    (403, "Your account was rejected in accordance with our terms of use; key disabled", None, FailoverReason.auth),
    (503, "x", _err("x", code="server_error", metadata={"error_type": "upstream_timeout"}), FailoverReason.overloaded),
    # Echoed config naming the filter (space variant) is not a block.
    (403, "Error code: 403 - config uses content filter mode", None, FailoverReason.auth),
    (403, "Error code: 403 - Key limit exceeded", None, FailoverReason.billing),
    (400, "Invalid 'messages[1].content': string too long",
     _err("Invalid 'messages[1].content': string too long", code="invalid_request_error"), FailoverReason.format_error),
    # The refusals' code on an account-level denial: only the sentence tells them apart.
    (403, f"Error code: 403 - {_xai(_XAI_NO_SUBSCRIPTION)}", _xai(_XAI_NO_SUBSCRIPTION), FailoverReason.auth),
])
def test_non_refusals_keep_their_class(status, message, body, expected):
    result = classify_api_error(_APIError(message, status, body), provider="openrouter", model="m")
    assert result.reason == expected
    if status == 503:
        assert result.retryable


@pytest.mark.parametrize("provider", ["xai", "xai-oauth"])
@pytest.mark.parametrize("text", _XAI_REFUSALS)
def test_xai_refusal_raised_by_the_sdk_keeps_the_credential(provider, text):
    """The SDK reduces the flat body to its ``error`` string, so ``str(exc)`` has to carry the verdict."""
    response = httpx.Response(403, json=_xai(text), request=httpx.Request("POST", "https://api.x.ai/v1/responses"))
    error = openai.OpenAI(api_key="x", base_url="https://api.x.ai/v1")._make_status_error_from_response(response)
    assert error.body == text
    result = classify_api_error(error, provider=provider, model="grok-4.7")
    assert result.reason == FailoverReason.content_policy_blocked
    assert (result.retryable, result.should_rotate_credential, result.should_fallback) == (False, False, True)
