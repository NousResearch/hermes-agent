"""A model the provider retired or does not know must fall back on the first reply.

Split from test_error_classifier.py to keep the parent under the 2000-line
lint target. See PR #147812.
"""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_error_classifier import MockAPIError


def _gemini_404(version):
    return {"error": {"code": 404, "status": "NOT_FOUND", "message": (
        f"models/gemini-1.0-pro is not found for API version {version}, or is not supported for "
        "generateContent. Call ModelService.ListModels to see the list of available models and their "
        "supported methods.")}}


def _anthropic_404(message):
    return {"type": "error", "error": {"type": "not_found_error", "message": message}}


@pytest.mark.parametrize("status, model, body", [
    (410, "deepseek-v4-flash:0731", {"status": 410, "message": (
        "deepseek-v4-flash:0731 was retired at 2026-09-25 00:00:00 -0700 PDT. Please use a current model.")}),
    (404, "some-model-id", _anthropic_404("model: some-model-id")),
    # OpenAI-compatible gateways: the copula breaks the "model not found" substring.
    (404, "m", {"error": {"type": "not_found_error", "message": "model is not found"}}),
    # Live bodies, last re-read 2026-12-31: Gemini native, Gemini OpenAI-compatible, xAI.
    (404, "gemini-1.0-pro", _gemini_404("v1beta")),
    (404, "gemini-1.0-pro", [_gemini_404("v1main")]),
    (404, "grok-beta", {"code": "not-found", "error": (
        "The model grok-beta was deprecated on 2025-09-15 and is no longer accessible via the API. "
        "Please use grok-3 instead.")}),
])
def test_retired_or_unknown_model_falls_back_instead_of_retrying(status, model, body):
    error = MockAPIError(f"Error code: {status} - {body}", status_code=status, body=body)  # the SDK's own text
    result = classify_api_error(error, model=model)
    assert result.reason == FailoverReason.model_not_found
    assert result.retryable is False and result.should_fallback is True


def test_only_an_echo_of_the_whole_requested_id_names_the_model():
    """Another model's id, or a wrong endpoint path that names no model, keeps the retry (#14013)."""
    def reason(message):
        error = MockAPIError("Error code: 404", status_code=404, body=_anthropic_404(message))
        return classify_api_error(error, provider="anthropic", model="some-model-id").reason

    assert reason("model: some-model-id") == FailoverReason.model_not_found
    others = ("Not found", *(f"model: some-model-id{tail}" for tail in ("-extra", ".v2", "/variant", "_2", "+variant")))
    assert {m: reason(m) for m in others} == dict.fromkeys(others, FailoverReason.unknown)
