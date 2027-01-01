"""A LiteLLM-style gateway answers a spent budget with 400, 422 or 429 depending on its release and config. All of
them mean the same: this key is out until the budget resets or is raised (#166122)."""

import httpx
import openai
import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.turn_recovery import nonretryable_client_error_result

SENTENCE = "Budget has been exceeded! Team=core Current cost: 52.1, Max budget: 50.0"


def _refusal(status: int, **error) -> openai.APIStatusError:
    """The exception the OpenAI SDK raises for this answer (it unwraps ``body["error"]``)."""
    request = httpx.Request("POST", "http://gateway.test/v1/chat/completions")
    return openai.OpenAI(api_key="test")._make_status_error_from_response(
        httpx.Response(status, request=request, json={"error": error}))


@pytest.mark.parametrize("status, today", [
    (400, FailoverReason.format_error), (422, FailoverReason.format_error), (429, FailoverReason.rate_limit)])
def test_a_spent_gateway_budget_is_billing_whatever_its_status(status, today):
    code = str(status)
    for error in (
        {"message": SENTENCE, "type": "budget_exceeded", "param": None, "code": code},
        {"message": "ExceededBudget: Key over 12h budget. Spend=3.4, Limit=3.0", "type": "budget_exceeded", "code": code},
        {"message": "LiteLLM Team: core, exceeded budget for model=gpt-5", "type": "budget_exceeded", "code": code},
        {"message": "Key over budget", "code": "budget_exceeded"},
        {"message": SENTENCE, "type": "invalid_request_error", "litellm_error_type": "budget_exceeded"},
        {"message": SENTENCE, "type": "api_error"},
    ):
        verdict = classify_api_error(_refusal(status, **error), provider="custom", model="m")
        assert (verdict.reason, verdict.retryable, verdict.should_rotate_credential, verdict.should_fallback) == (
            FailoverReason.billing, False, True, True), error
    # An ordinary refusal with the same status keeps its verdict, also when it quotes the sentence back.
    quoting = {"message": f"Invalid value for messages[0]: '{SENTENCE}'", "type": "invalid_request_error", "code": code}
    assert classify_api_error(_refusal(status, **quoting), provider="custom", model="m").reason is today


class _Agent:
    log_prefix = ""
    verbose = False

    def _summarize_api_error(self, error):
        return f"HTTP {error.status_code}: {error.body['message']}"

    def __getattr__(self, name):  # status/persist/print helpers the terminal path calls
        return lambda *args, **kwargs: None


def test_the_reply_names_the_gateway_budget_and_offers_no_top_up():
    error = _refusal(422, message=SENTENCE, type="budget_exceeded", code="422")
    result = nonretryable_client_error_result(
        _Agent(), error, classify_api_error(error, provider="custom", model="m"), status_code=422, api_kwargs=None,
        api_messages=[], messages=[], conversation_history=None, api_call_count=1, approx_tokens=10,
        provider="custom", base_url="http://gateway.test/v1", model="m")
    reply = result["final_response"]
    assert "budget for this key is used up" in reply and SENTENCE in reply
    assert "credits" not in reply.lower() and not result.get("billing_block")
    assert result["failure_reason"] == "billing"
