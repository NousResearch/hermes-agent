"""402 refusals that are not exhausted credit (#102517).

OpenRouter reserves credit for a request's whole output cap before answering. When concurrent
requests already hold the balance it refuses with 402 ``in_flight_budget_exhausted`` and says to
retry, putting ``Retry-After`` only inside the nested error body. That refusal is a rate limit and is
tagged ``credit_hold`` (a smaller output cap fits), while plain billing copy that merely says "try
again" stays terminal billing.
"""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_error_classifier import MockAPIError

_IN_FLIGHT = (
    "This request would exceed your available credits given your current in-flight requests. "
    "Retry after in-flight requests settle, or add credits."
)


def test_in_flight_credit_hold_with_nested_retry_after_is_a_tagged_rate_limit():
    body = {"error": {"status_code": 402, "body": {"message": _IN_FLIGHT, "code": 402, "metadata": {
        "reason": "in_flight_budget_exhausted", "limit_source": "openrouter_in_flight_budget",
        "headers": {"Retry-After": "120"}}}}}

    result = classify_api_error(MockAPIError("Payment Required", status_code=402, body=body), provider="openrouter")

    assert result.reason == FailoverReason.rate_limit and result.retryable is True
    assert result.error_context.get("credit_hold") is True


@pytest.mark.parametrize("message", [
    "insufficient credits - add credits and try again",
    "payment required, wait for invoice settlement",
])
def test_billing_copy_saying_try_again_stays_billing(message):
    result = classify_api_error(MockAPIError(message, status_code=402), provider="openrouter")

    assert result.reason == FailoverReason.billing and result.retryable is False
    assert not result.error_context.get("credit_hold")
