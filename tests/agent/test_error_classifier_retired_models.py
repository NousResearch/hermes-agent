"""A retired model id is a missing MODEL, not an unknown failure.

Split out of ``tests/agent/test_error_classifier.py``: that file is past its line ratchet and may
only shrink, and new tests belong in a ``test_<stem>_<topic>`` sibling.

``test_404_retired_free_route_is_model_not_found`` in the parent module pins the Nous ``:free``
wording (#123180). Every other retirement wording classified ``unknown`` on a 404: retried on the
same dead id and never offered to the fallback chain.
"""

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from tests.agent.test_error_classifier import MockAPIError

RETIRED_BODIES = [
    "The model 'gpt-4-0314' has been retired.",
    "The requested model is retired.",
    "model retired: use 'acme/model-2'",
    "This model has been discontinued.",
    "The model is no longer available.",
]


@pytest.mark.parametrize("message", RETIRED_BODIES)
def test_404_retired_model_is_model_not_found(message):
    e = MockAPIError("Not Found", status_code=404, body={"status": 404, "message": message})
    result = classify_api_error(e, provider="openrouter", model="acme/model-1")
    assert result.reason == FailoverReason.model_not_found
    assert result.should_fallback is True
    assert result.retryable is False


def test_free_tier_wall_stays_billing():
    """The account-level free-TIER wall is billing, not a retired model."""
    e = MockAPIError("Not Found", status_code=404,
                     body={"status": 404, "message": "Model not available on the free tier"})
    assert classify_api_error(e, provider="nous", model="x/y:free").reason == FailoverReason.billing
