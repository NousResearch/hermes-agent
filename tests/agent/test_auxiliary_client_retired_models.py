"""A retired model id reaches the aux fallback ladder instead of being retried on the dead id.

Split out of ``tests/agent/test_auxiliary_client.py``: that file is past its line ratchet and may
only shrink, and new tests belong in a ``test_<stem>_<topic>`` sibling. The classifier half lives
in ``test_error_classifier_retired_models.py``; the ladder is driven end to end through
``call_llm`` with the harness from ``test_auxiliary_error_policy.py``.
"""

import pytest

from tests.agent.test_auxiliary_error_policy import run_ladder, sdk
from tests.agent.test_error_classifier_retired_models import RETIRED_BODIES


@pytest.mark.parametrize("message", RETIRED_BODIES)
def test_retired_model_404_falls_back_without_a_same_id_retry(message):
    outcome = run_ladder(sdk(404, message), provider="openrouter")
    assert outcome.attempts == 1  # a dead id is not resent
    assert outcome.fell_back is True
    assert outcome.unhealthy is False  # a dead MODEL, not a dead provider
