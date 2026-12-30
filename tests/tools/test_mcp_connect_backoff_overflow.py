"""A connect cooldown keeps its cap after an arbitrarily long failure streak.

``_record_connect_failure`` computed ``min(30.0 * (2 ** (n - 1)), 600.0)``. Python evaluates the
product before the ``min``, so the 1025th consecutive failure raised ``OverflowError: int too
large to convert to float``: the cooldown was never recorded and the exception escaped the
discovery pass. The clamp must not change any backoff the 600s cap already allowed.
"""

import time

import pytest

from tools.mcp.manager import _record_connect_failure
from tools.mcp.models import _server_key, get_runtime_store


@pytest.fixture
def _clean_failure_state():
    store = get_runtime_store()

    def _reset():
        with store.lock:
            key = _server_key("srv")
            store.connect_failures.pop(key, None)
            store.connect_retry_after.pop(key, None)
            store.connect_retry_identity.pop(key, None)

    _reset()
    yield
    _reset()


@pytest.mark.no_isolate
def test_backoff_stays_capped_after_many_consecutive_failures(_clean_failure_state):
    """2000 failures in a row: the cooldown stays at the cap instead of raising at #1025."""
    store = get_runtime_store()

    for _ in range(2000):
        _record_connect_failure("srv")

    key = _server_key("srv")
    assert store.connect_failures[key] == 2000
    remaining = store.connect_retry_after[key] - time.monotonic()
    assert remaining == pytest.approx(600.0, abs=5.0)


@pytest.mark.no_isolate
def test_short_streaks_keep_the_upstream_backoff_curve(_clean_failure_state):
    """n=1..6 still yields 30/60/120/240/480/600s, so the clamp only governs absurd streaks."""
    store = get_runtime_store()

    seen = []
    for _ in range(6):
        _record_connect_failure("srv")
        key = _server_key("srv")
        seen.append(store.connect_retry_after[key] - time.monotonic())

    assert seen == pytest.approx([30.0, 60.0, 120.0, 240.0, 480.0, 600.0], abs=1.0)
