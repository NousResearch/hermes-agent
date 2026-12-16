"""Tests for growth measurement with a coarse CPU clock."""

import pytest

from tests.fixtures import linear_time


@pytest.mark.parametrize("power, should_pass", [(1, True), (2, False)])
def test_growth_with_coarse_clock(monkeypatch, power, should_pass):
    elapsed = 0.0

    def scan(n):
        nonlocal elapsed
        elapsed += (n ** power) * 0.0000001
        return n

    monkeypatch.setattr(linear_time.time, "thread_time", lambda: (elapsed // 0.015625) * 0.015625)
    if should_pass:
        assert linear_time.assert_linear(scan, lambda n: n, 800) == 800
    else:
        with pytest.raises(AssertionError, match="CPU time"):
            linear_time.assert_linear(scan, lambda n: n, 800)
