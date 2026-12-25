"""Tests for growth measurement with a coarse CPU clock."""

import pytest

from tests.fixtures import linear_time


@pytest.mark.parametrize("power, should_pass", [(1, True), (2, False)])
def test_growth_with_coarse_clock(monkeypatch, power, should_pass):
    elapsed = 0.0

    def scan(n):
        nonlocal elapsed
        elapsed += (n ** power) * 0.00004
        return n

    monkeypatch.setattr(linear_time.time, "thread_time", lambda: (elapsed // 0.015625) * 0.015625)
    monkeypatch.setattr(linear_time, "_COARSE_CLOCK", True)
    if should_pass:
        assert linear_time.assert_linear(scan, lambda n: n, 800) == 800
    else:
        with pytest.raises(AssertionError, match="CPU time"):
            linear_time.assert_linear(scan, lambda n: n, 800)


def test_precise_clock_avoids_extra_batches(monkeypatch):
    elapsed = 0.0
    calls = []

    def scan(n):
        nonlocal elapsed
        calls.append(n)
        elapsed += n * 0.00004
        return n

    monkeypatch.setattr(linear_time.time, "thread_time", lambda: elapsed)
    monkeypatch.setattr(linear_time, "_COARSE_CLOCK", False)
    assert linear_time.assert_linear(scan, lambda n: n, 800) == 800
    assert calls == [100, 100, 800, 800]
