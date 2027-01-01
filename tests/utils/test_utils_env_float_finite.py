"""Environment float parsing rejects non-finite values before timer consumers see them."""

import pytest

from utils.env import env_float


@pytest.mark.parametrize("raw", ["nan", "NaN", "+inf", "inf", "-inf", "Infinity", "-Infinity", "1e9999"])
def test_env_float_uses_default_for_non_finite_values(monkeypatch, raw):
    monkeypatch.setenv("HERMES_TEST_FLOAT", raw)

    assert env_float("HERMES_TEST_FLOAT", 12.5) == 12.5


def test_env_float_keeps_finite_values_and_fallbacks(monkeypatch):
    monkeypatch.setenv("HERMES_TEST_FLOAT", "  -3.25  ")
    assert env_float("HERMES_TEST_FLOAT", 12.5) == -3.25

    monkeypatch.setenv("HERMES_TEST_FLOAT", "not-a-number")
    assert env_float("HERMES_TEST_FLOAT", 12.5) == 12.5

    monkeypatch.delenv("HERMES_TEST_FLOAT")
    assert env_float("HERMES_TEST_FLOAT", 12.5) == 12.5
