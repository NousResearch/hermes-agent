"""``nous_logged_in``: one local token check shared by the usage and billing surfaces (#163410)."""

from __future__ import annotations

import pytest

from agent import account_usage_nous, billing_usage


def _auth_state(monkeypatch, state):
    def fake(provider):
        assert provider == "nous"
        if isinstance(state, Exception):
            raise state
        return state

    monkeypatch.setattr("hermes_cli.auth.get_provider_auth_state", fake)


@pytest.mark.parametrize(
    "state, expected",
    [
        ({"access_token": "tok"}, True),
        ({"access_token": "  "}, False),
        ({"access_token": 123}, False),
        ({}, False),
        (None, False),
        (RuntimeError("auth store unreadable"), False),
    ],
)
def test_logged_in_only_with_a_nonblank_access_token(monkeypatch, state, expected):
    _auth_state(monkeypatch, state)

    assert account_usage_nous.nous_logged_in() is expected


def test_billing_surface_uses_the_same_check(monkeypatch):
    assert billing_usage.nous_logged_in is account_usage_nous.nous_logged_in
    monkeypatch.setattr(billing_usage, "_dev_fixture_usage_model", lambda: None)
    _auth_state(monkeypatch, None)

    assert billing_usage.build_usage_model().available is False
