"""Unit tests for the Vercel AI Gateway profile: Token Pass usage windows."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest


@pytest.fixture
def ai_gateway_profile():
    """Resolve the registered Vercel AI Gateway provider profile."""
    import model_tools  # noqa: F401
    import providers

    profile = providers.get_provider_profile("ai-gateway")
    assert profile is not None, "ai-gateway provider profile must be registered"
    return profile


_CREDITS = {
    "balance": "4.9997372",
    "token_pass": {
        "granted": "5",
        "remaining": "4.8255402206",
        "resets_at": "2027-01-22T08:00:00.000Z",
        "window": {
            "limit": "1",
            "resets_at": "2026-12-29T01:09:03.287Z",
            "started_at": "2026-12-28T20:09:03.287Z",
            "used": "0.035634057",
        },
    },
    "total_used": "0.4110736367",
}


class _Response:
    status_code = 200

    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class _Client:
    """Stand-in for httpx.Client that returns a canned /v1/credits body and records the request."""

    def __init__(self, payload=None, timeout=None):
        self.payload = _CREDITS if payload is None else payload
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers=None):
        self.calls.append((url, headers))
        return _Response(self.payload)


def _wire(monkeypatch, payload=None):
    client = _Client(payload)
    monkeypatch.setattr("httpx.Client", lambda *a, **k: client)
    monkeypatch.setattr(
        "hermes_cli.runtime_provider.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "ai-gateway", "base_url": "https://ai-gateway.vercel.sh/v1", "api_key": "vck-test"},
    )
    return client


def test_token_pass_windows_reach_usage_through_profile_hook(ai_gateway_profile, monkeypatch):
    """/usage renders the monthly Token Pass grant and the fixed 5-hour window from one /v1/credits read."""
    from agent.account_usage import fetch_account_usage, render_account_usage_lines

    client = _wire(monkeypatch)

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None and snapshot.provider == "ai-gateway"
    assert client.calls and client.calls[0][0] == "https://ai-gateway.vercel.sh/v1/credits"
    assert client.calls[0][1]["Authorization"] == "Bearer vck-test"
    assert [(w.label, round(w.used_percent, 2)) for w in snapshot.windows] == [
        ("Monthly", 8.22), ("5-hour window", 3.56)]
    assert snapshot.windows[0].reset_at == datetime(2027, 1, 22, 8, 0, tzinfo=timezone.utc)
    assert snapshot.windows[1].reset_at == datetime(2026, 12, 29, 1, 9, 3, 287000, tzinfo=timezone.utc)
    lines = "\n".join(render_account_usage_lines(snapshot))
    assert "Monthly: 92% remaining (8% used)" in lines
    assert "5-hour window: 96% remaining (4% used)" in lines
    assert "Token Pass: $0.41 of $5.00 used this cycle" in lines


def test_grant_falls_back_to_five_times_the_window_limit(ai_gateway_profile, monkeypatch):
    """The docs name window.limit as 20% of the monthly grant, so the grant survives a body without `granted`."""
    payload = {"token_pass": {"resets_at": "2027-01-22T08:00:00.000Z", "window": {
        "limit": "1", "used": "0", "resets_at": "2026-12-29T01:09:03.287Z"}}, "total_used": "1.25"}
    _wire(monkeypatch, payload)

    snapshot = ai_gateway_profile.fetch_account_usage(base_url=None, api_key="vck-test")

    assert snapshot is not None
    assert snapshot.windows[0].label == "Monthly"
    assert round(snapshot.windows[0].used_percent, 2) == 25.0
    assert "Token Pass: $1.25 of $5.00 used this cycle" in snapshot.details


def test_no_token_pass_returns_none(ai_gateway_profile, monkeypatch):
    """A team without an active Token Pass reports nothing rather than a zeroed window."""
    _wire(monkeypatch, {"balance": "5", "token_pass": None, "total_used": "0"})

    assert ai_gateway_profile.fetch_account_usage(base_url=None, api_key="vck-test") is None
