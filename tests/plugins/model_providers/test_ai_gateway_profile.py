"""Unit tests for the Vercel AI Gateway profile (Token Pass / credits usage)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest


@pytest.fixture
def ai_gateway_profile():
    """Resolve the registered AI Gateway provider profile."""
    import model_tools
    import providers

    profile = providers.get_provider_profile("ai-gateway")
    assert profile is not None, "ai-gateway provider profile must be registered"
    return profile


def _stub_credits(monkeypatch, payload):
    """Patch ``httpx.Client`` so the hook's GET is captured and answers with *payload*."""
    seen = {"urls": [], "headers": [], "timeouts": []}

    class _Response:
        status_code = 200

        def raise_for_status(self):
            return None

        def json(self):
            return payload

    class _Client:
        def __init__(self, timeout=None):
            seen["timeouts"].append(timeout)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, headers=None):
            seen["urls"].append(url)
            seen["headers"].append(headers)
            return _Response()

    monkeypatch.setattr("httpx.Client", _Client)
    return seen


def _resolved_key(monkeypatch, key="sk-vercel-test"):
    """Patch the runtime resolver the hook uses; return the calls it received."""
    calls = []

    def resolve(requested, explicit_base_url=None, explicit_api_key=None):
        calls.append((requested, explicit_base_url, explicit_api_key))
        return {"provider": "ai-gateway", "base_url": "https://ai-gateway.vercel.sh/v1", "api_key": key}

    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", resolve)
    return calls


def test_ai_gateway_token_pass_windows_and_credits_reach_usage_through_profile_hook(
    ai_gateway_profile, monkeypatch
):
    """A $5 Token Pass with a 5-hour window and credits feeds /usage via the profile hook."""
    from agent.account_usage import fetch_account_usage

    payload = {
        "balance": "38.57",
        "total_used": "3.00",
        "token_pass": {
            "granted": "5",
            "remaining": "3.75",
            "resets_at": "2027-01-20T08:00:00.000Z",
            "window": {
                "limit": "1",
                "used": "0.25",
                "started_at": "2026-12-27T17:00:16.542Z",
                "resets_at": "2026-12-27T22:00:16.542Z",
            },
        },
    }
    seen = _stub_credits(monkeypatch, payload)
    calls = _resolved_key(monkeypatch, "sk-vercel-test")

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None and snapshot.provider == "ai-gateway"
    assert snapshot.source == "vercel_credits_api"
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [
        ("5-hour window", 25.0), ("Monthly", 25.0)]
    assert snapshot.windows[0].reset_at == datetime(2026, 12, 27, 22, 0, 16, 542000, tzinfo=UTC)
    assert snapshot.windows[1].reset_at == datetime(2027, 1, 20, 8, 0, 0, tzinfo=UTC)
    assert snapshot.details == ("AI Gateway credits: $38.57",)
    assert seen["urls"] == ["https://ai-gateway.vercel.sh/v1/credits"]
    assert seen["headers"] == [
        {"Authorization": "Bearer sk-vercel-test", "Accept": "application/json"}]
    assert calls == [("ai-gateway", None, None)]


def test_ai_gateway_token_pass_plus_without_window_reports_monthly_only(ai_gateway_profile, monkeypatch):
    """Token Pass Plus sends ``window: null``: only the monthly allowance is a window."""
    from agent.account_usage import fetch_account_usage

    payload = {
        "balance": "0",
        "total_used": "0",
        "token_pass": {
            "granted": "20",
            "remaining": "15",
            "resets_at": "2027-02-01T00:00:00.000Z",
            "window": None,
        },
    }
    _stub_credits(monkeypatch, payload)
    _resolved_key(monkeypatch, "sk-plus")

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [("Monthly", 25.0)]
    assert snapshot.windows[0].reset_at == datetime(2027, 2, 1, 0, 0, 0, tzinfo=UTC)
    assert snapshot.details == ()


def test_ai_gateway_credits_only_payload_returns_detail_without_windows(ai_gateway_profile, monkeypatch):
    """No Token Pass, positive balance: the credits line is the whole snapshot."""
    from agent.account_usage import fetch_account_usage

    _stub_credits(monkeypatch, {"balance": "4.60", "total_used": "3.00", "token_pass": None})
    _resolved_key(monkeypatch, "sk-credits")

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None
    assert snapshot.windows == ()
    assert snapshot.details == ("AI Gateway credits: $4.60",)
    assert snapshot.available


def test_ai_gateway_zero_balance_without_token_pass_has_no_windows_or_details(ai_gateway_profile, monkeypatch):
    from agent.account_usage import fetch_account_usage

    _stub_credits(monkeypatch, {"balance": "0", "total_used": "0", "token_pass": None})
    _resolved_key(monkeypatch, "sk-empty")

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None
    assert snapshot.windows == ()
    assert snapshot.details == ()
    assert not snapshot.available


def test_ai_gateway_fresh_token_pass_reports_zero_percent_windows(ai_gateway_profile, monkeypatch):
    """A fresh plan may send numeric ``used: 0`` and ``resets_at: null``: still a 0% window."""
    from agent.account_usage import fetch_account_usage

    payload = {
        "balance": 0,
        "total_used": 0,
        "token_pass": {
            "granted": 5,
            "remaining": 5,
            "resets_at": None,
            "window": {"limit": 1, "used": 0, "started_at": None, "resets_at": None},
        },
    }
    _stub_credits(monkeypatch, payload)
    _resolved_key(monkeypatch, "sk-fresh")

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [
        ("5-hour window", 0.0), ("Monthly", 0.0)]
    assert [w.reset_at for w in snapshot.windows] == [None, None]
    assert snapshot.details == ()


@pytest.mark.parametrize("payload", [
    {"balance": "not-a-number",
     "token_pass": {"granted": "five", "remaining": "1",
                    "window": {"limit": "zero", "used": "0.5", "resets_at": "not-a-date"}}},
    {"balance": None,
     "token_pass": {"granted": "5", "remaining": None,
                    "window": {"limit": "0", "used": "0.5", "resets_at": ""}}},
    {"balance": "NaN", "token_pass": {"granted": "Infinity", "remaining": "1"}},
    {"balance": True, "token_pass": {"window": "no-window", "granted": "0", "remaining": "0"}},
    {"balance": "", "token_pass": []},
    {},
])
def test_ai_gateway_malformed_values_are_skipped_without_raising(ai_gateway_profile, monkeypatch, payload):
    from agent.account_usage import fetch_account_usage

    _stub_credits(monkeypatch, payload)
    _resolved_key(monkeypatch, "sk-malformed")

    snapshot = fetch_account_usage("ai-gateway")

    assert snapshot is not None
    assert snapshot.windows == ()
    assert snapshot.details == ()


def test_ai_gateway_usage_never_coerces_a_command_key_or_resolves_an_ambient_replacement(
    ai_gateway_profile, monkeypatch
):
    from agent.account_usage import fetch_account_usage
    from agent.command_token_source import CommandTokenSource

    conversions = []

    class EmptyKey(CommandTokenSource):
        def __str__(self):
            conversions.append(True)
            return ""

    key = EmptyKey("synthetic-never-run")
    monkeypatch.setattr("agent.command_token_source._mint", lambda *a: pytest.fail("unexpected mint"))
    monkeypatch.setattr("httpx.Client.get", lambda *a, **kw: pytest.fail("unexpected request"))
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider",
                        lambda **kw: pytest.fail("ambient credential lookup"))
    assert fetch_account_usage(ai_gateway_profile.name, api_key=key) is None
    assert ai_gateway_profile.fetch_account_usage(api_key=key) is None
    assert ai_gateway_profile.fetch_account_usage(api_key=lambda: "sk-test") is None
    monkeypatch.setattr("hermes_cli.runtime_provider.resolve_runtime_provider", lambda **kw: {"api_key": key})
    assert ai_gateway_profile.fetch_account_usage() is None
    assert not conversions
