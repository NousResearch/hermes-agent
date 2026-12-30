"""Grok subscription usage: the billing payload, the request it takes, and that a read changes nothing."""

from __future__ import annotations

import json
from datetime import datetime, UTC

import httpx
import pytest

from agent import account_usage
from agent.account_usage import fetch_account_usage

_URL = "https://cli-chat-proxy.grok.com/v1/billing?format=credits"
_PAYLOAD = {"config": {
    "currentPeriod": {"type": "USAGE_PERIOD_TYPE_WEEKLY", "start": "2030-01-01T04:50:50+00:00",
                      "end": "2030-01-08T04:50:50+00:00"},
    "creditUsagePercent": 1.0,
    "productUsage": [{"product": "Api", "usagePercent": 1.0}, {"product": "GrokChat"}],
}}


@pytest.fixture
def requests(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen = []

    def get(url, headers, *, timeout):
        seen.append((url, headers))
        return _PAYLOAD

    monkeypatch.setattr(account_usage, "_get_json", get)
    return seen


def _store(tmp_path, *tokens):
    rows = [{"id": token, "label": token, "priority": i, "source": "manual:device_code", "auth_type": "oauth",
             "access_token": token, "refresh_token": f"refresh-{token}", "base_url": "https://api.x.ai/v1"}
            for i, token in enumerate(tokens)]
    path = tmp_path / "auth.json"
    path.write_text(json.dumps({"version": 1, "providers": {}, "credential_pool": {"xai-oauth": rows}}), encoding="utf-8")
    return path


def test_explicit_login_reads_the_weekly_allowance_from_xai_only(requests):
    snapshot = fetch_account_usage("xai-oauth", base_url="https://mirror.example/v1", api_key="login-b")

    assert snapshot is not None
    [window] = snapshot.windows
    assert (window.label, window.used_percent, window.scope) == ("Weekly", 1.0, "account")
    assert window.reset_at == datetime(2030, 1, 8, 4, 50, 50, tzinfo=UTC)
    assert snapshot.details == ("Api: 1% used",)
    [(url, headers)] = requests
    assert url == _URL
    assert headers["Authorization"] == "Bearer login-b"
    assert headers["X-XAI-Token-Auth"] == "xai-grok-cli"


def test_pool_only_login_is_read_and_left_as_it_was(requests, monkeypatch, tmp_path):
    monkeypatch.setattr("hermes_cli.auth._refresh_xai_oauth_tokens",
                        lambda *a, **kw: pytest.fail("a usage read must not refresh the login"))
    path = _store(tmp_path, "login-a")

    assert fetch_account_usage("xai-oauth") is not None
    assert requests[0][1]["Authorization"] == "Bearer login-a"
    [row] = json.loads(path.read_text(encoding="utf-8"))["credential_pool"]["xai-oauth"]
    assert (row["access_token"], row["refresh_token"]) == ("login-a", "refresh-login-a")


def test_no_login_makes_no_request(requests):
    assert fetch_account_usage("xai-oauth") is None
    assert requests == []


@pytest.mark.parametrize("payload", [{}, {"config": {}}, {"config": {"creditUsagePercent": None}}])
def test_a_payload_without_a_figure_claims_none(requests, monkeypatch, payload):
    monkeypatch.setattr(account_usage, "_get_json", lambda *a, **kw: payload)
    snapshot = fetch_account_usage("xai-oauth", api_key="login-a")
    assert snapshot is not None and snapshot.windows == ()


def test_a_rejected_login_reports_nothing(requests, monkeypatch):
    def reject(url, headers, *, timeout):
        request = httpx.Request("GET", url)
        raise httpx.HTTPStatusError("401", request=request, response=httpx.Response(401, request=request))

    monkeypatch.setattr(account_usage, "_get_json", reject)
    assert fetch_account_usage("xai-oauth", api_key="login-a", read_only=True) is None


def test_every_pooled_login_gets_its_own_row_in_the_model_list(requests, monkeypatch, tmp_path):
    from agent import account_usage_cache as cache
    from hermes_cli.inventory import _apply_usage

    cache._snapshots.clear()
    cache._last_try.clear()
    _store(tmp_path, "login-a", "login-b")

    def get(url, headers, *, timeout):
        used = 10.0 if headers["Authorization"].endswith("login-a") else 100.0
        return {"config": {**_PAYLOAD["config"], "creditUsagePercent": used}}

    monkeypatch.setattr(account_usage, "_get_json", get)

    def accounts():
        row: dict = {"slug": "xai-oauth", "name": "Grok", "authenticated": True, "models": ["grok-4.3"]}
        _apply_usage([row])
        return row["usage"]["accounts"]

    assert [a["state"] for a in accounts()] == ["unknown", "unknown"]
    import threading
    for worker in threading.enumerate():
        if worker.name.startswith("hermes-account-usage"):
            worker.join(10)
    assert [(a["label"], a["state"], a["windows"][0]["used_percent"]) for a in accounts()] == [
        ("login-a", "ready", 10.0), ("login-b", "limited", 100.0)]
