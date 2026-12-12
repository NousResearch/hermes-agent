"""The model picker shows subscription usage before the wall, without ever waiting on a usage API.

Usage windows come from the provider's API, so ``model.options`` must read them from cache and
refresh in the background: a slow or hung usage endpoint can't be allowed to stall the picker.
"""

import threading
from datetime import datetime, timedelta, timezone, UTC

from agent import account_usage
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from agent.account_usage_cache import cached_account_usage
from hermes_cli.inventory import build_model_options_payload, load_picker_context
from tests.waiting import wait_until


def _snapshot(used: float) -> AccountUsageSnapshot:
    reset = datetime.now(UTC) + timedelta(hours=2)
    return AccountUsageSnapshot(
        provider="openrouter", source="test", fetched_at=datetime.now(UTC),
        windows=(AccountUsageWindow(label="Current session", used_percent=used, reset_at=reset),))


def test_picker_reads_cached_usage_and_refreshes_without_waiting(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key-123")
    release, called, answered = threading.Event(), threading.Event(), threading.Event()
    answers = iter([_snapshot(92.0)])

    def slow_usage_api(_base_url, _api_key):
        called.set()
        release.wait(30)
        answered.set()
        return next(answers)

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter", slow_usage_api)
    ctx = load_picker_context()

    # The usage API answers only after ``release``, so a picker that waited on it could not return
    # before ``answered``. No wall-clock bound: the picker's own cold work (catalogs, credential
    # probes such as ``gh auth token``) takes seconds on a loaded runner and is not this contract.
    first = next(r for r in build_model_options_payload(ctx)["providers"] if r["slug"] == "openrouter")
    assert not answered.is_set(), "the picker waited on the usage API"
    assert "usage" not in first, "nothing cached yet, so nothing to show"
    assert called.wait(30), "opening the picker must start a background usage refresh"

    release.set()
    wait_until(lambda: cached_account_usage("openrouter") is not None, timeout=30,
               what="the background refresh cached the usage snapshot")

    row = next(r for r in build_model_options_payload(ctx)["providers"] if r["slug"] == "openrouter")
    (window,) = row["usage"]["windows"]
    assert window["label"] == "Current session" and window["used_percent"] == 92.0
    assert datetime.fromisoformat(window["resets_at"]) > datetime.now(UTC)

def test_monthly_usage_is_opt_in_single_login_and_normalized(monkeypatch):
    from hermes_cli import auth, inventory

    slug = "google-ai-ultra"
    calls = []
    monkeypatch.setattr(auth, "read_credential_pool", dict)
    reset = datetime.now(UTC) + timedelta(days=10)

    def usage(*args):
        calls.append(1)
        return AccountUsageSnapshot(
            provider=slug, source="test", fetched_at=datetime.now(UTC),
            windows=(AccountUsageWindow("Monthly allowance", 99.9, reset),),
            model_shares=(("model-a", 100.0),), raw={"private": "not on the wire"})

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, slug, usage)
    row: dict = {"slug": slug, "authenticated": True}
    inventory._apply_usage([row])
    assert not calls and row["usage"] == {"on_demand": True}
    ctx = load_picker_context()
    row, = build_model_options_payload(ctx, picker_usage=True)["providers"]
    assert row["usage"]["model_shares"] == [{"model_id": "model-a", "percent": 100.0}]
    assert "private" not in str(row) and len(row["usage"]["windows"]) == 1
    lines = account_usage.account_limit_lines(slug)
    assert "99.9% used" in lines[0] and "0.1% remaining" in lines[0]
    assert sum("[" in line for line in lines) == 1 and "model-a: 100%" in lines[-1]
    monkeypatch.setattr(auth, "read_credential_pool", lambda: {slug: [{}, {}]})
    assert not build_model_options_payload(ctx, picker_usage=True)["providers"]
    assert len(calls) == 2


def test_monthly_usage_requires_finite_percent_on_the_wire(monkeypatch):
    from hermes_cli.model_picker_usage import monthly_usage_payload
    from tui_gateway.contracts.config_free_tier_control import ModelOptionsResult

    slug = "google-ai-ultra"
    monkeypatch.setattr("hermes_cli.auth.read_credential_pool", dict)
    for used in (None, float("nan"), float("inf"), float("-inf"), 0.0):
        snapshot = AccountUsageSnapshot(
            slug, "test", datetime.now(UTC), windows=(AccountUsageWindow("Monthly allowance", used),),
        )
        monkeypatch.setitem(account_usage._USAGE_FETCHERS, slug, lambda *_, snap=snapshot: snap)
        payload = monthly_usage_payload()
        ModelOptionsResult.model_validate(payload)
        usage = payload["providers"][0]["usage"]
        if used == 0.0:
            assert usage["windows"][0]["used_percent"] == 0.0
        else:
            assert usage == {"unavailable": True}
