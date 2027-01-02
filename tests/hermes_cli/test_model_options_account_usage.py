"""The model picker shows subscription usage before the wall, without ever waiting on a usage API.

Usage windows come from the provider's API, so ``model.options`` must read them from cache and
refresh in the background: a slow or hung usage endpoint can't be allowed to stall the picker.
"""

import threading
from datetime import datetime, timedelta, timezone, UTC

from agent import account_usage
from agent import account_usage_cache as cache
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from agent.account_usage_cache import cached_account_usage
from hermes_cli.inventory import build_model_options_payload, load_picker_context
from hermes_cli.model_picker_usage import wire_usage_details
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

    def slow_usage_api(_base_url, _api_key, _attempt):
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


def test_wire_usage_details_trims_dedupes_and_bounds():
    snapshot = AccountUsageSnapshot(
        provider="ai-gateway", source="test", fetched_at=datetime.now(UTC),
        details=(" AI Gateway credits: $4.60 ", "AI Gateway credits: $4.60", "", 42, "x" * 500,
                 *tuple(f"line {i}" for i in range(12))),
    )

    details = wire_usage_details(snapshot)

    assert details[0] == "AI Gateway credits: $4.60"
    assert details[1] == "x" * 200
    assert len(details) == 10
    assert all(isinstance(line, str) and 0 < len(line) <= 200 for line in details)
    assert wire_usage_details(None) == []


def _ai_gateway_usage_row(monkeypatch, snapshot):
    """Run ``_apply_usage`` on an AI Gateway row with *snapshot* as the cached reading."""
    from hermes_cli.inventory import _apply_usage

    monkeypatch.setattr("hermes_cli.auth.read_credential_pool", dict)
    monkeypatch.setattr(cache, "cached_account_usage", lambda *a, **kw: snapshot)
    monkeypatch.setattr(cache, "last_known_account_usage", lambda *a, **kw: None)
    monkeypatch.setattr(cache, "refresh_account_usage_async", lambda *a, **kw: [])
    monkeypatch.setattr(cache, "refresh_account_usage_entries_async", lambda *a, **kw: [])
    row: dict = {"slug": "ai-gateway", "authenticated": True}
    _apply_usage([row])
    return row


def test_model_options_provider_row_carries_usage_details(monkeypatch):
    from tui_gateway.contracts.config_free_tier_control import ProviderUsage

    snapshot = AccountUsageSnapshot(
        provider="ai-gateway", source="vercel_credits_api", fetched_at=datetime.now(UTC),
        windows=(AccountUsageWindow(label="5-hour window", used_percent=25.0),),
        details=("AI Gateway credits: $38.57",),
    )

    row = _ai_gateway_usage_row(monkeypatch, snapshot)

    assert [(w["label"], w["used_percent"]) for w in row["usage"]["windows"]] == [
        ("5-hour window", 25.0)]
    assert row["usage"]["details"] == ["AI Gateway credits: $38.57"]
    ProviderUsage.model_validate(row["usage"])


def test_model_options_provider_row_shows_details_without_windows(monkeypatch):
    snapshot = AccountUsageSnapshot(
        provider="ai-gateway", source="vercel_credits_api", fetched_at=datetime.now(UTC),
        details=("AI Gateway credits: $4.60",),
    )

    row = _ai_gateway_usage_row(monkeypatch, snapshot)

    assert row["usage"] == {"windows": [], "details": ["AI Gateway credits: $4.60"]}


def test_model_options_provider_row_omits_details_when_snapshot_has_none(monkeypatch):
    snapshot = AccountUsageSnapshot(
        provider="ai-gateway", source="vercel_credits_api", fetched_at=datetime.now(UTC),
        windows=(AccountUsageWindow(label="Monthly", used_percent=50.0),),
    )

    row = _ai_gateway_usage_row(monkeypatch, snapshot)

    assert set(row["usage"]) == {"windows"}


def _fresh_ai_gateway_cache(monkeypatch, tmp_path):
    from hermes_cli.inventory import _apply_usage

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("AI_GATEWAY_API_KEY", "sk-test")
    for table in ("_snapshots", "_started", "_last_try", "_failed", "_rate_limited_until"):
        monkeypatch.setattr(cache, table, {}, raising=False)
    monkeypatch.setattr("hermes_cli.auth.read_credential_pool", dict)
    monkeypatch.setattr(cache, "refresh_account_usage_async", lambda *a, **kw: [])
    monkeypatch.setattr(cache, "refresh_account_usage_entries_async", lambda *a, **kw: [])
    return _apply_usage


def test_details_only_usage_snapshot_is_cached_and_reaches_model_options(monkeypatch, tmp_path):
    """A credits-only snapshot is a real reading: stored, then wired as ``usage.details``."""
    apply_usage = _fresh_ai_gateway_cache(monkeypatch, tmp_path)
    snapshot = AccountUsageSnapshot(
        provider="ai-gateway", source="vercel_credits_api", fetched_at=datetime.now(UTC),
        details=("AI Gateway credits: $4.60",),
    )

    cache.remember_account_usage("ai-gateway", snapshot)

    assert cache.cached_account_usage("ai-gateway") is snapshot
    row: dict = {"slug": "ai-gateway", "authenticated": True}
    apply_usage([row])
    assert row["usage"] == {"windows": [], "details": ["AI Gateway credits: $4.60"]}


def test_details_only_background_refresh_is_stored_and_not_marked_failed(monkeypatch, tmp_path):
    from providers import get_provider_profile

    _fresh_ai_gateway_cache(monkeypatch, tmp_path)
    profile = get_provider_profile("ai-gateway")
    snapshot = AccountUsageSnapshot(
        provider="ai-gateway", source="vercel_credits_api", fetched_at=datetime.now(UTC),
        details=("AI Gateway credits: $4.60",),
    )
    monkeypatch.setattr(profile, "fetch_account_usage", lambda *, base_url=None, api_key=None: snapshot)
    key = cache._reading_key("ai-gateway")

    cache._refresh_claimed("ai-gateway", key)

    assert cache.cached_account_usage("ai-gateway") is snapshot
    assert key not in cache._failed
    assert not cache.account_usage_refresh_failed("ai-gateway")


def test_empty_or_unavailable_usage_snapshot_is_not_cached(monkeypatch, tmp_path):
    _fresh_ai_gateway_cache(monkeypatch, tmp_path)
    empty = AccountUsageSnapshot(provider="ai-gateway", source="test", fetched_at=datetime.now(UTC))
    unavailable = AccountUsageSnapshot(
        provider="ai-gateway", source="test", fetched_at=datetime.now(UTC),
        details=("AI Gateway credits: $4.60",), unavailable_reason="Rate limited; retry after 2m",
    )

    cache.remember_account_usage("ai-gateway", empty)
    cache.remember_account_usage("ai-gateway", unavailable)

    assert cache.cached_account_usage("ai-gateway") is None
