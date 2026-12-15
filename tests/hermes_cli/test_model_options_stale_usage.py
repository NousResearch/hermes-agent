"""A throttled usage endpoint shows a dated last reading, never a live gauge or nothing.

Real path: a single-account provider with its credential in ``auth.json`` on disk, the picker's
background refresh (``agent.account_usage_cache.refresh_account_usage_async`` →
``agent.account_usage.fetch_account_usage``) and the catalog row builder
(``hermes_cli/inventory.py::_apply_usage``). Only the provider's usage fetcher is replaced: it
answers, then answers HTTP 429 with ``retry-after`` the way a throttled usage endpoint does.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from agent import account_usage
from agent import account_usage_cache as cache
from agent.account_usage import AccountUsageSnapshot, AccountUsageWindow
from hermes_cli.inventory import _apply_usage


@pytest.fixture(autouse=True)
def _fresh_cache():
    tables = [getattr(cache, name) for name in ("_snapshots", "_started", "_last_try", "_failed",
                                                "_rate_limited_until", "_logins") if hasattr(cache, name)]
    for table in tables:
        table.clear()
    yield
    for worker in __import__("threading").enumerate():
        if "hermes-account-usage-refresh" in worker.name:
            worker.join(10)
    for table in tables:
        table.clear()


def _login(home, token: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    entry = {"id": "c1", "label": "c1", "auth_type": "api_key", "priority": 0, "source": "manual",
             "access_token": token}
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": [entry]}}),
                                    encoding="utf-8")


def _answers(monkeypatch, answer) -> None:
    def fetcher(_base_url, _api_key):
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter", fetcher)


def _good(used: float) -> AccountUsageSnapshot:
    return AccountUsageSnapshot(
        provider="openrouter", source="test", fetched_at=datetime.now(UTC),
        windows=(AccountUsageWindow(label="Session", used_percent=used,
                                    reset_at=datetime.now(UTC) + timedelta(hours=3)),))


def _throttled() -> httpx.HTTPStatusError:
    request = httpx.Request("GET", "https://usage.invalid/")
    response = httpx.Response(429, request=request, headers={"retry-after": "600"})
    return httpx.HTTPStatusError("429", request=request, response=response)


def _refresh() -> None:
    cache._last_try.clear()
    getattr(cache, "_rate_limited_until", {}).clear()
    for worker in cache.refresh_account_usage_async(["openrouter"]):
        worker.join(10)


def _row_usage():
    row = {"slug": "openrouter", "name": "OpenRouter", "models": ["m"], "authenticated": True}
    _apply_usage([row])
    return row.get("usage")


def test_throttled_refresh_shows_last_reading_with_its_age_and_retry_until_the_age_bound(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _login(tmp_path / "home", "tok-a")
    _answers(monkeypatch, _good(20.0))
    _refresh()
    assert _row_usage()["windows"][0]["used_percent"] == 20.0

    _answers(monkeypatch, _throttled())
    _refresh()
    usage = _row_usage()

    # Not a live gauge: the live windows are empty and the reading is a dated reference.
    assert usage["windows"] == []
    last = usage["last_known"]
    assert last["reason"] == "throttled"
    assert last["windows"][0]["used_percent"] == 20.0
    assert datetime.now(UTC) - datetime.fromisoformat(last["as_of"]) < timedelta(minutes=1)
    # Clients drop the reading at its bound without waiting for a new catalog.
    assert datetime.fromisoformat(last["expires_at"]) - datetime.fromisoformat(last["as_of"]) == timedelta(
        seconds=cache.LAST_KNOWN_MAX_AGE_S)
    # The endpoint asked for 10 minutes; no retry is promised before then.
    assert datetime.fromisoformat(last["retry_at"]) - datetime.now(UTC) > timedelta(minutes=9)

    # Past the bound, the old reading is dropped rather than shown at any age.
    key = cache._key("openrouter")
    old = cache._snapshots[key]
    cache._snapshots[key] = dataclasses.replace(
        old, fetched_at=old.fetched_at - timedelta(hours=6, minutes=1))
    assert _row_usage() is None


def test_switching_login_drops_the_prior_accounts_reading_at_once(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    _login(tmp_path / "home", "tok-a")
    _answers(monkeypatch, _good(20.0))
    _refresh()
    assert _row_usage()["windows"][0]["used_percent"] == 20.0

    # A different account signs in; its first usage read has not landed (throttled).
    _login(tmp_path / "home", "tok-b")
    _answers(monkeypatch, _throttled())

    assert _row_usage() is None
    _refresh()
    assert _row_usage() is None

def test_explicitly_unknown_login_never_adopts_new_account(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _login(tmp_path, "new-account")
    cache.remember_account_usage("openrouter", _good(92), login_id=None)
    assert cache.cached_account_usage("openrouter") is None


def test_offsetless_plugin_window_survives_throttle(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _login(tmp_path, "tok-a")
    good = _good(23)
    assert good.windows[0].reset_at is not None
    window = dataclasses.replace(good.windows[0], reset_at=good.windows[0].reset_at.replace(tzinfo=None))
    _answers(monkeypatch, dataclasses.replace(good, windows=(window,)))
    _refresh()
    _answers(monkeypatch, _throttled())
    _refresh()
    reset = _row_usage()["last_known"]["windows"][0]["resets_at"]
    assert datetime.fromisoformat(reset).tzinfo is not None

def test_direct_throttle_dates_the_gauge_and_survives_adding_a_sibling(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _login(tmp_path, "tok-a")
    _answers(monkeypatch, _good(92))
    _refresh()
    _answers(monkeypatch, _throttled())
    account_usage.fetch_account_usage("openrouter")
    assert _row_usage()["last_known"]["reason"] == "throttled"

    auth = json.loads((tmp_path / "auth.json").read_text())
    entries = auth["credential_pool"]["openrouter"]
    entries.append(dict(entries[0], id="c2", label="c2", access_token="tok-b", priority=1))
    (tmp_path / "auth.json").write_text(json.dumps(auth))
    calls = []
    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter", lambda _, token: calls.append(token))
    _row_usage()
    for worker in __import__("threading").enumerate():
        if worker.name == "hermes-account-usage-refresh":
            worker.join(10)
    assert calls == ["tok-b"]

def test_new_login_does_not_inherit_previous_accounts_throttle(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _login(tmp_path, "tok-a")
    _answers(monkeypatch, _throttled())
    _refresh()
    _login(tmp_path, "tok-b")
    _answers(monkeypatch, _good(23))
    for worker in cache.refresh_account_usage_async(["openrouter"]):
        worker.join(10)
    assert _row_usage()["windows"][0]["used_percent"] == 23
