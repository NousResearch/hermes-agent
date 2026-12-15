"""Inventory must not repeatedly poll a forbidden Anthropic usage credential."""

from types import SimpleNamespace

import httpx
import pytest

from agent import account_usage as usage, account_usage_cache as cache


@pytest.mark.parametrize("pooled", [False, True])
def test_forbidden_inventory_read_spares_manual_and_replacement(monkeypatch, tmp_path, pooled):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    seen = []
    denied = True
    now = 1000.0
    monkeypatch.setattr(usage, "time", SimpleNamespace(monotonic=lambda: now))

    def get(url, headers, *, timeout):
        seen.append(headers["Authorization"])
        if denied:
            error = {"type": "permission_error", "details": {"error_code": "oauth_scope_insufficient"}}
            httpx.Response(403, json={"error": error}, request=httpx.Request("GET", url)).raise_for_status()
        return {"seven_day": {"utilization": 49}}

    monkeypatch.setattr(usage, "_get_json", get)

    def poll(token):
        monkeypatch.setenv("ANTHROPIC_TOKEN", token)
        if pooled:
            threads = cache.refresh_account_usage_entries_async([
                {"provider": "anthropic", "identity_id": "slot", "api_key": token},
            ])
        else:
            threads = cache.refresh_account_usage_async(["anthropic"])
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()

    poll("cc-first")
    now += 86400
    poll("cc-first")
    assert seen == ["Bearer cc-first"]
    poll("cc-next")
    assert seen == ["Bearer cc-first", "Bearer cc-next"]
    denied = False
    snapshot = usage.fetch_account_usage("anthropic", api_key="cc-next")
    assert snapshot and snapshot.windows
    poll("cc-next")
    assert seen == ["Bearer cc-first"] + ["Bearer cc-next"] * 3


@pytest.mark.parametrize("body", [
    b"not json",
    b'{"error":{"type":"permission_error","message":"oauth_scope_insufficient"}}',
    b'{"error":{"details":{"error_code":"oauth_scope_insufficient_other"}}}',
    b'{"error":{"details":null}}',
])
def test_inventory_forbidden_is_profile_local_and_expires(monkeypatch, tmp_path, body):
    seen = []

    def get(url, headers, *, timeout):
        seen.append(now)
        httpx.Response(403, content=body, request=httpx.Request("GET", url)).raise_for_status()

    monkeypatch.setattr(usage, "_get_json", get)
    monkeypatch.setattr(usage, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-shared")
    for profile, now in [("a", 1000), ("b", 1130), ("a", 4599), ("a", 4600)]:
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / profile))
        _poll_inventory()
    assert seen == [1000, 1130, 4600]


def _poll_inventory():
    workers = cache.refresh_account_usage_async(["anthropic"])
    assert workers
    for worker in workers:
        worker.join(5)
        assert not worker.is_alive()


def test_manual_generic_403_does_not_shorten_scope_refusal(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-denied")
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    now = 1000.0
    monkeypatch.setattr(usage, "time", SimpleNamespace(monotonic=lambda: now))
    seen = []

    def get(url, headers, *, timeout):
        seen.append(now)
        error = {"details": {"error_code": "oauth_scope_insufficient"}} if len(seen) == 1 else {}
        httpx.Response(403, json={"error": error}, request=httpx.Request("GET", url)).raise_for_status()

    monkeypatch.setattr(usage, "_get_json", get)
    _poll_inventory()
    now += 10
    assert usage.fetch_account_usage("anthropic", api_key="cc-denied") is None
    assert seen == [1000, 1010]
    now += 3601
    _poll_inventory()
    assert seen == [1000, 1010]


def test_shared_token_success_in_other_profile_does_not_clear_scope_refusal(monkeypatch, tmp_path):
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-shared")
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    seen = []

    def get(url, headers, *, timeout):
        seen.append(profile)
        if profile == "a":
            error = {"details": {"error_code": "oauth_scope_insufficient"}}
            httpx.Response(403, json={"error": error}, request=httpx.Request("GET", url)).raise_for_status()
        return {"seven_day": {"utilization": 49}}

    monkeypatch.setattr(usage, "_get_json", get)
    for profile in ("a", "b", "a"):
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / profile))
        _poll_inventory()
        if profile == "b":
            snapshot = cache.cached_account_usage("anthropic")
            assert snapshot and snapshot.windows
    assert seen == ["a", "b"]
