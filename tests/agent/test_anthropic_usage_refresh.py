"""Inventory must not repeatedly poll a forbidden Anthropic usage credential."""

import threading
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


@pytest.mark.parametrize(("late", "early", "blocked"), [("scope", "ok", False), ("ok", "scope", True)])
def test_a_late_background_response_does_not_undo_a_newer_manual_outcome(monkeypatch, tmp_path, late, early, blocked):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-race")
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    started, release = threading.Event(), threading.Event()
    seen = []

    def get(url, headers, *, timeout):
        background = threading.current_thread().name == "hermes-account-usage-refresh"
        seen.append("background" if background else "manual")
        if background:
            started.set()
            assert release.wait(5)
        if (late if background else early) == "scope":
            error = {"details": {"error_code": "oauth_scope_insufficient"}}
            httpx.Response(403, json={"error": error}, request=httpx.Request("GET", url)).raise_for_status()
        return {"seven_day": {"utilization": 49}}

    monkeypatch.setattr(usage, "_get_json", get)
    workers = cache.refresh_account_usage_async(["anthropic"])
    assert workers and started.wait(5)
    usage.fetch_account_usage("anthropic", api_key="cc-race")  # starts later, answers first
    release.set()
    for worker in workers:
        worker.join(5)
        assert not worker.is_alive()
    _poll_inventory()
    assert seen == ["background", "manual"] + ([] if blocked else ["background"])


def test_generic_pause_counts_from_the_refusal_not_the_request(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-slow")
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    now = 1000.0
    monkeypatch.setattr(usage, "time", SimpleNamespace(monotonic=lambda: now))
    seen = []

    def get(url, headers, *, timeout):
        nonlocal now
        seen.append(now)
        now += 12  # the refusal arrives 12 s after the request was sent
        httpx.Response(403, request=httpx.Request("GET", url)).raise_for_status()

    monkeypatch.setattr(usage, "_get_json", get)
    _poll_inventory()
    for now in (1012 + 3599, 1012 + 3600):
        _poll_inventory()
    assert seen == [1000, 4612]
