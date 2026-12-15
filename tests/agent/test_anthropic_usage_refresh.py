"""Inventory must not repeatedly poll a forbidden Anthropic usage credential."""

import httpx
import pytest

from agent import account_usage as usage, account_usage_cache as cache


@pytest.mark.parametrize("pooled", [False, True])
def test_forbidden_inventory_read_spares_manual_and_replacement(monkeypatch, tmp_path, pooled):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    seen = []
    denied = True

    def get(url, headers, *, timeout):
        seen.append(headers["Authorization"])
        if denied:
            httpx.Response(403, request=httpx.Request("GET", url)).raise_for_status()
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
    poll("cc-first")
    assert seen == ["Bearer cc-first"]
    poll("cc-next")
    assert seen == ["Bearer cc-first", "Bearer cc-next"]
    denied = False
    snapshot = usage.fetch_account_usage("anthropic", api_key="cc-next")
    assert snapshot and snapshot.windows
    poll("cc-next")
    assert seen == ["Bearer cc-first"] + ["Bearer cc-next"] * 3


def test_inventory_forbidden_is_profile_local_and_expires(monkeypatch, tmp_path):
    from types import SimpleNamespace

    seen = []

    def get(url, headers, *, timeout):
        seen.append(now)
        httpx.Response(403, request=httpx.Request("GET", url)).raise_for_status()

    monkeypatch.setattr(usage, "_get_json", get)
    monkeypatch.setattr(usage, "time", SimpleNamespace(monotonic=lambda: now))
    monkeypatch.setattr(cache, "REFRESH_AFTER_S", 0)
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-shared")
    for profile, now in [("a", 1000), ("b", 1130), ("a", 4599), ("a", 4600)]:
        monkeypatch.setenv("HERMES_HOME", str(tmp_path / profile))
        for worker in cache.refresh_account_usage_async(["anthropic"]):
            worker.join(5)
            assert not worker.is_alive()
    assert seen == [1000, 1130, 4600]
