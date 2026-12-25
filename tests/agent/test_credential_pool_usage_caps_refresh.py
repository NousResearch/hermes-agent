"""Soft usage caps read the usage endpoint off the request path: a slow or failing read never holds
up a request and never makes a capped login look free."""
import threading
import time
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from agent import account_usage
from agent import credential_pool_usage_caps as caps

WEEK = float(int(time.time()) + 3 * 86400)


@pytest.fixture(autouse=True)
def _state(monkeypatch):
    monkeypatch.setattr(caps, "_cache", {})
    monkeypatch.setattr(caps, "_failed_at", {}, raising=False)
    monkeypatch.setattr(caps, "_refreshing", {}, raising=False)


def _entry():
    return SimpleNamespace(id="row-main", label="main", access_token="fixture-access-main", runtime_api_key="")


def _snapshot(used):
    window = SimpleNamespace(label="Current week", used_percent=used,
                             reset_at=datetime.fromtimestamp(WEEK, tz=UTC))
    return SimpleNamespace(windows=[window])


def _settle():
    for thread in list(getattr(caps, "_refreshing", {}).values()):
        thread.join(5)


def test_a_slow_usage_endpoint_never_holds_up_the_check(monkeypatch):
    release = threading.Event()

    def slow(api_key=None):
        release.wait(5)
        return _snapshot(90.0)

    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage", slow)
    started = time.monotonic()
    assert caps.read_usage(_entry()) is None
    assert time.monotonic() - started < 1.0
    release.set()
    _settle()
    assert caps.read_usage(_entry()) == {"seven_day": (90.0, WEEK)}


def test_a_failed_read_keeps_the_last_reading_until_its_window_resets_and_backs_off(monkeypatch):
    calls = []

    def down(api_key=None):
        calls.append(api_key)
        raise OSError("usage endpoint unreachable")

    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage", down)
    caps._cache["row-main"] = (time.time() - 3600, {"seven_day": (90.0, WEEK)})
    assert caps.read_usage(_entry()) == {"seven_day": (90.0, WEEK)}
    _settle()
    assert caps.read_usage(_entry()) == {"seven_day": (90.0, WEEK)}
    _settle()
    assert len(calls) == 1


def test_concurrent_checks_start_one_usage_read_per_login(monkeypatch):
    calls, release = [], threading.Event()

    def slow(api_key=None):
        calls.append(api_key)
        release.wait(5)
        return _snapshot(10.0)

    monkeypatch.setattr(account_usage, "_fetch_anthropic_account_usage", slow)
    threads = [threading.Thread(target=caps.read_usage, args=(_entry(),), daemon=True) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:  # read_usage answers from the cache, so every caller returns before the read does
        thread.join(10)
        assert not thread.is_alive()
    release.set()
    _settle()
    assert len(calls) == 1
