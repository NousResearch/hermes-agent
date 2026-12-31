"""Anthropic usage 429s (#160978): ``retry-after`` is honoured, and the failure is
reported as a rate limit — not as "no credential is configured"."""

import email.utils
import time
from datetime import datetime, timedelta, timezone, UTC

import httpx
import pytest

import agent.account_usage_cache as cache
from agent.account_usage import (
    AccountUsageSnapshot,
    AccountUsageWindow,
    fetch_account_usage,
    render_account_usage_lines,
)

_FAKE_OAUTH = "sk-ant-oat01-fake-token"


class _429Client:
    """httpx.Client stand-in answering every GET with the configured 429."""

    def __init__(self, retry_after=None, status=429):
        self._retry_after = retry_after
        self._status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers=None):
        headers = (
            {} if self._retry_after is None else {"retry-after": self._retry_after}
        )
        response = httpx.Response(
            self._status, headers=headers, request=httpx.Request("GET", url)
        )
        response.raise_for_status()
        return response.json()


@pytest.fixture(autouse=True)
def _isolated_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    tables = [cache._snapshots, cache._started, cache._last_try, cache._inflight, cache._failed]
    if hasattr(cache, "_rate_limited_until"):
        tables.append(cache._rate_limited_until)
    for table in tables:
        table.clear()
    yield
    for table in tables:
        table.clear()


def _fake_429(monkeypatch, retry_after="288", status=429):
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=15.0: _429Client(retry_after, status),
    )


def test_anthropic_429_reports_rate_limit_and_holds_refresh_until_retry_after(
    monkeypatch,
):
    """The 429 becomes an honest unavailable snapshot; the picker does not re-poll
    inside the retry-after window, and the last good snapshot stays cached."""
    monkeypatch.setenv("ANTHROPIC_TOKEN", _FAKE_OAUTH)
    good = AccountUsageSnapshot(
        provider="anthropic",
        source="oauth_usage_api",
        fetched_at=datetime.now(UTC),
        windows=(AccountUsageWindow(label="Current session", used_percent=30.0),),
    )
    cache.remember_account_usage("anthropic", good)
    _fake_429(monkeypatch, "288")

    snapshot = fetch_account_usage("anthropic", api_key=_FAKE_OAUTH)

    assert snapshot is not None
    assert snapshot.windows == ()
    assert "Rate limited" in (snapshot.unavailable_reason or "")
    assert "in 4m" in (snapshot.unavailable_reason or ""), snapshot.unavailable_reason
    assert any("Rate limited" in line for line in render_account_usage_lines(snapshot))
    # The failed fetch must not blank the gauge the picker was showing.
    assert cache.cached_account_usage("anthropic") is good

    key = cache._key("anthropic")
    now = time.monotonic()
    assert cache._claim_refresh(key, now + 130) is False, (
        "a re-poll inside retry-after would restart the provider's penalty clock"
    )
    assert cache._claim_refresh(key, now + 300) is True


def test_anthropic_429_retry_after_accepts_http_date_and_defaults_when_absent(
    monkeypatch,
):
    future = email.utils.format_datetime(datetime.now(UTC) + timedelta(seconds=300))
    _fake_429(monkeypatch, future)
    snapshot = fetch_account_usage("anthropic", api_key=_FAKE_OAUTH)
    assert snapshot is not None and "Rate limited" in (
        snapshot.unavailable_reason or ""
    )
    key = cache._key("anthropic")
    now = time.monotonic()
    assert cache._claim_refresh(key, now + 240) is False

    cache._rate_limited_until.clear()  # independent response with no prior deadline
    _fake_429(monkeypatch, None)
    snapshot = fetch_account_usage("anthropic", api_key=_FAKE_OAUTH)
    assert snapshot is not None and "Rate limited" in (
        snapshot.unavailable_reason or ""
    )
    now = time.monotonic()
    assert cache._claim_refresh(key, now + 60) is False, (
        "without a header the refresh interval is the fallback deadline"
    )
    assert cache._claim_refresh(key, now + 130) is True


def test_anthropic_non_429_errors_still_return_none(monkeypatch):
    _fake_429(monkeypatch, "288", status=500)
    assert fetch_account_usage("anthropic", api_key=_FAKE_OAUTH) is None
    assert getattr(cache, "_rate_limited_until", {}) == {}


def test_per_credential_429_blocks_both_the_account_and_the_legacy_slot(monkeypatch):
    """A pooled read carries the resolved URL; the deadline still lands on the keys the
    background claims use (the native endpoint and identity), for the whole retry-after."""
    _fake_429(monkeypatch, "600")
    snapshot = fetch_account_usage(
        "anthropic", base_url="https://api.anthropic.com", api_key=_FAKE_OAUTH,
        identity_id="acct-1",
    )
    assert snapshot is not None and "Rate limited" in (
        snapshot.unavailable_reason or ""
    )
    now = time.monotonic()
    assert cache._claim_refresh(cache._key("anthropic", "acct-1"), now + 130) is False
    assert cache._claim_refresh(cache._key("anthropic"), now + 130) is False
    assert cache._claim_refresh(cache._key("anthropic", "acct-1"), now + 610) is True

def test_openrouter_quota_429_is_not_a_successful_credits_only_read(monkeypatch):
    def response(_client, url, headers):
        return httpx.Response(429 if url.endswith("/key") else 200, request=httpx.Request("GET", url),
                              headers={"retry-after": "600"}, json={"data": {"total_credits": 10}})

    monkeypatch.setattr(httpx.Client, "get", response)
    snapshot = fetch_account_usage("openrouter", api_key="fake-key", base_url="https://usage.invalid")
    assert snapshot is not None and "Rate limited" in (snapshot.unavailable_reason or "")
    assert not cache._claim_refresh(cache._key("openrouter", base_url="https://usage.invalid"), time.monotonic() + 590)
    assert cache._claim_refresh(cache._key("openrouter"), time.monotonic() + 590)


def test_shorter_response_cannot_shorten_outstanding_deadline():
    cache.note_rate_limited("anthropic", 600, identity_id="A")
    cache.note_rate_limited("anthropic", 120, identity_id="B")
    now = time.monotonic() + 240
    assert not cache._claim_refresh(cache._key("anthropic"), now)
    assert cache._claim_refresh(cache._key("anthropic", "B"), now)


@pytest.mark.parametrize("delay", ["99999999999999", "1e999"])
def test_unrepresentable_retry_after_uses_normal_cooldown(monkeypatch, delay):
    _fake_429(monkeypatch, delay)
    snapshot = fetch_account_usage("anthropic", api_key=_FAKE_OAUTH)
    assert snapshot is not None and "Rate limited" in (snapshot.unavailable_reason or "")
    now = time.monotonic()
    assert not cache._claim_refresh(cache._key("anthropic"), now + 60)
    assert cache._claim_refresh(cache._key("anthropic"), now + 130)


def test_broken_worker_does_not_strand_the_remaining_accounts(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("worker failed")

    monkeypatch.setattr("agent.account_usage.fetch_account_usage", broken)
    requests = [{"provider": "anthropic", "identity_id": name, "api_key": name} for name in ("A", "B")]
    for request in requests:
        assert cache._claim_refresh(cache._key("anthropic", request["identity_id"]), time.monotonic())
    with pytest.raises(RuntimeError, match="worker failed"):
        cache._refresh_entries(requests)
    assert not cache._inflight


@pytest.mark.parametrize("status", [429, 503])
def test_rotated_usage_failure_belongs_only_to_the_final_request(monkeypatch, status):
    from agent import account_usage as usage

    a, b = _FAKE_OAUTH + "A", _FAKE_OAUTH + "B"
    current = [a]
    calls = []
    monkeypatch.setattr(cache, "_login_id", lambda slug: cache._token_identity(slug, current[0]))
    monkeypatch.setattr(usage, "resolve_anthropic_token", lambda: a)
    monkeypatch.setattr(usage, "_refresh_anthropic_usage_token", lambda _: b)

    def request(token):
        calls.append(token[-1])
        if len(calls) == 1:
            return {"five_hour": {"utilization": 0.23}}
        current[0] = b
        return _429Client("600", 401 if token == a else status).get("https://usage.invalid")

    monkeypatch.setattr(usage, "_get_anthropic_usage_payload", request)
    good = fetch_account_usage("anthropic", api_key=b)
    for worker in cache.refresh_account_usage_async(["anthropic"]):
        worker.join(10)
    assert calls == ["B", "A", "B"]
    dated = cache.last_known_account_usage("anthropic", cache.cached_account_usage("anthropic"))
    assert dated and dated.snapshot is good and dated.snapshot.windows[0].used_percent == 23
    assert dated.reason == ("throttled" if status == 429 else "failed")
    assert cache.refresh_account_usage_async(["anthropic"]) == []
    first = cache._key("anthropic", cache._token_identity("anthropic", a))
    assert first not in cache._failed and first not in cache._rate_limited_until
    assert cache._claim_refresh(first, time.monotonic() + 130)


def test_pre_request_refresh_direct_read_throttles_new_login_not_an_ambiguous_slot(monkeypatch):
    from agent import account_usage as usage

    fresh = _FAKE_OAUTH + "B"
    monkeypatch.setattr(cache, "_login_id", lambda _: cache._AMBIGUOUS)
    monkeypatch.setattr(usage, "resolve_anthropic_token", lambda: fresh)
    _fake_429(monkeypatch, "600")
    result = fetch_account_usage("anthropic")
    assert result and not result.windows and fresh not in repr(result)
    key = cache._key("anthropic", cache._token_identity("anthropic", fresh))
    assert key in cache._failed and not cache._claim_refresh(key, time.monotonic() + 590)
    assert cache._claim_refresh(cache._key("anthropic", "unrelated"), time.monotonic())
    assert fresh not in repr(cache._rate_limited_until)
