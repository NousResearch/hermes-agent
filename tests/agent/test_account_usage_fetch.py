import concurrent.futures
import contextvars
import threading
import time
from datetime import datetime, timezone, UTC

import pytest

from agent.account_usage import (
    AccountUsageSnapshot,
    AccountUsageWindow,
    _usage_windows,
    fetch_account_usage,
    render_account_usage_lines,
)
from agent.account_usage_nous import _fetch_portal_account
from agent.billing_usage import fetch_nous_account as _billing_fetch_nous_account
from providers.base import ProviderProfile


class _UsageProfile(ProviderProfile):
    def __init__(self, snapshot=None, error=None, name="plugin-usage"):
        super().__init__(name=name)
        self.snapshot = snapshot
        self.error = error
        self.calls = 0

    def fetch_account_usage(self, *, base_url=None, api_key=None):
        self.calls += 1
        if self.error:
            raise self.error
        return self.snapshot


class _Response:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class _Client:
    def __init__(self, payload):
        self._payload = payload

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url, headers=None):
        return _Response(self._payload)


class _RoutingClient:
    def __init__(self, payloads):
        self._payloads = payloads

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url, headers=None):
        return _Response(self._payloads[url])



class _RecordingClient:
    def __init__(self, payload):
        self._payload = payload
        self.requests = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def get(self, url, headers=None):
        self.requests.append((url, dict(headers or {})))
        return _Response(self._payload)

def test_fetch_account_usage_codex(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_codex_runtime_credentials",
        lambda refresh_if_expiring=True: {
            "provider": "openai-codex",
            "base_url": "https://chatgpt.com/backend-api/codex",
            "api_key": "access-token",
        },
    )
    monkeypatch.setattr(
        "agent.account_usage._read_codex_tokens",
        lambda: {"tokens": {"account_id": "acct_123"}},
    )
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=15.0: _Client(
            {
                "plan_type": "pro",
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 15,
                        "reset_at": 1_900_000_000,
                        "limit_window_seconds": 18000,
                    },
                    "secondary_window": {
                        "used_percent": 40,
                        "reset_at": 1_900_500_000,
                        "limit_window_seconds": 604800,
                    },
                },
                # The backend model types ``balance`` as a string (Codex credits, not dollars).
                "credits": {"has_credits": True, "unlimited": False, "balance": "12.5"},
            }
        ),
    )

    snapshot = fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert snapshot.plan == "Pro"
    assert len(snapshot.windows) == 2
    assert [window.label for window in snapshot.windows] == ["Session", "Weekly"]
    assert snapshot.windows[0].used_percent == 15.0
    assert snapshot.windows[0].reset_at == datetime.fromtimestamp(1_900_000_000, tz=UTC)
    assert "Credits balance: 13 credits" in snapshot.details


@pytest.mark.parametrize(
    ("credits", "expected"),
    [
        ({"has_credits": False, "unlimited": True}, "Credits balance: unlimited"),  # Codex CLI: unlimited wins
        ({"has_credits": True, "unlimited": False, "balance": None}, "Credits balance: available"),
        ({"has_credits": True, "unlimited": False, "balance": "not-a-number"}, "Credits balance: available"),
        ({"has_credits": True, "unlimited": False, "balance": 1234}, "Credits balance: 1234 credits"),
        ({"has_credits": False, "unlimited": False, "balance": "0"}, None),
        (None, None),
    ],
)
def test_codex_credits_line_mirrors_the_codex_cli_status_row(credits, expected):
    from agent.account_usage import _codex_credits_line

    assert _codex_credits_line(credits) == expected


def _register_profile(monkeypatch, profile):
    import providers

    monkeypatch.setattr(providers, "_REGISTRY", dict(providers._REGISTRY))
    monkeypatch.setattr(providers, "_ALIASES", dict(providers._ALIASES))
    monkeypatch.setattr(providers, "_PROVIDER_LIST_CACHE", None)  # else the fixture profile outlives the test
    providers.register_provider(profile)


def test_fetch_account_usage_reaches_registered_plugin_profile_and_fails_open(monkeypatch):
    """A profile registered through the public registry (as a plugin does) feeds /usage; a profile
    without the hook, or one whose hook raises, is indistinguishable from today's empty block."""
    snapshot = AccountUsageSnapshot(
        provider="plugin-usage", source="plugin", fetched_at=datetime.now(UTC),
        details=("Credit: 10/100",),
    )
    profile = _UsageProfile(snapshot)
    _register_profile(monkeypatch, profile)
    _register_profile(monkeypatch, ProviderProfile(name="plugin-silent"))
    _register_profile(monkeypatch, _UsageProfile(error=RuntimeError("nope"), name="plugin-broken"))

    assert fetch_account_usage("plugin-usage", base_url="https://plugin.test", api_key="key") is snapshot
    assert profile.calls == 1
    assert fetch_account_usage("plugin-silent") is None
    assert fetch_account_usage("plugin-broken") is None


class _OpaqueError(Exception):
    pass


@pytest.mark.parametrize("error_type", [_OpaqueError, OSError])
def test_fetch_account_usage_reports_the_failure_without_its_opaque_text(monkeypatch, caplog, error_type):
    """#154150: a raising fetch still fails open, but the cause reaches the caller and the log. A
    non-httpx exception keeps only its class name: an opaque credential in its message must reach
    neither surface (review on #154173)."""
    from agent import account_usage

    def raising(_base_url, _api_key, _attempt):
        raise error_type("opaque-SECRET-marker")

    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter", raising)
    failures = []
    with caplog.at_level("WARNING", logger="agent.account_usage"):
        assert account_usage.fetch_account_usage("openrouter", on_error=failures.append) is None
    assert [type(exc) for exc in failures] == [error_type]
    assert any(error_type.__name__ in record.getMessage() for record in caplog.records)
    assert all("opaque-SECRET-marker" not in record.getMessage() for record in caplog.records)


def test_fetch_account_usage_prefers_builtin_fetcher_over_profile(monkeypatch):
    builtin = AccountUsageSnapshot(
        provider="openrouter", source="builtin", fetched_at=datetime.now(UTC),
    )
    profile = _UsageProfile(
        AccountUsageSnapshot(provider="openrouter", source="plugin", fetched_at=datetime.now(UTC)),
        name="openrouter",
    )
    monkeypatch.setattr("agent.account_usage._USAGE_FETCHERS", {"openrouter": lambda base_url, api_key, _attempt: builtin})
    _register_profile(monkeypatch, profile)

    assert fetch_account_usage("openrouter") is builtin
    assert profile.calls == 0

def test_fetch_account_usage_codex_labels_single_primary_by_actual_duration(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=15.0: _Client(
            {
                "plan_type": "pro",
                "rate_limit": {
                    "primary_window": {
                        "used_percent": 95,
                        "reset_at": 1_900_000_000,
                        "limit_window_seconds": 604800,
                    },
                    "secondary_window": None,
                },
            }
        ),
    )

    snapshot = fetch_account_usage(
        "openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        api_key="access-token",
    )

    assert snapshot is not None
    assert [(window.label, window.used_percent) for window in snapshot.windows] == [("Weekly", 95.0)]


def test_fetch_account_usage_openrouter_uses_limit_remaining_and_ignores_deprecated_rate_limit(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-test",
        },
    )
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=10.0: _RoutingClient(
            {
                "https://openrouter.ai/api/v1/credits": {
                    "data": {"total_credits": 300.0, "total_usage": 10.92}
                },
                "https://openrouter.ai/api/v1/key": {
                    "data": {
                        "limit": 100.0,
                        "limit_remaining": 70.0,
                        "limit_reset": "monthly",
                        "usage": 12.5,
                        "usage_daily": 0.5,
                        "usage_weekly": 2.0,
                        "usage_monthly": 8.0,
                        "rate_limit": {"requests": -1, "interval": "10s"},
                    }
                },
            }
        ),
    )

    snapshot = fetch_account_usage("openrouter")

    assert snapshot is not None
    assert snapshot.windows == (
        AccountUsageWindow(
            label="API key quota",
            used_percent=30.0,
            detail="$70.00 of $100.00 remaining • resets monthly",
        ),
    )
    assert "Credits balance: $289.08" in snapshot.details
    assert "API key usage: $12.50 total • $0.50 today • $2.00 this week • $8.00 this month" in snapshot.details
    assert all("-1 requests / 10s" not in line for line in render_account_usage_lines(snapshot))


def test_fetch_account_usage_openrouter_omits_quota_window_when_key_has_no_limit(monkeypatch):
    monkeypatch.setattr(
        "agent.account_usage.resolve_runtime_provider",
        lambda requested, explicit_base_url=None, explicit_api_key=None: {
            "provider": "openrouter",
            "base_url": "https://openrouter.ai/api/v1",
            "api_key": "sk-test",
        },
    )
    monkeypatch.setattr(
        "agent.account_usage.httpx.Client",
        lambda timeout=10.0: _RoutingClient(
            {
                "https://openrouter.ai/api/v1/credits": {
                    "data": {"total_credits": 100.0, "total_usage": 25.5}
                },
                "https://openrouter.ai/api/v1/key": {
                    "data": {
                        "limit": None,
                        "limit_remaining": None,
                        "usage": 25.5,
                        "usage_daily": 1.25,
                        "usage_weekly": 4.5,
                        "usage_monthly": 18.0,
                    }
                },
            }
        ),
    )

    snapshot = fetch_account_usage("openrouter")

    assert snapshot is not None
    assert snapshot.windows == ()
    assert "Credits balance: $74.50" in snapshot.details
    assert "API key usage: $25.50 total • $1.25 today • $4.50 this week • $18.00 this month" in snapshot.details


def test_plugin_usage_hook_is_bounded_and_fails_open(monkeypatch):
    """A plugin hook that overruns the shared deadline yields None within deadline+1 s on every surface
    (gateway/TUI call ``fetch_account_usage`` with no bound of their own); built-in fetchers are untouched."""
    import threading
    import time

    from agent import account_usage

    started = threading.Event()

    class _Hang(ProviderProfile):
        def fetch_account_usage(self, *, base_url=None, api_key=None):
            started.set()
            time.sleep(5)
            return AccountUsageSnapshot(provider=self.name, source="late", fetched_at=datetime.now(UTC))

    _register_profile(monkeypatch, _Hang(name="plugin-hang"))
    monkeypatch.setattr(account_usage, "PLUGIN_USAGE_HOOK_DEADLINE_S", 0.3)
    builtin_calls = []
    monkeypatch.setattr(account_usage, "_USAGE_FETCHERS",
                        {"openrouter": lambda base_url, api_key, _attempt: builtin_calls.append(1)})

    t0 = time.monotonic()
    assert account_usage.fetch_account_usage("plugin-hang") is None
    assert time.monotonic() - t0 < 1.3 and started.is_set()
    account_usage.fetch_account_usage("openrouter")
    assert builtin_calls == [1]


def test_plugin_usage_hook_failure_never_reaches_threading_excepthook(monkeypatch):
    """A raising hook fails open in the caller — it must not die on a worker thread, where
    ``threading.excepthook`` prints a traceback into every ``/usage`` surface."""
    import threading

    from agent import account_usage

    class _Boom(ProviderProfile):
        def fetch_account_usage(self, *, base_url=None, api_key=None):
            raise RuntimeError("boom from plugin")

    _register_profile(monkeypatch, _Boom(name="plugin-boom"))
    monkeypatch.setattr(account_usage, "_USAGE_FETCHERS", {})
    escaped = []
    monkeypatch.setattr(threading, "excepthook", lambda args: escaped.append(args.exc_value))

    assert account_usage.fetch_account_usage("plugin-boom") is None
    for t in threading.enumerate():
        if t is not threading.current_thread() and "account-usage" in t.name:
            t.join(2)
    assert escaped == []


@pytest.mark.parametrize("fetch", [_fetch_portal_account, _billing_fetch_nous_account])
def test_fetch_portal_account_is_wall_clock_bounded(monkeypatch, fetch):
    """A portal that accepts the connection but never answers must release the
    caller at ``timeout``, not when the wedged worker finishes on its own
    (``Executor.__exit__`` used to join it via ``shutdown(wait=True)``) — on the
    /usage path and the /billing path alike (#115982)."""
    release = threading.Event()

    def hanging_portal_fetch(*, force_fresh):
        release.wait(timeout=30)
        return object()

    monkeypatch.setattr(
        "hermes_cli.nous_account.get_nous_portal_account_info", hanging_portal_fetch
    )
    started = time.monotonic()
    try:
        with pytest.raises(concurrent.futures.TimeoutError):
            fetch(timeout=0.5)
    finally:
        release.set()
    assert time.monotonic() - started < 10


def test_fetch_portal_account_returns_value_and_keeps_caller_context(monkeypatch):
    marker = contextvars.ContextVar("portal_fetch_test_marker", default="unset")
    sentinel = object()
    seen = {}

    def probing_portal_fetch(*, force_fresh):
        seen["force_fresh"] = force_fresh
        seen["marker"] = marker.get()
        return sentinel

    monkeypatch.setattr(
        "hermes_cli.nous_account.get_nous_portal_account_info", probing_portal_fetch
    )
    token = marker.set("profile-scope")
    try:
        assert _fetch_portal_account(timeout=5) is sentinel
    finally:
        marker.reset(token)
    assert seen == {"force_fresh": True, "marker": "profile-scope"}

def test_fetch_account_usage_anthropic_prefers_explicit_runtime_key_over_resolver(monkeypatch):
    client = _RecordingClient(
        {
            "five_hour": {"utilization": 0.25},
        }
    )
    monkeypatch.setattr("agent.account_usage.httpx.Client", lambda timeout=15.0: client)
    monkeypatch.setattr("agent.account_usage._is_oauth_token", lambda token: True)
    monkeypatch.setattr(
        "agent.account_usage.resolve_anthropic_token",
        lambda: "rotated-pool-token",
    )

    snapshot = fetch_account_usage("anthropic", api_key="runtime-token")

    assert snapshot is not None
    assert snapshot.provider == "anthropic"
    assert client.requests[0][1]["Authorization"] == "Bearer runtime-token"

def test_usage_windows_combines_dynamic_labels_with_model_scope():
    windows = _usage_windows(
        {"opus": {"utilization": 0.25, "resets_at": "2026-10-07T00:00:00Z"}},
        (("opus", "Opus week"),),
        "utilization",
        "resets_at",
        fraction=True,
        label_fn=lambda window, fallback: f"{fallback} ({window['utilization']})",
        model_scoped={"opus"},
    )

    assert len(windows) == 1
    assert windows[0].label == "Opus week (0.25)"
    assert windows[0].used_percent == 25
    assert windows[0].scope == "model"


def test_fetch_account_usage_custom_deepseek_base_url_is_supported(monkeypatch):
    client = _RecordingClient(
        {
            "is_available": True,
            "balance_infos": [
                {
                    "currency": "CNY",
                    "total_balance": "25.50",
                    "granted_balance": "0.00",
                    "topped_up_balance": "25.50",
                }
            ],
        }
    )
    monkeypatch.setattr("agent.account_usage.httpx.Client", lambda timeout=10.0: client)

    snapshot = fetch_account_usage(
        "custom",
        base_url="https://api.deepseek.com/beta/v1/",
        api_key="deepseek-token",
    )

    assert snapshot is not None
    assert snapshot.provider == "deepseek"
    assert snapshot.details == ("Balance: ¥25.50 CNY (topped up ¥25.50)",)

def test_automatic_deepseek_balance_checks_destination_before_request(monkeypatch):
    from agent import account_usage as usage

    client = _RecordingClient({})
    monkeypatch.setattr(usage.httpx, "Client", lambda timeout: client)
    monkeypatch.setattr("agent.allowance.route.destination_bound", lambda *args: False)
    errors = []
    result = fetch_account_usage(
        "deepseek", base_url="https://api.deepseek.com/v1", api_key="fixture-key",
        _attempt=usage._UsageAttempt(automatic=True), on_error=errors.append,
    )
    assert result is None and not client.requests
    assert len(errors) == 1 and isinstance(errors[0], ValueError)


def test_fetch_account_usage_deepseek_balance_uses_official_endpoint(monkeypatch):
    client = _RecordingClient(
        {
            "is_available": True,
            "balance_infos": [
                {
                    "currency": "CNY",
                    "total_balance": "110.00",
                    "granted_balance": "10.00",
                    "topped_up_balance": "100.00",
                },
                {
                    "currency": "USD",
                    "total_balance": "2.50",
                    "granted_balance": "0.00",
                    "topped_up_balance": "2.50",
                },
            ],
        }
    )
    monkeypatch.setattr("agent.account_usage.httpx.Client", lambda timeout=10.0: client)

    snapshot = fetch_account_usage(
        "deepseek",
        base_url="https://api.deepseek.com/v1",
        api_key="deepseek-token",
    )

    assert snapshot is not None
    assert snapshot.provider == "deepseek"
    assert snapshot.source == "balance_api"
    assert snapshot.details == (
        "Balance: ¥110.00 CNY (granted ¥10.00, topped up ¥100.00)",
        "Balance: $2.50 USD (topped up $2.50)",
    )
    assert client.requests == [
        (
            "https://api.deepseek.com/user/balance",
            {"Authorization": "Bearer deepseek-token", "Accept": "application/json"},
        )
    ]



@pytest.mark.parametrize("exc_type", ["ConnectError"])
def test_fetch_error_cause_carries_no_free_text_from_a_non_status_httpx_error(exc_type):
    """A transport/plugin can put anything in an httpx error's message; only the class is named."""
    import httpx

    from agent.account_usage import describe_fetch_error

    opaque = "opaque-credential-7f3a9c"
    assert describe_fetch_error(getattr(httpx, exc_type)(f"proxy said {opaque}")) == exc_type


@pytest.mark.parametrize("provider", ["plugin-usage", "openrouter", "openai-codex", "anthropic"])
def test_session_account_usage_callable_is_opaque_and_never_ambient(monkeypatch, provider):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from agent import account_usage_cache as cache
    from agent.command_token_source import CommandTokenSource
    from gateway.session_usage import account_usage

    def forbidden(*args, **kwargs):
        pytest.fail("usage must not mint, look up ambient auth, or send an opaque key")

    key = CommandTokenSource("synthetic-never-run")
    monkeypatch.setattr("agent.command_token_source._mint", forbidden)
    monkeypatch.setattr(cache, "_login_id", forbidden)
    monkeypatch.setattr("agent.account_usage.httpx.Client.get", forbidden)
    monkeypatch.setattr("agent.account_usage.resolve_runtime_provider", forbidden)
    monkeypatch.setattr("agent.account_usage.resolve_anthropic_token", forbidden)
    monkeypatch.setattr("agent.account_usage._resolve_codex_usage_credentials", forbidden)
    monkeypatch.setattr("agent.account_usage_nous.nous_usage_view", lambda **kw: ([], None))
    seen = []

    class Owner(_UsageProfile):
        supports_callable_usage_key = True

        def fetch_account_usage(self, *, base_url=None, api_key=None):
            seen.append(api_key)
            return AccountUsageSnapshot(provider=self.name, source="hook", fetched_at=datetime.now(UTC),
                                        windows=(AccountUsageWindow("fixture quota", 31),))

    _register_profile(monkeypatch, Owner())
    # A bare stand-in authority has no store: the segment-to-owner mapping is not under test here.
    monkeypatch.setattr("gateway.session_local_migration.local_segment_owner", lambda authority, actor, ref: ref)
    agent = SimpleNamespace(provider=provider, base_url="https://offline.invalid/v1", api_key=key)
    connection = SimpleNamespace(actor=None, authority=SimpleNamespace(resolve=AsyncMock(), agent=lambda ref: agent))
    before = dict(cache._snapshots)
    result = asyncio.run(account_usage(connection, SimpleNamespace(session_id="offline"), {}))
    assert seen == ([key] if provider == "plugin-usage" else [])
    assert ("fixture quota" in str(result["lines"])) == (provider == "plugin-usage")
    assert "synthetic-never-run" not in str(result)
    assert cache._snapshots == before


def test_callable_hook_throttle_does_not_bench_an_ambient_login(monkeypatch):
    from agent.account_usage import AccountUsageRateLimited

    class Owner(_UsageProfile):
        supports_callable_usage_key = True

    profile = Owner(error=AccountUsageRateLimited(600))
    _register_profile(monkeypatch, profile)
    monkeypatch.setattr("agent.account_usage_cache.note_rate_limited",
                        lambda *a, **kw: pytest.fail("unbound cooldown"))
    result = fetch_account_usage(profile.name, api_key=lambda: pytest.fail("unexpected mint"))
    assert profile.calls == 1 and "Rate limited" in result.unavailable_reason


def test_string_only_usage_hook_never_receives_an_opaque_key(monkeypatch):
    profile = _UsageProfile()
    _register_profile(monkeypatch, profile)
    assert fetch_account_usage(profile.name, api_key=lambda: pytest.fail("unexpected mint")) is None
    assert profile.calls == 0
