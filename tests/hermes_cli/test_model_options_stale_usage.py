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
import threading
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
                                                "_rate_limited_until") if hasattr(cache, name)]
    for table in tables:
        table.clear()
    yield
    _join_workers()
    for table in tables:
        table.clear()


def _join_workers() -> None:
    for worker in threading.enumerate():
        if worker.name == "hermes-account-usage-refresh":
            worker.join(10)
            assert not worker.is_alive()


def _login(home, token: str) -> None:
    home.mkdir(parents=True, exist_ok=True)
    entry = {"id": "c1", "label": "c1", "auth_type": "api_key", "priority": 0, "source": "manual",
             "access_token": token}
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"openrouter": [entry]}}),
                                    encoding="utf-8")


def _answers(monkeypatch, answer) -> None:
    def fetcher(_base_url, _api_key, _attempt):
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


def _refresh(provider="openrouter") -> None:
    cache._last_try.clear()
    getattr(cache, "_rate_limited_until", {}).clear()
    for worker in cache.refresh_account_usage_async([provider]):
        worker.join(10)


def _row_usage(provider="openrouter"):
    row = {"slug": provider, "name": provider, "models": ["m"], "authenticated": True}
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
    key = cache._key("openrouter", cache._login_id("openrouter"))
    old = cache._snapshots[key]
    cache._snapshots[key] = dataclasses.replace(
        old, fetched_at=old.fetched_at - timedelta(hours=6, minutes=1))
    assert _row_usage() is None


@pytest.mark.parametrize("scope_refusal", [False, True])
def test_anthropic_last_reading_respects_forbidden_pause(monkeypatch, tmp_path, scope_refusal):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_TOKEN", "cc-inventory")
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    denied = False

    def get(url, headers, *, timeout):
        if denied:
            error = {"details": {"error_code": "oauth_scope_insufficient"}} if scope_refusal else {}
            httpx.Response(403, json={"error": error}, request=httpx.Request("GET", url)).raise_for_status()
        return {"five_hour": {"utilization": 0.2}}

    monkeypatch.setattr(account_usage, "_get_json", get)
    _refresh("anthropic")
    assert _row_usage("anthropic")["windows"][0]["used_percent"] == 20

    denied = True
    before = datetime.now(UTC)
    _refresh("anthropic")
    usage = _row_usage("anthropic")
    assert usage["windows"] == []
    last = usage["last_known"]
    assert last["windows"][0]["used_percent"] == 20
    assert last["reason"] == "failed"
    if scope_refusal:
        assert last["retry_at"] is None
    else:
        refusal = datetime.fromisoformat(last["retry_at"]) - timedelta(hours=1)
        assert before <= refusal <= datetime.now(UTC)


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
    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter", lambda _, token, _attempt: calls.append(token))
    _row_usage()
    _join_workers()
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


def test_legacy_openrouter_key_follows_runtime_across_swaps_and_origin_changes(monkeypatch, tmp_path):
    from agent import credential_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    keys = {letter: "sk-or-v1-synthetic-" + letter for letter in "ABC"}
    keys["X"] = "sk-proj-synthetic-X"
    for letter, origin, dedicated, expected in (
        ("A", "", "", "A"), ("B", "", "", "B"), ("A", "", "", "A"),
        ("A", "https://other.invalid", "", ""), ("A", "http://openrouter.ai", "", ""),
        ("A", "https://openrouter.ai:8443", "", ""), ("X", "", "", ""),
        ("B", "https://openrouter.ai:443/v1", "", "B"),
        ("A", "", "C", "C"), ("B", "", "", "B"),
    ):
        monkeypatch.setenv("OPENAI_API_KEY", keys[letter])
        monkeypatch.setenv("OPENAI_BASE_URL", origin)
        monkeypatch.setenv("OPENROUTER_API_KEY", keys.get(dedicated, ""))
        store = tmp_path / "profile" / "auth.json"
        before = store.read_bytes() if store.exists() else None
        with monkeypatch.context() as m:
            m.setattr(credential_pool, "load_pool", lambda *_: pytest.fail("identity must not load a pool"))
            login = cache._login_id("openrouter")
            snapshot = cache.cached_account_usage("openrouter")
        assert (store.read_bytes() if store.exists() else None) == before
        token = resolve_runtime_provider(requested="openrouter")["api_key"]
        assert (token or "") == keys.get(expected, "")
        if not expected:
            assert snapshot is None
            continue
        assert login == cache._token_identity("openrouter", token)
        if snapshot:
            assert snapshot.identity == login
        cache.remember_account_usage("openrouter", dataclasses.replace(_good(92), identity=login))
        saved = cache.cached_account_usage("openrouter")
        assert saved and saved.identity == login
        assert token not in repr(cache._snapshots)


def test_legacy_openrouter_catalog_shows_cached_gauge_only_for_the_bound_host(monkeypatch, tmp_path):
    from hermes_cli.inventory import ConfigContext, build_model_options_payload

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "profile"))
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "CUSTOM_BASE_URL", "OPENAI_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    key = "sk-or-v1-synthetic-A"
    monkeypatch.setenv("OPENAI_API_KEY", key)
    ctx = ConfigContext("openrouter", "openai/gpt-4o", "", {}, [])
    _answers(monkeypatch, None)
    cache.remember_account_usage("openrouter", dataclasses.replace(_good(92), identity=cache._token_identity("openrouter", key)))

    def catalog():
        rows = build_model_options_payload(ctx, explicit_only=True)["providers"]
        _join_workers()
        return next(row for row in rows if row["slug"] == "openrouter")

    row = catalog()
    assert row["authenticated"] and row["usage"]["windows"][0]["used_percent"] == 92
    monkeypatch.setenv("OPENAI_BASE_URL", "https://other.invalid")
    assert not catalog().get("usage")


def test_env_only_anthropic_reload_cannot_reuse_the_previous_login(monkeypatch, tmp_path):
    from hermes_cli.config import reload_env

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("ANTHROPIC_TOKEN", "")  # restore the process's prior value after reload_env
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    calls = []

    def usage(token):
        calls.append(token[-1])
        return {"five_hour": {"utilization": 0.92 if token.endswith("A") else 0.23}}

    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", usage)
    for account, expected in (("A", 92), ("B", 23)):
        (tmp_path / ".env").write_text(f"ANTHROPIC_TOKEN=sk-ant-oat01-test-{account}\n")
        reload_env()
        assert cache.cached_account_usage("anthropic") is None
        for worker in cache.refresh_account_usage_async(["anthropic"]):
            worker.join(10)
        snapshot = cache.cached_account_usage("anthropic")
        assert snapshot is not None and snapshot.windows[0].used_percent == expected
        assert "sk-ant-" not in repr(cache._snapshots)
    assert calls == ["A", "B"]
    assert not (tmp_path / "auth.json").exists()


def test_pool_expansion_and_contraction_share_the_latest_account_reading(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _login(tmp_path, "tok-a")
    _answers(monkeypatch, _good(92))
    _refresh()
    auth = json.loads((tmp_path / "auth.json").read_text())
    entries = auth["credential_pool"]["openrouter"]
    entries.append(dict(entries[0], id="c2", label="c2", access_token="tok-b", priority=1))
    (tmp_path / "auth.json").write_text(json.dumps(auth))
    monkeypatch.setitem(account_usage._USAGE_FETCHERS, "openrouter",
                        lambda _, token, _attempt: _good(100 if token == "tok-a" else 23))
    expanded = _row_usage()["accounts"]
    _join_workers()
    cache._last_try.clear()  # next refresh interval
    _row_usage()
    _join_workers()
    assert _row_usage()["accounts"][0]["state"] == "limited"
    _login(tmp_path, "tok-a")
    assert _row_usage()["windows"][0]["used_percent"] == 100
    assert expanded[0]["windows"][0]["used_percent"] == 92

    # A subsequent failure in the pool also follows the account back to the sole-login view.
    (tmp_path / "auth.json").write_text(json.dumps(auth))
    _answers(monkeypatch, RuntimeError("offline"))
    cache._last_try.clear()
    _row_usage()
    _join_workers()
    _login(tmp_path, "tok-a")
    dated = _row_usage()
    assert not dated["windows"] and dated["last_known"]["reason"] == "failed"
    assert dated["last_known"]["windows"][0]["used_percent"] == 100

def test_hermes_oauth_file_replacement_invalidates_usage_without_loading_a_pool(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for key in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    (tmp_path / "config.yaml").write_text("model:\n  provider: anthropic\n")
    path = tmp_path / ".anthropic_oauth.json"
    path.write_text(json.dumps({"accessToken": "sk-ant-oat01-fake-A"}))
    cache.remember_account_usage("anthropic", dataclasses.replace(_good(92), provider="anthropic"))
    assert cache.cached_account_usage("anthropic") is not None
    path.write_text(json.dumps({"accessToken": "sk-ant-oat01-fake-B"}))
    assert cache.cached_account_usage("anthropic") is None
    assert not (tmp_path / "auth.json").exists()


@pytest.fixture
def borrowed_login(monkeypatch, tmp_path):
    from agent.credential_pool_selection import borrowed_pool_root

    root = tmp_path / "hermes-root"
    profile = root / "profiles" / "child"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr("hermes_constants._default_hermes_root_memo", None)
    monkeypatch.setattr("hermes_cli.auth._global_auth_store_cache", None)
    for key in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    token = "sk-ant-oat01-test-root"
    entry = {"id": "shared", "label": "shared", "priority": 0, "source": "hermes_pkce",
             "auth_type": "oauth", "access_token": token}
    store = json.dumps({"version": 1, "providers": {}, "credential_pool": {"anthropic": [entry]}})
    (root / "auth.json").write_text(store)
    (root / ".anthropic_oauth.json").write_text(json.dumps({"accessToken": token}))
    assert borrowed_pool_root("anthropic") == root / "auth.json"
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda *_: pytest.fail("identity must be read-only"))
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload",
                        lambda key: {"five_hour": {"utilization": 0.92 if key == token else 0.23}})
    return root, profile, token, store


def test_owned_native_url_preempts_borrowed_login_without_cold_config_writes(borrowed_login, monkeypatch):
    _, profile, _, _ = borrowed_login
    base = "https://api.anthropic.com/v1"
    key = "sk-ant-api03-test-owner"
    monkeypatch.setenv("ANTHROPIC_API_KEY", key)
    (profile / "config.yaml").write_text(json.dumps({
        "model": {"provider": "anthropic", "base_url": base},
        "providers": {"acme": {"base_url": base, "api_key": key, "api_mode": "anthropic_messages"}},
    }))
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", lambda *_: pytest.fail("unrelated account"))
    assert cache._login_id("anthropic") == cache._AMBIGUOUS
    assert not (profile / "backups").exists()
    assert account_usage.fetch_account_usage("anthropic") is None


@pytest.mark.parametrize("other_login", [False, True])
def test_borrowed_hermes_login_uses_root_pool_identity_without_copying_grant(monkeypatch, borrowed_login, other_login):
    root, profile, token, store = borrowed_login
    other = {"accessToken": "sk-ant-oat01-test-other", "expiresAt": 4102444800000} if other_login else None
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: other)
    snapshot = account_usage.fetch_account_usage("anthropic", api_key=token)
    assert snapshot and snapshot.windows[0].used_percent == 92
    cache.remember_account_usage("anthropic", snapshot)
    assert cache.cached_account_usage("anthropic") is not None
    assert token not in repr(cache._snapshots)
    assert not (profile / "auth.json").exists() and not (profile / ".anthropic_oauth.json").exists()
    assert (root / "auth.json").read_text() == store

    (profile / ".anthropic_oauth.json").write_text(json.dumps({"accessToken": "local"}))
    assert cache.cached_account_usage("anthropic") is None
    # A second file alongside a root grant triggers runtime ownership reconciliation.
    # Never speculate about the winner or perform that write on the catalog path.
    assert cache._login_id("anthropic") == cache._AMBIGUOUS
    assert (profile / ".anthropic_oauth.json").exists() and (root / "auth.json").read_text() == store
    (profile / ".anthropic_oauth.json").unlink()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "override")
    assert cache._login_id("anthropic") == cache._token_identity("anthropic", "override")


@pytest.mark.parametrize("status", ["dead", "exhausted"])
def test_benched_root_cannot_mask_fallback_usage_or_its_cooldown(monkeypatch, borrowed_login, status):
    root, profile, token, store = borrowed_login
    other = "sk-ant-oat01-test-other"
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: {"accessToken": other})
    good = account_usage.fetch_account_usage("anthropic", api_key=token)
    assert good and cache.cached_account_usage("anthropic") is good
    auth = json.loads(store)
    row = auth["credential_pool"]["anthropic"][0]
    row.update(last_status=status, last_error_code=429, last_error_reset_at=datetime.now(UTC).timestamp() + 600)
    (root / "auth.json").write_text(json.dumps(auth))
    assert cache.cached_account_usage("anthropic") is None
    fallback = account_usage.fetch_account_usage("anthropic", api_key=other)
    assert fallback and fallback.windows[0].used_percent == 23
    assert cache.cached_account_usage("anthropic") is fallback
    cache.note_rate_limited("anthropic", 600, identity_id=fallback.identity)
    assert cache.refresh_account_usage_async(["anthropic"]) == []
    assert cache.last_known_account_usage("anthropic", fallback) is not None
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    assert cache._login_id("anthropic") == cache._AMBIGUOUS
    assert cache.cached_account_usage("anthropic") is None
    row["last_error_reset_at"] = datetime.now(UTC).timestamp() - 1
    (root / "auth.json").write_text(json.dumps(auth))
    assert cache.cached_account_usage("anthropic") is (good if status == "exhausted" else None)
    assert (root / "auth.json").read_text() == json.dumps(auth)
    assert not (profile / "auth.json").exists() and not (profile / ".anthropic_oauth.json").exists()


def test_borrowed_cooldown_without_reset_uses_the_effective_pool_size(monkeypatch, borrowed_login):
    from agent.credential_pool import EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS

    root, _, token, store = borrowed_login
    auth = json.loads(store)
    row = auth["credential_pool"]["anthropic"][0]
    row.update(last_status="exhausted", last_error_code=429,
               last_status_at=datetime.now(UTC).timestamp() - EXHAUSTED_TTL_SOLE_CREDENTIAL_SECONDS - 5)
    (root / "auth.json").write_text(json.dumps(auth))
    other = {"accessToken": "sk-ant-oat01-test-other"}
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: other)
    assert cache._login_id("anthropic") == cache._token_identity("anthropic", other["accessToken"])
    # Without an alternative the short sole-credential bench has elapsed.
    monkeypatch.setattr("agent.anthropic_credentials.read_claude_code_credentials", lambda: None)
    assert cache._login_id("anthropic") == cache._token_identity("anthropic", token)


@pytest.mark.parametrize("borrowed", [True, False])
@pytest.mark.parametrize("credential", ["api_key", "hermes_pkce"])
@pytest.mark.parametrize("status", ["ok", "dead", "exhausted", "reopened"])
def test_anthropic_catalog_only_polls_the_runtime_login(monkeypatch, tmp_path, borrowed, credential, status):
    from agent import anthropic_credentials, credential_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    root = tmp_path / "fleet"
    profile = root / "profiles" / "child"
    profile.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(profile))
    for key in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    other = "sk-ant-oat01-test-C"
    primary = "sk-ant-api03-test-K" if credential == "api_key" else "sk-ant-oat01-test-R"
    monkeypatch.setattr(anthropic_credentials, "read_claude_code_credentials", lambda: {"accessToken": other})
    monkeypatch.setattr(anthropic_credentials, "_post_oauth_token", lambda *a, **kw: pytest.fail("unexpected refresh"))
    entry = {"id": "route", "label": "manual", "priority": 0, "source": f"manual:{credential}",
             "auth_type": "api_key" if credential == "api_key" else "oauth", "access_token": primary,
             "last_status": "exhausted" if status == "reopened" else status, "last_error_code": 429,
             "last_error_reset_at": datetime.now(UTC).timestamp() + (-60 if status == "reopened" else 600)}
    store = (root if borrowed else profile) / "auth.json"
    store.write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": [entry]}}))
    before = store.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(credential_pool, "load_pool", lambda *_: pytest.fail("identity loaded a pool"))
        identity = cache._login_id("anthropic")
    assert store.read_bytes() == before
    active = resolve_runtime_provider(requested="anthropic", target_model="claude-sonnet-4-5")["api_key"]
    assert active == (other if status in {"dead", "exhausted"} else primary)
    calls = []

    def usage(token):
        calls.append(token[-1])
        return {"five_hour": {"utilization": 0.23 if token == other else 0.92}}

    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", usage)
    for _ in range(2):
        row: dict = {"slug": "anthropic", "name": "Anthropic", "authenticated": True, "models": ["claude-sonnet-4-5"]}
        _apply_usage([row])
        _join_workers()
    expected = [] if active.startswith("sk-ant-api") else [active[-1]]
    assert calls == expected
    assert identity == cache._token_identity("anthropic", active)
    if not expected:
        assert not row.get("usage", {}).get("windows")
    elif borrowed:
        assert row["usage"]["windows"][0]["used_percent"] == (23 if active == other else 92)
    assert "sk-ant-" not in repr(row) + repr(cache._snapshots)


@pytest.mark.parametrize("kind", ["setup", "api", "file", "random", "round_robin", "least_used", "model_cooldown"])
def test_anthropic_mixed_sources_do_not_guess_a_rotating_or_model_specific_login(monkeypatch, tmp_path, kind):
    from agent import anthropic_credentials
    from hermes_cli.runtime_provider import resolve_runtime_provider

    home = tmp_path / "profile"
    home.mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))
    for key in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    code = {"accessToken": "sk-ant-oat01-code", "refreshToken": "dummy"}
    monkeypatch.setattr(anthropic_credentials, "read_claude_code_credentials", lambda: code)
    monkeypatch.setattr(anthropic_credentials, "_post_oauth_token", lambda *a, **kw: pytest.fail("unexpected refresh"))
    model = "claude-sonnet-4-5"
    config = {"model": {"provider": "anthropic"}}
    if kind == "setup":
        monkeypatch.setenv("ANTHROPIC_TOKEN", "sk-ant-oat01-setup")
    elif kind == "api":
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-test")
    elif kind == "model_cooldown":
        entry = {"source": "manual:hermes_pkce", "id": "manual", "priority": 0, "auth_type": "oauth",
                 "access_token": "sk-ant-oat01-other", "model_cooldowns": {model: datetime.now(UTC).timestamp() + 600}}
        (home / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [entry]}}))
    else:
        (home / ".anthropic_oauth.json").write_text(json.dumps({"accessToken": "sk-ant-oat01-file"}))
        if kind != "file":
            config["credential_pool_strategies"] = {"anthropic": kind}
    (home / "config.yaml").write_text(json.dumps(config))

    def auth_files():
        return {p: p.read_bytes() for p in home.glob("*.json*") if p.is_file()}

    before = auth_files()
    login = cache._login_id("anthropic")
    assert before == auth_files()
    runtime = resolve_runtime_provider(requested="anthropic", target_model=model)
    if kind in {"setup", "api", "file"}:
        assert login == cache._token_identity("anthropic", runtime["api_key"])
        return
    assert login == cache._AMBIGUOUS
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", lambda *_: pytest.fail("unproven login"))
    assert account_usage.fetch_account_usage("anthropic") is None
    assert cache.cached_account_usage("anthropic") is None


def test_unreadable_auth_never_triggers_store_recovery_from_login_lookup(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text("{")
    assert cache._login_id("anthropic") == cache._AMBIGUOUS
    assert list(tmp_path.glob("auth.json*")) == [tmp_path / "auth.json"]


def test_anthropic_live_endpoint_override_never_reads_native_usage(monkeypatch):
    from hermes_cli.inventory import ConfigContext

    monkeypatch.setenv("ANTHROPIC_TOKEN", "sk-ant-oat01-test-native")
    monkeypatch.setattr(account_usage, "_get_anthropic_usage_payload", lambda *_: pytest.fail("wrong host"))
    cache.remember_account_usage("anthropic", dataclasses.replace(_good(92), provider="anthropic"))
    context = ConfigContext("anthropic", "claude", "https://other.invalid", {}, [])
    row = {"slug": "anthropic", "authenticated": True}
    _apply_usage([row], context=context)
    _join_workers()
    assert "usage" not in row
