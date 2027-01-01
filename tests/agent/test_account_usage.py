"""Account usage behavior tests, including the two-account Codex reset regression (#138121)."""

import base64
import json
import time
from types import SimpleNamespace

import httpx
import pytest

from agent import account_usage


class _FakeResponse:
    def __init__(self, payload, status_code=200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            request = httpx.Request("GET", "https://chatgpt.com/backend-api/wham/usage")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("request failed", request=request, response=response)

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, calls, payload):
        self.calls = calls
        self.payload = payload

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers):
        self.calls.append({"url": url, "headers": headers})
        return _FakeResponse(self.payload)


@pytest.fixture
def codex_usage_payload():
    return {
        "plan_type": "plus",
        "rate_limit": {
            "primary_window": {
                "used_percent": 21,
                "reset_at": 1779846359,
            },
            "secondary_window": {
                "used_percent": 4,
                "reset_at": 1780230796,
            },
        },
        "credits": {"has_credits": False},
    }


def test_codex_usage_prefers_explicit_live_agent_credentials(monkeypatch, codex_usage_payload):
    calls = []
    monkeypatch.setattr(
        account_usage.httpx,
        "Client",
        lambda timeout: _FakeClient(calls, codex_usage_payload),
    )
    monkeypatch.setattr(
        account_usage,
        "resolve_codex_runtime_credentials",
        lambda **kwargs: (_ for _ in ()).throw(AssertionError("legacy auth should not be used")),
    )

    snapshot = account_usage.fetch_account_usage(
        "openai-codex",
        base_url="https://chatgpt.com/backend-api/codex",
        api_key="live-agent-token",
    )

    assert snapshot is not None
    assert snapshot.provider == "openai-codex"
    assert snapshot.plan == "Plus"
    assert [w.label for w in snapshot.windows] == ["Session", "Weekly"]
    assert snapshot.windows[0].used_percent == 21
    assert calls[0]["url"] == "https://chatgpt.com/backend-api/wham/usage"
    assert calls[0]["headers"]["Authorization"] == "Bearer live-agent-token"


def test_codex_usage_falls_back_to_native_credential_pool(monkeypatch, codex_usage_payload):
    calls = []
    monkeypatch.setattr(
        account_usage.httpx,
        "Client",
        lambda timeout: _FakeClient(calls, codex_usage_payload),
    )
    # Pool fallback fires only on AuthError (the documented "no creds" mode of
    # the resolver), NOT on arbitrary exceptions — see the transient-error guard
    # test below.
    monkeypatch.setattr(
        account_usage,
        "resolve_codex_runtime_credentials",
        lambda **kwargs: (_ for _ in ()).throw(
            account_usage.AuthError("no singleton auth", provider="openai-codex", code="codex_auth_missing")
        ),
    )

    pool_entry = SimpleNamespace(
        runtime_api_key="pooled-token",
        runtime_base_url="https://chatgpt.com/backend-api/codex",
    )
    pool = SimpleNamespace(select=lambda: pool_entry)

    from agent import credential_pool

    monkeypatch.setattr(credential_pool, "load_pool", lambda provider: pool)

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert snapshot.windows[0].label == "Session"
    assert snapshot.windows[1].label == "Weekly"
    assert calls[0]["url"] == "https://chatgpt.com/backend-api/wham/usage"
    assert calls[0]["headers"]["Authorization"] == "Bearer pooled-token"
    # Pool creds have no account_id concept — the ChatGPT-Account-ID header must
    # be omitted rather than sent stale/wrong.
    assert "ChatGPT-Account-ID" not in calls[0]["headers"]




def _explicit_creds_snapshot(monkeypatch, payload):
    calls = []
    monkeypatch.setattr(account_usage.httpx, "Client", lambda timeout: _FakeClient(calls, payload))
    snapshot = account_usage.fetch_account_usage(
        "openai-codex", base_url="https://chatgpt.com/backend-api/codex", api_key="live-agent-token",
    )
    return snapshot, calls


def test_codex_weekly_only_primary_window_is_labeled_weekly(monkeypatch):
    """#65387: a lone 604800s primary_window is the weekly limit, not the session one."""
    payload = {"plan_type": "pro", "rate_limit": {
        "primary_window": {"used_percent": 1, "limit_window_seconds": 604800},
        "secondary_window": None,
    }}
    snapshot, _ = _explicit_creds_snapshot(monkeypatch, payload)
    assert [(w.label, w.used_percent) for w in snapshot.windows] == [("Weekly", 1.0)]


def test_codex_window_labels_follow_duration_with_positional_fallback(monkeypatch):
    # Swapped positions: labels must follow limit_window_seconds.
    payload = {"rate_limit": {
        "primary_window": {"used_percent": 4, "limit_window_seconds": 604800},
        "secondary_window": {"used_percent": 21, "limit_window_seconds": 18000},
    }}
    snapshot, _ = _explicit_creds_snapshot(monkeypatch, payload)
    assert [w.label for w in snapshot.windows] == ["Weekly", "Session"]
    # Missing / unrecognized durations keep the legacy positional labels.
    payload = {"rate_limit": {
        "primary_window": {"used_percent": 4},
        "secondary_window": {"used_percent": 21, "limit_window_seconds": 12345},
    }}
    snapshot, _ = _explicit_creds_snapshot(monkeypatch, payload)
    assert [w.label for w in snapshot.windows] == ["Session", "Weekly"]


def test_codex_snapshot_exposes_exact_raw_payload_with_one_get(monkeypatch, codex_usage_payload):
    """#79695: the decoded body rides along untouched (unknown fields included), from the single GET."""
    codex_usage_payload["future_field"] = {"nested": [1, 2]}
    snapshot, calls = _explicit_creds_snapshot(monkeypatch, codex_usage_payload)
    assert snapshot.raw == codex_usage_payload
    assert snapshot.raw["future_field"] == {"nested": [1, 2]}
    assert len(calls) == 1
    assert [w.label for w in snapshot.windows] == ["Session", "Weekly"]  # normalized limits unchanged


def test_codex_invalid_payload_fails_closed(monkeypatch):
    snapshot, _ = _explicit_creds_snapshot(monkeypatch, ["not", "a", "dict"])
    assert snapshot is None


def test_codex_usage_account_id_read_failure_keeps_singleton_token(monkeypatch, codex_usage_payload):
    """When the resolver succeeds but the separate account_id read raises, the
    working singleton token must still be used (best-effort account_id), NOT
    abandoned in favor of a header-less pool credential."""
    calls = []
    monkeypatch.setattr(
        account_usage.httpx,
        "Client",
        lambda timeout: _FakeClient(calls, codex_usage_payload),
    )
    monkeypatch.setattr(
        account_usage,
        "resolve_codex_runtime_credentials",
        lambda **kwargs: {
            "api_key": "singleton-token",
            "base_url": "https://chatgpt.com/backend-api/codex",
        },
    )
    monkeypatch.setattr(
        account_usage,
        "_read_codex_tokens",
        lambda *a, **k: (_ for _ in ()).throw(
            account_usage.AuthError("partial store", provider="openai-codex", code="codex_auth_invalid_shape")
        ),
    )

    from agent import credential_pool

    monkeypatch.setattr(
        credential_pool,
        "load_pool",
        lambda provider: (_ for _ in ()).throw(AssertionError("pool must not be consulted")),
    )

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert calls[0]["headers"]["Authorization"] == "Bearer singleton-token"
    # account_id read failed → header omitted, but the singleton token is kept.
    assert "ChatGPT-Account-ID" not in calls[0]["headers"]


def test_codex_usage_retries_401_with_forced_refresh(monkeypatch, codex_usage_payload):
    credential_calls = []
    request_calls = []
    responses = [_FakeResponse({}, status_code=401), _FakeResponse(codex_usage_payload)]

    def resolve(**kwargs):
        credential_calls.append(kwargs)
        token = "fresh-token" if kwargs.get("force_refresh") else "revoked-token"
        return {"api_key": token, "base_url": "https://chatgpt.com/backend-api/codex"}

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, headers):
            request_calls.append(headers["Authorization"])
            return responses.pop(0)

    monkeypatch.setattr(account_usage, "resolve_codex_runtime_credentials", resolve)
    monkeypatch.setattr(account_usage, "_read_codex_tokens",
                        lambda: {"tokens": {"access_token": "revoked-token", "refresh_token": "revoked-rt"}})
    monkeypatch.setattr(account_usage.httpx, "Client", lambda timeout: Client())

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert snapshot.windows[0].label == "Session"
    assert credential_calls == [
        {"refresh_if_expiring": True},
        {"refresh_if_expiring": True, "force_refresh": True},
    ]
    assert request_calls == ["Bearer revoked-token", "Bearer fresh-token"]


# ── Banked rate-limit reset credits (`/usage reset`) ─────────────────────────


class _FakeResetClient:
    """GET returns the usage payload; POST returns the consume payload."""

    def __init__(self, calls, usage_payload, consume_payload=None):
        self.calls = calls
        self.usage_payload = usage_payload
        self.consume_payload = consume_payload or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get(self, url, headers):
        self.calls.append({"method": "GET", "url": url, "headers": headers})
        return _FakeResponse(self.usage_payload)

    def post(self, url, headers=None, json=None):
        self.calls.append({"method": "POST", "url": url, "headers": headers, "json": json})
        return _FakeResponse(self.consume_payload)


def _usage_payload_with_resets(primary_used, secondary_used, banked):
    return {
        "plan_type": "plus",
        "rate_limit": {
            "primary_window": {"used_percent": primary_used, "reset_at": 1779846359},
            "secondary_window": {"used_percent": secondary_used, "reset_at": 1780230796},
        },
        "rate_limit_reset_credits": {"available_count": banked},
        "credits": {"has_credits": False},
    }
















def test_redeem_retries_401_with_forced_refresh(monkeypatch):
    credential_calls = []
    pinned_calls = []
    request_calls = []
    client_count = 0
    payload = _usage_payload_with_resets(100, 40, 1)

    def resolve(base_url, api_key, *, force_refresh=False, pinned_token=None):
        credential_calls.append(force_refresh)
        pinned_calls.append(pinned_token)
        token = "fresh-token" if force_refresh else "revoked-token"
        return token, "https://chatgpt.com/backend-api/codex", None

    class Client(_FakeResetClient):
        def get(self, url, headers):
            request_calls.append(("GET", headers["Authorization"]))
            if headers["Authorization"] == "Bearer revoked-token":
                return _FakeResponse({}, status_code=401)
            return _FakeResponse(payload)

        def post(self, url, headers=None, json=None):
            request_calls.append(("POST", headers["Authorization"]))
            return _FakeResponse({"code": "reset", "windows_reset": 2})

    def client_factory(timeout):
        nonlocal client_count
        client_count += 1
        return Client([], payload)

    monkeypatch.setattr(account_usage, "_resolve_codex_usage_credentials", resolve)
    monkeypatch.setattr(account_usage.httpx, "Client", client_factory)

    result = account_usage.redeem_codex_reset_credit()

    assert result.status == "reset"
    assert credential_calls == [False, True]
    assert pinned_calls == [None, "revoked-token"]
    assert request_calls == [
        ("GET", "Bearer revoked-token"),
        ("GET", "Bearer fresh-token"),
        ("POST", "Bearer fresh-token"),
    ]
    assert client_count == 2


def test_redeem_clears_only_the_redeeming_credential_pool_cooldown(tmp_path, monkeypatch):
    """Regression for #138121: a reset restores one account, not every pool account."""
    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    reset_at = time.time() + 6 * 24 * 3600
    frozen = {
        "auth_type": "oauth",
        "source": "device_code",
        "last_status": "exhausted",
        "last_status_at": time.time(),
        "last_error_code": 429,
        "last_error_reason": "usage_limit_reached",
        "last_error_message": "The usage limit has been reached",
        "last_error_reset_at": reset_at,
    }
    (hermes_home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": {},
        "credential_pool": {"openai-codex": [
            {**frozen, "id": "cred-restored", "priority": 0, "access_token": "tok-restored"},
            {**frozen, "id": "cred-still-exhausted", "priority": 1, "access_token": "tok-other"},
        ]},
    }), encoding="utf-8")

    monkeypatch.setattr(
        account_usage,
        "_resolve_codex_usage_credentials",
        lambda base_url, api_key, **kwargs: (
            "tok-restored", "https://chatgpt.com/backend-api/codex", None),
    )
    monkeypatch.setattr(
        account_usage.httpx,
        "Client",
        lambda timeout: _FakeResetClient(
            [], _usage_payload_with_resets(100, 40, 1), {"code": "reset", "windows_reset": 2}),
    )

    result = account_usage.redeem_codex_reset_credit()

    assert result.status == "reset"
    rows = json.loads((hermes_home / "auth.json").read_text(encoding="utf-8-sig"))["credential_pool"]["openai-codex"]
    by_id = {row["id"]: row for row in rows}
    assert by_id["cred-restored"]["last_status"] is None
    assert by_id["cred-restored"]["last_error_reset_at"] is None
    assert by_id["cred-still-exhausted"]["last_status"] == "exhausted"
    assert by_id["cred-still-exhausted"]["last_error_reset_at"] == reset_at


def test_redeem_missing_credentials_reports_unavailable(monkeypatch):
    monkeypatch.setattr(
        account_usage,
        "_resolve_codex_usage_credentials",
        lambda base_url, api_key, **kwargs: (_ for _ in ()).throw(RuntimeError("no creds")),
    )

    result = account_usage.redeem_codex_reset_credit()

    assert result.status == "unavailable"
    assert "hermes auth" in result.message


def test_codex_usage_401_retry_refreshes_the_explicit_credential_not_another_account(monkeypatch, codex_usage_payload):
    """A live agent on pool entry B hands its own api_key in; after a 401 the retry must refresh B,
    not re-resolve and render the singleton/pool account A's usage."""
    request_calls = []
    refresh_hints = []
    responses = [_FakeResponse({}, status_code=401), _FakeResponse(codex_usage_payload)]

    class Pool:
        def try_refresh_matching(self, api_key_hint=None, credential_id=None):
            refresh_hints.append(api_key_hint)
            return SimpleNamespace(runtime_api_key="pool-B-fresh", runtime_base_url=None)

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, headers):
            request_calls.append(headers["Authorization"])
            return responses.pop(0)

    monkeypatch.setattr(account_usage, "resolve_codex_runtime_credentials",
                        lambda **kwargs: pytest.fail("must not re-resolve another account's credential"))
    monkeypatch.setattr(account_usage, "_read_codex_tokens", lambda: {"tokens": {"access_token": "singleton-A"}})
    monkeypatch.setattr("agent.credential_pool.load_pool", lambda provider: Pool())
    monkeypatch.setattr(account_usage.httpx, "Client", lambda timeout: Client())

    snapshot = account_usage.fetch_account_usage(
        "openai-codex", base_url="https://chatgpt.com/backend-api/codex", api_key="pool-B-revoked")

    assert snapshot is not None
    assert refresh_hints == ["pool-B-revoked"]
    assert request_calls == ["Bearer pool-B-revoked", "Bearer pool-B-fresh"]


# ── Anthropic: 401 on an expired pool token → refresh once via the pool, then retry (#152270) ──

_ANTHROPIC_PAYLOAD = {"five_hour": {"utilization": 0.5, "resets_at": "2026-10-11T23:00:00+00:00"},
                      "seven_day": {"utilization": 0.71, "resets_at": "2026-10-14T05:00:00+00:00"}}


def _http_401():
    request = httpx.Request("GET", "https://api.anthropic.com/api/oauth/usage")
    return httpx.HTTPStatusError("401", request=request, response=httpx.Response(401, request=request))


def _usage_api_accepting(accept, seen):
    def fake_get_json(url, headers, *, timeout):
        token = headers["Authorization"].removeprefix("Bearer ")
        seen.append(token)
        if token != accept:
            raise _http_401()
        return _ANTHROPIC_PAYLOAD
    return fake_get_json


def _seed_anthropic_pool(tmp_path, monkeypatch, **entry):
    import json
    import time

    from agent import anthropic_credentials

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HOME", str(tmp_path))
    for var in ("ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    (home / "auth.json").write_text(json.dumps({"credential_pool": {"anthropic": [{
        "id": "owned", "source": "manual:hermes_pkce", "auth_type": "oauth", "access_token": "sk-ant-oat01-stale",
        "expires_at": int(time.time() * 1000) + 3600000, "priority": 0, **entry,
    }]}}), encoding="utf-8")
    posts = []

    def fake_post(data, **kwargs):
        posts.append(kwargs.get("what"))
        return {"access_token": "sk-ant-oat01-fresh", "refresh_token": "refresh-2", "expires_in": 3600}

    monkeypatch.setattr(anthropic_credentials, "_post_oauth_token", fake_post)
    return home / "auth.json", posts


def _stored_anthropic_entry(auth_path):
    import json

    return json.loads(auth_path.read_text(encoding="utf-8-sig"))["credential_pool"]["anthropic"][0]


@pytest.mark.parametrize("expires_at_ms", [None, 1])
def test_anthropic_usage_renews_the_expired_pool_login_and_retries_once(tmp_path, monkeypatch, expires_at_ms):
    """An idle profile's stored pool login answers 401; the usage read renews THAT entry through the
    pool's locked refresh, persists it, and the retried read succeeds."""
    auth_path, posts = _seed_anthropic_pool(tmp_path, monkeypatch, refresh_token="refresh-1", expires_at_ms=expires_at_ms)
    seen = []
    monkeypatch.setattr(account_usage, "_get_json", _usage_api_accepting("sk-ant-oat01-fresh", seen))

    snapshot = account_usage.fetch_account_usage("anthropic")

    assert snapshot is not None and [w.label for w in snapshot.windows][:2] == ["Current session", "Current week"]
    assert seen == ["sk-ant-oat01-stale", "sk-ant-oat01-fresh"]
    assert posts == ["refresh"]
    assert _stored_anthropic_entry(auth_path)["access_token"] == "sk-ant-oat01-fresh"


def test_anthropic_usage_never_disables_a_credential_it_cannot_refresh(tmp_path, monkeypatch):
    """A usage 401 must not mutate what it does not own: a pool login with no refresh token is not
    force-refreshed (the pool would bench it), and an explicit key (a live agent's, or the picker's
    read-only per-credential read) is reported, never rotated."""
    auth_path, posts = _seed_anthropic_pool(tmp_path, monkeypatch)
    before = _stored_anthropic_entry(auth_path)
    seen = []
    monkeypatch.setattr(account_usage, "_get_json", _usage_api_accepting("never", seen))

    assert account_usage.fetch_account_usage("anthropic") is None
    assert account_usage.fetch_account_usage(
        "anthropic", api_key="sk-ant-oat01-explicit", read_only=True, identity_id="cred-1") is None
    assert seen == ["sk-ant-oat01-stale", "sk-ant-oat01-explicit"]
    assert posts == []
    assert _stored_anthropic_entry(auth_path) == before


_CODEX_USAGE_BASE_URL = "https://chatgpt.com/backend-api/codex"


def _write_codex_store(home, *, singleton, rows=(), suppressed=()):
    home.mkdir(parents=True, exist_ok=True)
    store = {
        "version": 1,
        "providers": ({"openai-codex": {
            "tokens": dict(singleton), "last_refresh": "2026-12-18T00:00:00Z", "auth_mode": "chatgpt"}}
            if singleton is not None else {}),
        "credential_pool": {"openai-codex": [dict(row) if isinstance(row, dict) else row for row in rows]},
    }
    if suppressed:
        store["suppressed_sources"] = {"openai-codex": list(suppressed)}
    (home / "auth.json").write_text(json.dumps(store), encoding="utf-8")


def _codex_singleton(token, *, account_id="acct-singleton"):
    return {"access_token": token, "refresh_token": f"{token}-rt", "account_id": account_id}


def _codex_pool_row(row_id, token, *, priority, source="manual:device_code", request_count=0):
    return {
        "id": row_id, "label": row_id, "auth_type": "oauth", "priority": priority,
        "source": source, "access_token": token, "refresh_token": f"{token}-rt",
        "last_refresh": "2026-12-18T00:00:00Z", "request_count": request_count,
    }


@pytest.fixture
def codex_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


def test_codex_usage_falls_back_to_the_singleton_when_the_pool_store_is_malformed(
        codex_home, monkeypatch, codex_usage_payload):
    """A malformed legacy pool row must not block the healthy singleton's usage fetch."""
    _write_codex_store(codex_home, singleton=_codex_singleton("singleton-token"), rows=["legacy-row"])
    calls = []
    monkeypatch.setattr(account_usage.httpx, "Client", lambda timeout: _FakeClient(calls, codex_usage_payload))

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert calls[0]["url"] == "https://chatgpt.com/backend-api/wham/usage"
    assert calls[0]["headers"]["Authorization"] == "Bearer singleton-token"
    assert calls[0]["headers"]["ChatGPT-Account-ID"] == "acct-singleton"


def test_codex_usage_follows_the_pool_strategy_the_runtime_uses(codex_home):
    """least_used: usage reads the count-2 row the runtime picks, not the first row in store order."""
    _write_codex_store(
        codex_home,
        singleton=_codex_singleton("singleton-token"),
        rows=[
            _codex_pool_row("least-a", "least-a-token", priority=0, request_count=10),
            _codex_pool_row("least-b", "least-b-token", priority=1, request_count=2),
        ],
        suppressed=("device_code",),
    )
    (codex_home / "config.yaml").write_text(
        "credential_pool_strategies:\n  openai-codex: least_used\n", encoding="utf-8")

    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import choose_pool_key

    runtime_pick = choose_pool_key(load_pool("openai-codex"), "openai-codex", mode="choose")
    assert runtime_pick is not None and runtime_pick.entry.id == "least-b"

    token, base_url, account_id = account_usage._resolve_codex_usage_credentials(None, None)

    assert (token, base_url, account_id) == ("least-b-token", _CODEX_USAGE_BASE_URL, None)
    rows = json.loads((codex_home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openai-codex"]
    assert {row["id"]: row["request_count"] for row in rows} == {"least-a": 10, "least-b": 2}


def test_codex_usage_reads_the_active_pool_entry_not_the_legacy_singleton(codex_home):
    """Regression for #171649: /usage reset and `hermes usage` target the pool account /usage shows."""
    _write_codex_store(
        codex_home,
        singleton=_codex_singleton("singleton-token"),
        rows=[
            _codex_pool_row("pool-a", "pool-a-token", priority=0),
            _codex_pool_row("seeded", "singleton-token", priority=1, source="device_code"),
        ],
    )

    token, base_url, account_id = account_usage._resolve_codex_usage_credentials(None, None)

    assert (token, base_url, account_id) == ("pool-a-token", _CODEX_USAGE_BASE_URL, None)


def test_codex_usage_forced_refresh_renews_the_active_pool_entry(codex_home, monkeypatch):
    """A 401 retry refreshes the pool row usage selects, never a lower-priority singleton."""
    _write_codex_store(
        codex_home,
        singleton=_codex_singleton("singleton-token"),
        rows=[
            _codex_pool_row("busy", "busy-token", priority=0, request_count=10),
            _codex_pool_row("idle", "idle-token", priority=1, request_count=2),
        ],
        suppressed=("device_code",),
    )
    (codex_home / "config.yaml").write_text(
        "credential_pool_strategies:\n  openai-codex: least_used\n", encoding="utf-8")
    import hermes_cli.auth as auth_mod

    refreshed = []

    def fake_refresh(access_token, refresh_token):
        refreshed.append((access_token, refresh_token))
        return {"access_token": "idle-token-fresh", "refresh_token": "idle-rt-fresh",
                "last_refresh": "2026-12-18T01:00:00Z"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh)

    token, base_url, account_id = account_usage._resolve_codex_usage_credentials(None, None, force_refresh=True)

    assert (token, base_url, account_id) == ("idle-token-fresh", _CODEX_USAGE_BASE_URL, None)
    assert refreshed == [("idle-token", "idle-token-rt")]
    store = json.loads((codex_home / "auth.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in store["credential_pool"]["openai-codex"]}
    assert (rows["idle"]["access_token"], rows["idle"]["refresh_token"]) == ("idle-token-fresh", "idle-rt-fresh")
    assert rows["busy"]["access_token"] == "busy-token"
    assert store["providers"]["openai-codex"]["tokens"]["access_token"] == "singleton-token"


def test_codex_usage_keeps_the_singleton_account_id_when_the_pool_holds_the_same_login(codex_home, monkeypatch):
    """A pool seeded from the singleton is not a different account: keep the singleton path and its header."""
    _write_codex_store(codex_home, singleton=_codex_singleton("singleton-token"))
    calls = []

    def fake_get_json(url, headers, *, timeout):
        calls.append({"url": url, "headers": headers})
        return {"plan_type": "plus", "rate_limit": {
            "primary_window": {"used_percent": 10}, "secondary_window": {"used_percent": 2}},
            "credits": {"has_credits": False}}

    monkeypatch.setattr(account_usage, "_get_json", fake_get_json)

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert calls[0]["headers"]["Authorization"] == "Bearer singleton-token"
    assert calls[0]["headers"]["ChatGPT-Account-ID"] == "acct-singleton"
    store = json.loads((codex_home / "auth.json").read_text(encoding="utf-8"))
    seeded = next(row for row in store["credential_pool"]["openai-codex"] if row["source"] == "device_code")
    assert seeded["access_token"] == "singleton-token"


def test_codex_usage_explicit_singleton_refresh_stays_on_the_singleton(codex_home, monkeypatch):
    """An explicit live-agent singleton key refreshes that login, not a higher-priority pool row."""
    _write_codex_store(
        codex_home,
        singleton=_codex_singleton("singleton-token"),
        rows=[
            _codex_pool_row("pool-a", "pool-a-token", priority=0),
            _codex_pool_row("seeded", "singleton-token", priority=1, source="device_code"),
        ],
    )
    import hermes_cli.auth as auth_mod

    refreshed = []

    def fake_refresh(access_token, refresh_token, **kwargs):
        refreshed.append((access_token, refresh_token))
        return {"access_token": "singleton-token-fresh", "refresh_token": "singleton-token-rt-fresh",
                "last_refresh": "2026-12-18T01:00:00Z"}

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh)

    token, base_url, account_id = account_usage._resolve_codex_usage_credentials(
        None, "singleton-token", force_refresh=True)

    assert (token, base_url, account_id) == ("singleton-token-fresh", _CODEX_USAGE_BASE_URL, "acct-singleton")
    assert refreshed == [("singleton-token", "singleton-token-rt")]
    store = json.loads((codex_home / "auth.json").read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in store["credential_pool"]["openai-codex"]}
    assert rows["pool-a"]["access_token"] == "pool-a-token"
    assert rows["seeded"]["access_token"] == "singleton-token-fresh"
    assert store["providers"]["openai-codex"]["tokens"]["access_token"] == "singleton-token-fresh"


def test_codex_usage_401_retry_refreshes_the_selected_pool_account_not_a_new_pick(
        codex_home, monkeypatch, codex_usage_payload):
    """The 401 retry stays on the account chosen before the 401 even when a fresh pick would differ."""
    _write_codex_store(
        codex_home,
        singleton=_codex_singleton("singleton-token"),
        rows=[
            _codex_pool_row("chosen", "chosen-token", priority=0, request_count=0),
            _codex_pool_row("other", "other-token", priority=1, request_count=10),
        ],
        suppressed=("device_code",),
    )
    (codex_home / "config.yaml").write_text(
        "credential_pool_strategies:\n  openai-codex: least_used\n", encoding="utf-8")
    import hermes_cli.auth as auth_mod

    refreshed = []
    request_calls = []

    def fake_refresh(access_token, refresh_token, **kwargs):
        refreshed.append(access_token)
        return {"access_token": f"{access_token}-fresh", "refresh_token": f"{refresh_token}-fresh",
                "last_refresh": "2026-12-18T01:00:00Z"}

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, headers):
            token = headers["Authorization"].removeprefix("Bearer ")
            request_calls.append(token)
            if len(request_calls) == 1:
                # A fresh least_used pick would now choose `other`; the pinned retry must not re-pick.
                store = json.loads((codex_home / "auth.json").read_text(encoding="utf-8-sig"))
                for row in store["credential_pool"]["openai-codex"]:
                    row["request_count"] = 50 if row["id"] == "chosen" else 1
                (codex_home / "auth.json").write_text(json.dumps(store), encoding="utf-8")
                return _FakeResponse({}, status_code=401)
            return _FakeResponse(codex_usage_payload)

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh)
    monkeypatch.setattr(account_usage.httpx, "Client", lambda timeout: Client())

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert refreshed == ["chosen-token"]
    assert request_calls == ["chosen-token", "chosen-token-fresh"]


def test_codex_usage_pool_only_least_used_follows_the_pool_strategy(codex_home):
    """With no singleton at all, usage still uses strategy selection instead of the first usable row."""
    _write_codex_store(
        codex_home,
        singleton=None,
        rows=[
            _codex_pool_row("least-a", "least-a-token", priority=0, request_count=10),
            _codex_pool_row("least-b", "least-b-token", priority=1, request_count=2),
        ],
    )
    (codex_home / "config.yaml").write_text(
        "credential_pool_strategies:\n  openai-codex: least_used\n", encoding="utf-8")

    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import choose_pool_key

    runtime_pick = choose_pool_key(load_pool("openai-codex"), "openai-codex", mode="choose")
    assert runtime_pick is not None and runtime_pick.entry.id == "least-b"

    token, base_url, account_id = account_usage._resolve_codex_usage_credentials(None, None)

    assert (token, base_url, account_id) == ("least-b-token", _CODEX_USAGE_BASE_URL, None)
    rows = json.loads((codex_home / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["openai-codex"]
    assert {row["id"]: row["request_count"] for row in rows} == {"least-a": 10, "least-b": 2}


def _codex_jwt(account_id, sub="user"):
    def encode(part):
        return base64.urlsafe_b64encode(json.dumps(part).encode()).decode().rstrip("=")
    return (f"{encode({'alg': 'none'})}."
            f"{encode({'sub': sub, 'https://api.openai.com/auth': {'chatgpt_account_id': account_id}})}.sig")


def test_codex_singleton_to_pool_fallback_drops_the_singleton_account_header(
        codex_home, monkeypatch, codex_usage_payload):
    """A terminal singleton refresh failure may resolve another pool row; that row keeps its own JWT identity."""
    singleton_token = _codex_jwt("acct-singleton")
    pool_token = _codex_jwt("acct-pool", "pool-user")
    pool_fresh = _codex_jwt("acct-pool", "pool-user")
    _write_codex_store(
        codex_home,
        singleton=_codex_singleton(singleton_token, account_id="acct-singleton"),
        rows=[
            _codex_pool_row("seeded", singleton_token, priority=0, source="device_code"),
            _codex_pool_row("pool-a", pool_token, priority=1),
        ],
    )
    import hermes_cli.auth as auth_mod
    import hermes_cli.auth_codex as auth_codex_mod

    refreshed = []

    def fake_refresh(access_token, refresh_token, **kwargs):
        refreshed.append(access_token)
        if access_token == singleton_token:
            raise account_usage.AuthError(
                "refresh token rejected", provider="openai-codex", code="codex_refresh_failed",
                relogin_required=True)
        return {"access_token": pool_fresh, "refresh_token": "pool-rt-fresh",
                "last_refresh": "2026-12-18T01:00:00Z"}

    request_headers = []

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get(self, url, headers):
            request_headers.append(dict(headers))
            if headers["Authorization"] == f"Bearer {singleton_token}":
                return _FakeResponse({}, status_code=401)
            return _FakeResponse(codex_usage_payload)

    monkeypatch.setattr(auth_mod, "refresh_codex_oauth_pure", fake_refresh)
    monkeypatch.setattr(auth_codex_mod, "_recover_codex_tokens_from_cli", lambda *a, **k: None)
    monkeypatch.setattr(account_usage.httpx, "Client", lambda timeout: Client())

    snapshot = account_usage.fetch_account_usage("openai-codex")

    assert snapshot is not None
    assert len(request_headers) == 2
    assert request_headers[0]["Authorization"] == f"Bearer {singleton_token}"
    assert request_headers[0]["ChatGPT-Account-ID"] == "acct-singleton"
    assert request_headers[1]["Authorization"] == f"Bearer {pool_fresh}"
    assert request_headers[1]["ChatGPT-Account-ID"] == "acct-pool"
    assert refreshed == [singleton_token, pool_token]
