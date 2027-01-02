"""A Codex usage-limit cooldown gates inference, not model listing.

The ``/models`` endpoint still answers for an account whose weekly limit is exhausted, so the
picker must list live with the cooling-down pool row's token instead of serving a stale or
hardcoded catalog until the reset — which can be days away.
"""

import base64
import json
import time
from unittest.mock import Mock

import httpx
import pytest

from hermes_cli import auth, auth_codex, model_setup_flows
from hermes_cli.auth import DEFAULT_CODEX_BASE_URL


def _jwt(offset_seconds: int) -> str:
    def _b64(payload: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).rstrip(b"=").decode("utf-8")

    return f"{_b64({'alg': 'none'})}.{_b64({'exp': int(time.time()) + offset_seconds})}.sig"


def _home(tmp_path, monkeypatch, entry: dict, *more: dict):
    from hermes_cli import codex_models

    home = tmp_path / "hermes"
    home.mkdir()
    (home / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"openai-codex": [entry, *more]}}), encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    seen: list = []
    monkeypatch.setattr(codex_models, "_fetch_models_from_api",
                        lambda token, **_kw: seen.append(token) or ["live-only-slug"])
    return seen


def _entry(token: str, **extra) -> dict:
    return {"id": "e0", "label": "device_code", "auth_type": "oauth", "source": "device_code",
            "priority": 0, "request_count": 0, "access_token": token, "refresh_token": "r",
            "base_url": DEFAULT_CODEX_BASE_URL, **extra}


@pytest.mark.parametrize("current,explicit", [("custom", "openai-codex"), ("openai-codex", "")])
def test_switch_to_quota_cooled_codex_reports_retry_not_missing_login(tmp_path, monkeypatch, current, explicit):
    from gateway.session_mutation_model import resolve_model_pick
    from persistence.core.errors import AuthorityRefusal

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    token = _jwt(86400)
    _home(tmp_path, monkeypatch, _entry(
        token, last_status="exhausted", last_error_code=429, last_error_reason="usage_limit_reached",
        last_error_reset_at=now + 3599.5))
    monkeypatch.setattr(auth_codex, "_probe_codex_pool_entry_quota_restored", lambda row: False)
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *a, **kw: {"accepted": True})
    with pytest.raises(AuthorityRefusal) as refusal:
        resolve_model_pick(raw_input="gpt-6.3-astra", current_provider=current, current_model="old-model",
                           current_api_key=token if not explicit else "", explicit_provider=explicit)
    assert refusal.value.reason == "model_resolution_failed"
    assert "quota exhausted (429)" in refusal.value.detail
    assert refusal.value.detail.count("retry after 3600s") == 1
    assert "auth add" not in refusal.value.detail


def test_switch_to_codex_uses_available_sibling_of_cooled_login(tmp_path, monkeypatch):
    from gateway.session_mutation_model import resolve_model_pick

    spare = _jwt(7200)
    _home(tmp_path, monkeypatch, _entry(
        _jwt(86400), last_status="exhausted", last_error_code=429, last_error_reason="usage_limit_reached",
        last_error_reset_at=time.time() + 3600), _entry(spare, id="e1", priority=1, refresh_token="other"))
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", lambda *a, **kw: {"accepted": True})
    result = resolve_model_pick(raw_input="gpt-6.3-astra", current_provider="custom", current_model="old-model",
                                explicit_provider="openai-codex")
    assert result.success and result.api_key == spare


@pytest.mark.parametrize("current,explicit", [("custom", "openai-codex"), ("openai-codex", "")])
@pytest.mark.parametrize("pool,status,delay", [
    ("single", 429, "600"), ("single", 429, "1.5"), ("single", 429, None), ("spare", 429, "600"),
    ("single", 503, "600"), ("single", 503, None), ("mixed", 429, "600"), ("probe", 429, "600"),
    ("probe", 429, None), ("probe", 503, "600"), ("mixed", 503, "1.5"), ("spare", 503, "600"),
])
def test_switch_after_pool_only_codex_refresh_failure(tmp_path, monkeypatch, current, explicit, pool, status, delay):
    from agent.credential_pool import load_pool
    from gateway.session_mutation_model import resolve_model_pick
    from hermes_cli.runtime_provider import resolve_runtime_provider
    from persistence.core.errors import AuthorityRefusal

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(auth, "_codex_quota_probe_cache", {})
    expired, spare = _jwt(-60), _jwt(7200)
    rows = [_entry(expired, source="manual:device_code")]
    if pool in ("mixed", "spare"):
        rows.append(_entry(spare, source="manual:device_code", id="e1", priority=1, refresh_token="other"))
    reset = now + 86400
    if pool in ("mixed", "probe"):
        # A different login, or the one being refreshed for a quota probe, already has a quota hold.
        rows[-1].update(last_status="exhausted", last_status_at=now, last_error_code=429,
                        last_error_reason="usage_limit_reached", last_error_reset_at=reset)
        monkeypatch.setattr(httpx.Client, "get", Mock(return_value=httpx.Response(429)))
    _home(tmp_path, monkeypatch, *rows)
    peer = load_pool("openai-codex")
    headers = {"Retry-After": delay} if delay else {}
    throttled = Mock(return_value=httpx.Response(status, headers=headers))
    monkeypatch.setattr(httpx.Client, "post", throttled)
    validate = Mock(return_value={"accepted": True})
    monkeypatch.setattr("hermes_cli.models_validate.validate_requested_model", validate)

    def pick():
        return resolve_model_pick(raw_input="gpt-6.3-astra", current_provider=current, current_model="old-model",
                                  current_api_key=expired if not explicit else "", explicit_provider=explicit)

    if pool == "spare":
        result = pick()
        assert result.success and result.api_key == spare
    else:
        with pytest.raises(AuthorityRefusal) as refusal:
            pick()
        assert refusal.value.reason == "model_resolution_failed"
        assert "auth add" not in refusal.value.detail and "86400s" not in refusal.value.detail
        assert ("429" if status == 429 else "temporarily unavailable") in refusal.value.detail
        if status == 503:
            assert "HTTP 503" in refusal.value.detail
        generic = "retry after the usage limit resets" if status == 429 else "retry"
        hint = {"600": "600s", "1.5": "2s", None: generic}[delay]
        assert refusal.value.detail.count(hint) == 1
        # A peer's save must carry the original deadline, not restart the timer or invent a wait.
        now += 0.25
        peer._persist()
        with pytest.raises(auth.AuthError) as again:
            resolve_runtime_provider(requested="openai-codex")
        assert not again.value.relogin_required
        assert again.value.code == auth.CODEX_RATE_LIMITED_CODE if status == 429 else again.value.retryable
        assert again.value.retry_after == (float(delay) - 0.25 if delay else None)
        if delay == "1.5":
            now += 2
            with pytest.raises(auth.AuthError) as later:
                resolve_runtime_provider(requested="openai-codex")
            assert later.value.code == again.value.code and later.value.retry_after is None
        validate.assert_not_called()
    throttled.assert_called_once()
    assert throttled.call_args.args[0] == auth_codex.CODEX_OAUTH_TOKEN_URL
    row = auth.read_credential_pool("openai-codex")[0]
    assert row["refresh_token"] == "r" and row["last_status"] == "exhausted"
    if pool in ("mixed", "probe"):
        assert auth.read_credential_pool("openai-codex")[-1]["last_error_reset_at"] == reset
    if pool != "probe" and status == 429:
        assert not row.get("last_error_reset_at")  # not an inference quota window
    # `hermes auth reset` loads its own pool. A long-lived session must not restore its old hint.
    now += 1
    assert load_pool("openai-codex").reset_status("e0") is not None
    peer._persist()
    cleared = auth.read_credential_pool("openai-codex")[0]
    assert not cleared.get("last_error_reason") and not cleared.get("refresh_retry_at")


@pytest.mark.parametrize("status", [429, 503])
@pytest.mark.parametrize("failed_first", [False, True])
@pytest.mark.parametrize("expired", [False, True])
def test_refresh_failure_during_quota_probe_is_not_hidden_by_another_login(
        tmp_path, monkeypatch, status, failed_first, expired):
    from hermes_cli.runtime_provider import resolve_runtime_provider

    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now)
    monkeypatch.setattr(auth, "_codex_quota_probe_cache", {})
    limited, failing = _jwt(7200), _jwt(-60 if expired else 3600)
    tokens = (failing, limited) if failed_first else (limited, failing)
    rows = [_entry(token, id=f"e{i}", priority=i, source="manual:device_code", refresh_token=f"r{i}",
                   last_status="exhausted", last_status_at=now, last_error_code=429,
                   last_error_reason="usage_limit_reached", last_error_reset_at=now + 86400)
            for i, token in enumerate(tokens)]
    _home(tmp_path, monkeypatch, *rows)

    def usage(url, *, headers):
        return httpx.Response(401 if headers["Authorization"] == f"Bearer {failing}" else 429)

    get = Mock(side_effect=usage)
    post = Mock(return_value=httpx.Response(status, headers={"Retry-After": "600"}))
    monkeypatch.setattr(httpx.Client, "get", get)
    monkeypatch.setattr(httpx.Client, "post", post)
    for wait in (600, 599):
        with pytest.raises(auth.AuthError) as error:
            resolve_runtime_provider(requested="openai-codex")
        assert error.value.retry_after == wait
        assert not error.value.relogin_required and str(status) in str(error.value)
        now += 1
    post.assert_called_once()
    assert get.call_count == (1 if expired else 2)
    assert [r["last_error_reset_at"] for r in auth.read_credential_pool("openai-codex")] == [
        r["last_error_reset_at"] for r in rows]


@pytest.mark.parametrize("status", [429, 503])
def test_mirrored_codex_refresh_wait_ends_on_success(tmp_path, monkeypatch, status):
    """A failed pool refresh must not immediately retry the same grant via its setup mirror."""
    from agent.credential_pool import load_pool
    from hermes_cli.runtime_provider import resolve_runtime_provider

    expired, fresh = _jwt(-60), _jwt(7200)
    _home(tmp_path, monkeypatch, _entry(expired))
    auth._save_codex_tokens({"access_token": expired, "refresh_token": "r"})
    post = Mock(return_value=httpx.Response(status, headers={"Retry-After": "600"}))
    monkeypatch.setattr(httpx.Client, "post", post)
    for _ in range(2):
        with pytest.raises(auth.AuthError) as refused:
            resolve_runtime_provider(requested="openai-codex")
        assert not refused.value.relogin_required and 599 < refused.value.retry_after <= 600
    post.assert_called_once()

    peer = load_pool("openai-codex")  # another process last saw the failed refresh
    post.return_value = httpx.Response(200, json={"access_token": fresh, "refresh_token": "rotated"})
    assert auth.resolve_codex_runtime_credentials(force_refresh=True)["api_key"] == fresh
    assert post.call_count == 2
    row = auth.read_credential_pool("openai-codex")[0]
    assert row["access_token"] == fresh and not row.get("last_error_reason") and not row.get("refresh_retry_at")
    assert peer.set_extra("e0", note="unrelated change") is not None
    row = auth.read_credential_pool("openai-codex")[0]
    assert row["access_token"] == fresh and row["refresh_token"] == "rotated"
    assert not row.get("last_error_reason") and not row.get("refresh_retry_at")
    assert row.get("last_status") != "exhausted"
    assert resolve_runtime_provider(requested="openai-codex")["api_key"] == fresh


@pytest.mark.parametrize("status", [503, None])
def test_catalog_can_still_list_during_another_logins_refresh_outage(tmp_path, monkeypatch, status):
    from hermes_cli.models import _codex_catalog

    now, live = time.time(), _jwt(86400)
    benched = _entry(_jwt(-60), source="manual:device_code", last_status="exhausted", last_status_at=now,
                     last_error_code=status, last_error_reason="refresh_unavailable", last_error_reset_at=now + 30)
    limited = _entry(live, source="manual:device_code", id="e1", priority=1, refresh_token="other",
                     last_status="exhausted", last_status_at=now, last_error_code=429,
                     last_error_reason="usage_limit_reached", last_error_reset_at=now + 86400)
    seen = _home(tmp_path, monkeypatch, benched, limited)
    store = tmp_path / "hermes" / "auth.json"
    before = store.read_bytes()
    post = Mock(side_effect=AssertionError("catalog must not refresh"))
    monkeypatch.setattr(httpx.Client, "post", post)
    assert "live-only-slug" in _codex_catalog("openai-codex", True)
    assert seen == [live] and store.read_bytes() == before
    post.assert_not_called()


def test_exhausted_pool_row_still_lists_live(tmp_path, monkeypatch):
    from hermes_cli.models import _codex_catalog

    token = _jwt(86400)
    seen = _home(tmp_path, monkeypatch, _entry(
        token, last_status="exhausted", last_error_code=429, last_error_reason="usage_limit_reached",
        last_error_reset_at=time.time() + 3 * 86400))

    models = _codex_catalog("openai-codex", True)

    assert seen == [token]
    assert "live-only-slug" in models


def test_expired_token_in_cooldown_does_not_list_live(tmp_path, monkeypatch):
    from hermes_cli.codex_models import codex_catalog_credential_identity
    from hermes_cli.models import _codex_catalog

    seen = _home(tmp_path, monkeypatch, _entry(
        _jwt(-60), last_status="exhausted", last_error_code=429, last_error_reason="usage_limit_reached",
        last_error_reset_at=time.time() + 3 * 86400))

    models = _codex_catalog("openai-codex", True)

    assert seen == []
    assert models and "live-only-slug" not in models
    # Expired is its own per-route cache state, not "no credentials".
    assert codex_catalog_credential_identity().startswith("expired\n")

def test_setup_skips_expired_quota_row_when_runtime_cannot_recover(tmp_path, monkeypatch):
    seen = _home(tmp_path, monkeypatch, _entry(
        _jwt(-60), source="manual:device_code", last_status="exhausted", last_error_code=429,
        last_status_at=time.time(), last_error_reset_at=time.time() + 3600))
    monkeypatch.setattr(auth_codex, "_probe_codex_pool_entry_quota_restored", lambda entry: None)
    monkeypatch.setattr("builtins.input", lambda prompt="": "1")
    confirm = {}
    monkeypatch.setattr(auth, "_prompt_model_selection", lambda *a, **kw: confirm.update(kw))

    model_setup_flows._model_flow_openai_codex({})

    assert not seen
    assert confirm["confirm_api_key"] == ""



def test_expired_first_cooling_row_falls_through_to_a_live_one(tmp_path, monkeypatch):
    from hermes_cli.codex_models import codex_catalog_credential_identity
    from hermes_cli.models import _codex_catalog

    cooling = {"last_status": "exhausted", "last_error_code": 429,
               "last_error_reason": "usage_limit_reached", "last_error_reset_at": time.time() + 3 * 86400}
    live = _jwt(86400)
    seen = _home(tmp_path, monkeypatch, _entry(_jwt(-60), **cooling),
                 {**_entry(live, **cooling), "id": "e1", "base_url": "https://gw.example/v1"})

    models = _codex_catalog("openai-codex", True)

    assert seen == [live]
    assert "live-only-slug" in models
    assert codex_catalog_credential_identity() != "missing"


def _write_auth(home, *, providers=None, pool=None) -> None:
    (home / "auth.json").write_text(json.dumps({
        "version": 1,
        "providers": providers or {},
        "credential_pool": {"openai-codex": pool or []},
    }), encoding="utf-8")


def _singleton(token: str) -> dict:
    return {"openai-codex": {
        "tokens": {"access_token": token, "refresh_token": "r"}, "auth_mode": "chatgpt"}}


def _catalog_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
    return home


def test_expired_refreshable_singleton_does_not_borrow_another_accounts_catalog(tmp_path, monkeypatch):
    """Runtime refreshes and selects a refreshable singleton, so discovery must not advertise
    another pool account's gated models in its place."""
    from hermes_cli import codex_models
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials
    from hermes_cli.codex_models import codex_catalog_credential_identity
    from hermes_cli.models import _codex_catalog

    home = _catalog_home(tmp_path, monkeypatch)
    expired, live = _jwt(-60), _jwt(86400)
    _write_auth(home, providers=_singleton(expired), pool=[
        _entry(expired),
        {**_entry(live), "id": "e1", "base_url": "https://gw.example/v1"},
    ])
    monkeypatch.setattr(codex_models, "_fetch_models_from_api",
                        lambda token, **_kw: ["gpt-6.2-sol"] if token == live else [])

    token, _route = resolve_codex_catalog_credentials()

    assert token == expired
    assert codex_catalog_credential_identity().startswith("expired\n")
    assert "gpt-6.2-sol" not in _codex_catalog("openai-codex", True)


def test_expired_unrefreshable_singleton_falls_through_to_live_pool_row(tmp_path, monkeypatch):
    """When the singleton has no refresh token (or its grant was terminally rejected), runtime
    uses the pool — so discovery falls through to an unexpired pool account."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials
    from hermes_cli.codex_models import codex_catalog_credential_identity

    home = _catalog_home(tmp_path, monkeypatch)
    expired, live = _jwt(-60), _jwt(86400)
    _write_auth(home, providers={"openai-codex": {"tokens": {"access_token": expired}, "auth_mode": "chatgpt"}}, pool=[
        {**_entry(live), "id": "e1", "base_url": "https://gw.example/v1"},
    ])

    token, route = resolve_codex_catalog_credentials()

    assert (token, route) == (live, "https://gw.example/v1")
    assert codex_catalog_credential_identity().startswith(live)


def test_expired_refreshable_pool_row_does_not_borrow_active_siblings_catalog(tmp_path, monkeypatch):
    """When two active pool rows exist and the first can still refresh, direct runtime resolution
    refreshes A — so discovery keeps A's identity and hides B's gated models."""
    from hermes_cli import codex_models
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials
    from hermes_cli.models import _codex_catalog

    home = _catalog_home(tmp_path, monkeypatch)
    expired, live = _jwt(-60), _jwt(86400)
    _write_auth(home, pool=[
        _entry(expired),
        {**_entry(live), "id": "e1", "base_url": "https://gw.example/v1"},
    ])
    monkeypatch.setattr(codex_models, "_fetch_models_from_api",
                        lambda token, **_kw: ["gpt-6.2-sol"] if token == live else [])

    token, _route = resolve_codex_catalog_credentials()

    assert token == expired
    assert "gpt-6.2-sol" not in _codex_catalog("openai-codex", True)


def test_expired_unrefreshable_pool_row_falls_through_to_live_non_cooling_sibling(tmp_path, monkeypatch):
    """When the first active pool row has no refresh grant, runtime falls through — so discovery
    picks an unexpired active sibling."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    live = _jwt(86400)
    _write_auth(home, pool=[
        _entry(_jwt(-60), refresh_token=""),
        {**_entry(live), "id": "e1", "base_url": "https://gw.example/v1"},
    ])

    assert resolve_codex_catalog_credentials() == (live, "https://gw.example/v1")


def test_expired_refreshable_pool_row_does_not_borrow_quota_cooled_sibling(tmp_path, monkeypatch):
    """If an active pool row can refresh while siblings are quota-limited, runtime refreshes the
    active row; discovery must not list a cooled sibling's gated models instead."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    expired, live = _jwt(-60), _jwt(86400)
    cooling = {"last_status": "exhausted", "last_error_code": 429,
               "last_error_reason": "usage_limit_reached",
               "last_error_reset_at": time.time() + 3 * 86400}
    _write_auth(home, pool=[
        _entry(expired),
        {**_entry(live, **cooling), "id": "e1", "base_url": "https://gw.example/v1"},
    ])

    token, _route = resolve_codex_catalog_credentials()

    assert token == expired


def test_auth_failed_exhausted_row_never_precedes_quota_cooled_live_row(tmp_path, monkeypatch):
    """Auth-failed exhausted rows (401/token_invalidated) must be skipped so a valid quota-cooled
    row still supplies live catalog credentials."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    expired, auth_bad, quota_live = _jwt(-60), _jwt(86400), _jwt(86400)
    auth_failed = {"last_status": "exhausted", "last_error_code": 401,
                   "failure_reason": "auth", "last_error_message": "token_invalidated",
                   "last_error_reset_at": time.time() + 3600}
    cooling = {"last_status": "exhausted", "last_error_code": 429,
               "last_error_reason": "usage_limit_reached",
               "last_error_reset_at": time.time() + 3 * 86400}
    _write_auth(home, providers={"openai-codex": {"tokens": {"access_token": expired}, "auth_mode": "chatgpt"}}, pool=[
        {**_entry(auth_bad, **auth_failed), "id": "e_auth"},
        {**_entry(quota_live, **cooling), "id": "e_quota", "base_url": "https://gw.example/v1"},
    ])

    assert resolve_codex_catalog_credentials() == (quota_live, "https://gw.example/v1")


def test_dead_pool_row_never_supplies_catalog_credentials(tmp_path, monkeypatch):
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    dead = _jwt(86400)
    expired = _jwt(-60)
    _write_auth(home, pool=[
        {**_entry(dead), "id": "dead", "last_status": "dead", "base_url": "https://dead.example/v1"},
        {**_entry(expired), "id": "e1"},
    ])

    token, _route = resolve_codex_catalog_credentials()

    assert token == expired  # the expired state is still this principal's, never the dead row


def test_quota_exhausted_row_with_unknown_reset_sorts_behind_healthy_row(tmp_path, monkeypatch):
    """A 429-exhausted row with a missing or malformed reset timestamp counts as cooling so a
    healthy account wins, matching ``_codex_pool_cooling_rows``."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    expired, limited, healthy = _jwt(-60), _jwt(86400), _jwt(86400)
    for label, reset_extra in (("missing", {}), ("malformed", {"last_error_reset_at": "not-a-timestamp"})):
        home = tmp_path / f"hermes-{label}"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
        _write_auth(home, providers={"openai-codex": {"tokens": {"access_token": expired}, "auth_mode": "chatgpt"}}, pool=[
            {**_entry(limited, last_status="exhausted", last_error_code=429,
                      last_error_reason="usage_limit_reached", **reset_extra),
             "id": "e_lim", "base_url": "https://limited.example/v1"},
            {**_entry(healthy), "id": "e_ok", "base_url": "https://healthy.example/v1"},
        ])
        assert resolve_codex_catalog_credentials() == (healthy, "https://healthy.example/v1")


def test_terminally_rejected_singleton_with_mirrored_pool_row_falls_through(tmp_path, monkeypatch):
    """An expired singleton whose refresh grant was terminally rejected must fall through to a
    healthy sibling even when its mirrored pool row still carries the same refresh_token."""
    from hermes_cli.auth_codex import (
        _TERMINALLY_REJECTED_CODEX_GRANTS, _refresh_grant_fingerprint, resolve_codex_catalog_credentials)

    home = _catalog_home(tmp_path, monkeypatch)
    expired, live = _jwt(-60), _jwt(86400)
    rejected_rt = "rejected-grant-token"
    grant_fp = _refresh_grant_fingerprint(rejected_rt)
    _TERMINALLY_REJECTED_CODEX_GRANTS.add(grant_fp)
    try:
        _write_auth(home, providers={
            "openai-codex": {"tokens": {"access_token": expired, "refresh_token": rejected_rt}, "auth_mode": "chatgpt"}
        }, pool=[
            _entry(expired, refresh_token=rejected_rt),
            {**_entry(live), "id": "e1", "base_url": "https://healthy.example/v1"},
        ])
        assert resolve_codex_catalog_credentials() == (live, "https://healthy.example/v1")
    finally:
        _TERMINALLY_REJECTED_CODEX_GRANTS.discard(grant_fp)


def test_unexpired_auth_failed_pool_row_without_reset_skips_to_healthy_sibling(tmp_path, monkeypatch):
    """An unexpired pool row benched for a 401 with no reset timestamp must be skipped by both
    ``_pool_codex_credential`` and ``resolve_codex_catalog_credentials``."""
    from hermes_cli.auth_codex import resolve_codex_catalog_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    bad, healthy = _jwt(86400), _jwt(86400)
    _write_auth(home, pool=[
        {**_entry(bad, last_status="exhausted", last_error_code=401, failure_reason="auth"),
         "id": "e_bad", "base_url": "https://bad.example/v1"},
        {**_entry(healthy), "id": "e_ok", "base_url": "https://healthy.example/v1"},
    ])

    assert resolve_codex_catalog_credentials() == (healthy, "https://healthy.example/v1")


def test_non_quota_exhausted_sole_pool_row_recovers_after_cooldown(tmp_path, monkeypatch):
    """A sole pool row benched by a transient 500 or 401 must recover once its ``_exhausted_until``
    TTL or explicit reset timestamp has elapsed."""
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials

    live = _jwt(86400)
    stale_at = time.time() - 86400
    cases = (
        ("500-ttl", {"last_error_code": 500, "last_status_at": stale_at}),
        ("401-ttl", {"last_error_code": 401, "failure_reason": "auth", "last_status_at": stale_at}),
        ("401-reset", {"last_error_code": 401, "failure_reason": "auth", "last_error_reset_at": time.time() - 60}),
    )
    for label, extra in cases:
        home = tmp_path / f"hermes-{label}"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("CODEX_HOME", str(tmp_path / "no-codex-cli"))
        _write_auth(home, pool=[_entry(live, last_status="exhausted", **extra)])
        creds = resolve_codex_runtime_credentials(read_only=True)
        assert creds["source"] == "credential_pool"
        assert creds["api_key"] == live


def test_sole_quota_exhausted_row_without_reset_recovers_after_ttl(tmp_path, monkeypatch):
    """A sole 429 usage-limit row with no reset timestamp recovers once its ``_exhausted_until``
    TTL has passed, instead of raising ``codex_rate_limited`` forever."""
    from hermes_cli.auth_codex import resolve_codex_runtime_credentials

    home = _catalog_home(tmp_path, monkeypatch)
    live = _jwt(86400)
    _write_auth(home, pool=[_entry(
        live, last_status="exhausted", last_error_code=429,
        last_error_reason="usage_limit_reached", last_status_at=time.time() - 7200,
    )])
    monkeypatch.setattr(auth_codex, "_probe_codex_pool_entry_quota_restored", lambda entry: None)

    creds = resolve_codex_runtime_credentials(read_only=False)

    assert creds["source"] == "credential_pool"
    assert creds["api_key"] == live
