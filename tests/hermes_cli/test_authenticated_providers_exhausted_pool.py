"""Regression test for #45759.

An all-exhausted credential pool holds entries but no *usable* credential.
``list_authenticated_providers`` must not treat such a provider as
authenticated -- otherwise an aggregator whose quota is spent gets matched
during no-provider ``/model`` resolution, wins the model name, and sticks as
the session provider (the "sticky provider fallback pollution" bug).
"""

import json
import os
import time

import pytest


def _store_exhausted_opencode_pool():
    """A real auth store whose opencode-go pool holds one entry, spent until an hour from now.

    Real state, not a patched ``load_pool``: a module first imported while such a patch is live
    (``hermes_cli.runtime_provider`` binds ``load_pool`` by name at import) keeps the fake for
    the rest of the process, so a later file's runtime resolution got this file's pool.
    """
    from hermes_constants import get_hermes_home

    now = time.time()
    entry = {"id": "x", "label": "spent", "auth_type": "api_key", "priority": 0, "source": "manual",
             "access_token": "sk-opencode-test", "last_status": "exhausted", "last_status_at": now,
             "last_error_code": 429, "last_error_reset_at": now + 3600}
    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}, "credential_pool": {"opencode-go": [entry]}}),
        encoding="utf-8")


@pytest.fixture(autouse=True)
def _strip_provider_env(monkeypatch):
    """Don't let real provider keys in the environment authenticate providers
    through a different code path than the pool gate under test."""
    for key in list(os.environ):
        if "OPENCODE" in key or key.endswith("_API_KEY"):
            monkeypatch.delenv(key, raising=False)


def test_exhausted_pool_provider_is_not_authenticated():
    """The fix: an exhausted pool is NOT authenticated. Fails on main, where
    the gate accepted any stored pool entry regardless of usability."""
    from hermes_cli.model_switch import get_authenticated_provider_slugs

    _store_exhausted_opencode_pool()
    slugs = get_authenticated_provider_slugs(current_provider="alibaba")
    assert "opencode-go" not in slugs


def test_opaque_legacy_pool_value_stays_visible():
    """Legacy token-style auth-store values have no parsed pool entries."""
    from hermes_cli.model_switch_providers import _credential_pool_is_usable
    from hermes_constants import get_hermes_home

    (get_hermes_home() / "auth.json").write_text(
        json.dumps({"version": 1, "credential_pool": {"opencode-go": "legacy-token"}}), encoding="utf-8")
    assert _credential_pool_is_usable("opencode-go", raw_pool_present=True)


def test_picker_shows_exhausted_pool_provider():
    """The interactive picker must include providers whose credential pool
    entries are all exhausted, so the user can still switch to a different
    model under the same provider."""
    from hermes_cli.model_switch_providers import list_picker_providers

    _store_exhausted_opencode_pool()
    providers = list_picker_providers(
        current_provider="alibaba",
        user_providers={},
        custom_providers=[],
    )
    slugs = [p["slug"] for p in providers]
    assert "opencode-go" in slugs, (
        "Picker must show exhausted-pool providers so the user can select "
        "a different model under the same provider"
    )


@pytest.mark.parametrize("failure", [
    {"last_status": "dead"}, {"last_error_reason": "invalid_grant"}, {"last_error_reason": "unauthorized_client"},
])
def test_terminal_oauth_pool_only_offers_sign_in(failure, monkeypatch):
    from hermes_cli.inventory import build_models_payload, load_picker_context
    from hermes_cli.model_switch_providers import _credential_pool_is_usable, list_authenticated_providers
    from hermes_constants import get_hermes_home

    slug = "qwen-oauth"
    entry = {"id": "a", "label": "test@gmail.com", "auth_type": "oauth", "source": "manual",
             "access_token": "unused", **failure}
    # A stale singleton must not short-circuit the pool verdict, even for the current provider.
    (get_hermes_home() / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {slug: {}}, "credential_pool": {slug: [entry]}}))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})
    assert not _credential_pool_is_usable(slug, raw_pool_present=True, for_picker=True)
    assert not _credential_pool_is_usable(slug)
    assert slug not in {row["slug"] for row in list_authenticated_providers(non_blocking_catalogs=True)}
    ctx = load_picker_context().with_overrides(current_provider=slug, current_model="saved")
    payload = build_models_payload(ctx, explicit_only=True, for_picker=True, picker_hints=True, non_blocking_catalogs=True)
    row = next(row for row in payload["providers"] if row["slug"] == slug)
    assert row["reauth_required"] and row["reauth_email"] == "test@gmail.com"
    assert row["warning"] == "Session for test@gmail.com expired. Reconnect to resume."
    assert not row["authenticated"] and not row["models"]


def test_terminal_oauth_row_does_not_hide_a_live_or_cooling_sibling():
    from hermes_cli.model_switch_providers import _credential_pool_is_usable
    from hermes_constants import get_hermes_home

    slug = "qwen-oauth"
    dead = {"auth_type": "oauth", "id": "a", "source": "manual", "access_token": "old", "last_status": "dead"}
    second = {"auth_type": "oauth", "id": "b", "source": "manual", "access_token": "new"}
    for cooling in (False, True):
        if cooling:
            second.update(last_status="exhausted", last_error_code=429, last_status_at=time.time(),
                          last_error_reset_at=time.time() + 3600)
        (get_hermes_home() / "auth.json").write_text(json.dumps({"credential_pool": {slug: [dead, second]}}))
        assert _credential_pool_is_usable(slug, for_picker=True)
        assert _credential_pool_is_usable(slug) is not cooling


def _picker_row(slug):
    from hermes_cli.inventory import build_models_payload, load_picker_context
    ctx = load_picker_context().with_overrides(current_provider=slug, current_model="saved")
    payload = build_models_payload(ctx, explicit_only=True, for_picker=True, picker_hints=True, non_blocking_catalogs=True)
    return next(row for row in payload["providers"] if row["slug"] == slug)


@pytest.mark.parametrize("bench", [True, False])
def test_refresh_cap_pause_is_not_an_expired_login(bench, monkeypatch):
    """The refresh cap saves ``token_invalidated`` as a temporary ``exhausted`` pause; only a real
    401 verdict (no bench) kills the grant."""
    from agent.credential_pool import load_pool
    from hermes_cli.auth import read_credential_pool
    from hermes_cli.model_switch_providers import _credential_pool_is_usable, expired_oauth_pools
    from hermes_constants import get_hermes_home

    slug = "qwen-oauth"
    (get_hermes_home() / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {slug: [
        {"id": "a", "label": "test@gmail.com", "auth_type": "oauth", "source": "manual", "access_token": "used"}]}}))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})
    load_pool(slug).mark_exhausted_and_rotate(
        status_code=401, error_context={"reason": "token_invalidated"}, credential_id="a", bench=bench)
    saved = read_credential_pool(slug)[0]
    assert (saved["last_status"], saved["last_error_reason"]) == ("exhausted" if bench else "dead", "token_invalidated")
    assert bool(expired_oauth_pools(slug)) is not bench
    assert _credential_pool_is_usable(slug, for_picker=True) is bench
    assert bool(_picker_row(slug).get("reauth_required")) is not bench


_CLEANUP = {"openai-codex": "codex_refresh_failed", "xai-oauth": "xai_refresh_failed", "nous": "invalid_grant"}


def _clean_up_dead_login(provider):
    """Store a singleton login with its seeded pool row, then run the pool's real terminal cleanup."""
    from agent.credential_pool import load_pool
    from hermes_cli.auth import AuthError, read_credential_pool
    from hermes_constants import get_hermes_home

    tokens = {"access_token": "dead-access", "refresh_token": "dead-refresh"}
    state = ({**tokens, "client_id": "hermes-cli", "portal_base_url": "https://portal.example.org"}
             if provider == "nous" else {"tokens": dict(tokens)})
    (get_hermes_home() / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": provider, "providers": {provider: state}, "credential_pool": {provider: [
            {"id": "s", "label": "device_code", "auth_type": "oauth", "source": "device_code", **tokens}]}}))
    pool = load_pool(provider)
    entry = next(e for e in pool.entries() if e.refresh_token == "dead-refresh")
    exc = AuthError("refresh rejected", provider=provider, code=_CLEANUP[provider], relogin_required=True)
    assert pool._recover_failed_refresh(entry, exc) is None
    store = json.loads((get_hermes_home() / "auth.json").read_text())
    assert not read_credential_pool(provider)  # the cleanup deleted its device-code rows
    assert store["providers"][provider]["last_auth_error"]["relogin_required"] is True
    return store


@pytest.mark.parametrize("provider", sorted(_CLEANUP))
def test_cleared_oauth_login_still_requires_sign_in(provider, monkeypatch):
    from hermes_cli.model_switch_providers import expired_oauth_pools

    monkeypatch.setattr("agent.models_dev.fetch_models_dev", lambda *a, **k: {})
    _clean_up_dead_login(provider)
    assert expired_oauth_pools(provider)[provider].message() == "Your session expired. Reconnect to resume."
    assert provider in expired_oauth_pools()
    row = _picker_row(provider)
    assert row["reauth_required"] and not row["models"]


@pytest.mark.parametrize("provider", sorted(_CLEANUP))
@pytest.mark.parametrize("newer", ["fresh_login", "live_row", "cooling_row"])
def test_newer_credential_wins_over_a_cleared_login(provider, newer, monkeypatch):
    from hermes_cli.model_switch_providers import expired_oauth_pools
    from hermes_constants import get_hermes_home

    store = _clean_up_dead_login(provider)
    if newer == "fresh_login":
        tokens = {"access_token": "new-access", "refresh_token": "new-refresh"}
        state = store["providers"][provider]
        state.update(tokens) if provider == "nous" else state.update(tokens=tokens)
    else:
        row = {"id": "m", "label": "manual", "auth_type": "oauth", "source": "manual:device_code",
               "access_token": "other-access", "refresh_token": "other-refresh"}
        if newer == "cooling_row":
            row.update(last_status="exhausted", last_error_code=429, last_status_at=time.time(),
                       last_error_reset_at=time.time() + 3600)
        store["credential_pool"][provider] = [row]
    (get_hermes_home() / "auth.json").write_text(json.dumps(store))
    assert provider not in expired_oauth_pools(provider)
    assert provider not in expired_oauth_pools()
