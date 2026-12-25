"""A profile importing the shared Nous sign-in checks its portal_base_url before the refresh.

``_try_import_shared_nous_state`` rehydrates a profile from the cross-profile store with a forced
refresh, which POSTs the stored refresh token to the stored Portal URL. That file is not the
profile's own sign-in, so its URL gets the same host-and-scheme gate as ``resolve_nous_access_token``
and ``resolve_nous_runtime_credentials``: an untrusted value heals to the default before the POST,
and the operator's ``HERMES_PORTAL_BASE_URL`` / ``NOUS_PORTAL_BASE_URL`` override still wins outright.
A sign-in's own state (``refresh_nous_oauth_from_state`` called by the login) keeps the Portal the
operator signed in at.
"""

from __future__ import annotations

import json
import logging

import pytest

from hermes_cli import auth as auth_mod
from hermes_cli import auth_nous
from hermes_cli.auth import DEFAULT_NOUS_PORTAL_URL, refresh_nous_oauth_from_state


@pytest.fixture
def refresh_urls(monkeypatch):
    """Record the Portal URL of every refresh POST instead of sending it."""
    seen: list[str] = []

    def fake_refresh_access_token(*, client, portal_base_url, client_id, refresh_token, scope=None):
        seen.append(portal_base_url)
        return {"access_token": "new-access-token", "refresh_token": "new-refresh-token", "expires_in": 3600}

    for name in ("HERMES_PORTAL_BASE_URL", "NOUS_PORTAL_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(auth_mod, "_refresh_access_token", fake_refresh_access_token)
    monkeypatch.setattr(auth_mod, "_assert_nous_inference_jwt_usable", lambda state: None)
    monkeypatch.setattr(auth_mod, "_select_nous_invoke_jwt", lambda state: None)
    return seen


@pytest.fixture
def import_shared(tmp_path, monkeypatch):
    """Write a shared store naming *portal_base_url*, then import it the way a new profile does."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))

    def run(portal_base_url: str):
        store = auth_mod._nous_shared_store_path()
        store.parent.mkdir(parents=True, exist_ok=True)
        store.write_text(json.dumps({
            "access_token": "shared-access", "refresh_token": "shared-refresh", "client_id": "hermes-cli",
            "portal_base_url": portal_base_url,
            "inference_base_url": "https://inference-api.nousresearch.com/v1"}))
        return auth_mod._try_import_shared_nous_state()

    return run


@pytest.mark.parametrize("portal_base_url", [
    "https://portal.example.net",        # host outside the allowlist
    "http://portal.nousresearch.com",    # allowlisted host over plain http
    "portal.nousresearch.com",           # no scheme, so no host
    "https://[portal.nousresearch.com",  # unparseable authority
])
def test_shared_import_heals_an_untrusted_portal_url_before_the_refresh(
        refresh_urls, import_shared, caplog, portal_base_url):
    with caplog.at_level(logging.WARNING, logger="hermes_cli.auth_nous"):
        imported = import_shared(portal_base_url)

    assert refresh_urls == [DEFAULT_NOUS_PORTAL_URL]
    assert imported is not None and imported["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    # The refreshed state is written back, so the next import starts from the healed URL.
    assert auth_mod._read_shared_nous_state()["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    assert any("ignoring invalid portal_base_url" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("portal_base_url", [
    "https://portal.nousresearch.com:443", "http://localhost:3000", "http://127.0.0.1:3000"])
def test_shared_import_uses_a_trusted_portal_url_unchanged(refresh_urls, import_shared, portal_base_url):
    imported = import_shared(portal_base_url)

    assert refresh_urls == [portal_base_url]
    assert imported is not None and imported["portal_base_url"] == portal_base_url


def test_shared_import_lets_the_operator_override_win(refresh_urls, import_shared, monkeypatch):
    """The documented dev/staging override is trusted operator config: it bypasses the allowlist
    and replaces whatever the shared file carries, as it does in the resolvers."""
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "https://portal.staging-nousresearch.com")

    imported = import_shared("https://portal.example.net")

    assert refresh_urls == ["https://portal.staging-nousresearch.com"]
    assert imported is not None and imported["portal_base_url"] == "https://portal.staging-nousresearch.com"


@pytest.mark.parametrize("override", [None, "https://portal.staging-nousresearch.com"])
def test_a_sign_in_keeps_the_portal_it_was_made_at(refresh_urls, monkeypatch, override):
    """The login hands ``refresh_nous_oauth_from_state`` the Portal the operator chose
    (``--portal-url``, the override or the provider default) with tokens that Portal just issued:
    the state it gets back, and persists, still names that Portal."""
    if override:
        monkeypatch.setenv("HERMES_PORTAL_BASE_URL", override)
    monkeypatch.setattr(auth_nous, "_state_invoke_jwt_status", lambda state, token: None)

    state = refresh_nous_oauth_from_state({
        "access_token": "fresh-access", "refresh_token": "fresh-refresh", "client_id": "hermes-cli",
        "portal_base_url": "https://portal.dev.example.net",
        "inference_base_url": "https://inference-api.nousresearch.com/v1"})

    assert refresh_urls == []
    assert state["portal_base_url"] == "https://portal.dev.example.net"
