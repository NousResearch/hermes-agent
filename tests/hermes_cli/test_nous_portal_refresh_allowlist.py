"""A state-driven Nous refresh checks portal_base_url before it sends the refresh token.

``refresh_nous_oauth_from_state`` takes its Portal URL from the caller's state. On the shared-store import that state is the cross-profile file, so it gets
the same host-and-scheme gate as ``resolve_nous_access_token`` and
``resolve_nous_runtime_credentials``: an untrusted value heals to the default before the POST, and
the operator's ``HERMES_PORTAL_BASE_URL`` / ``NOUS_PORTAL_BASE_URL`` override still wins outright.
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


def _refresh(portal_base_url: str, **kwargs) -> dict:
    return refresh_nous_oauth_from_state(
        {"access_token": "old-token", "refresh_token": "refresh-abc", "client_id": "hermes-cli",
         "portal_base_url": portal_base_url, "inference_base_url": "https://inference-api.nousresearch.com"},
        **kwargs)


@pytest.mark.parametrize("portal_base_url", [
    "https://portal.example.net",        # host outside the allowlist
    "http://portal.nousresearch.com",    # allowlisted host over plain http
    "portal.nousresearch.com",           # no scheme, so no host
    "https://[portal.nousresearch.com",  # unparseable authority
])
def test_untrusted_portal_url_heals_to_default_before_the_refresh(refresh_urls, caplog, portal_base_url):
    with caplog.at_level(logging.WARNING, logger="hermes_cli.auth_nous"):
        result = _refresh(portal_base_url, force_refresh=True)

    assert refresh_urls == [DEFAULT_NOUS_PORTAL_URL]
    assert result["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    assert any("ignoring invalid portal_base_url" in rec.getMessage() for rec in caplog.records)


@pytest.mark.parametrize("portal_base_url", [
    "https://portal.nousresearch.com", "http://localhost:3000", "http://127.0.0.1:3000"])
def test_trusted_portal_url_is_used_unchanged(refresh_urls, portal_base_url):
    result = _refresh(portal_base_url, force_refresh=True)

    assert refresh_urls == [portal_base_url]
    assert result["portal_base_url"] == portal_base_url


def test_operator_override_wins_outright(refresh_urls, monkeypatch):
    """The documented dev/staging override is trusted operator config: it bypasses the allowlist
    and replaces whatever the state carries."""
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", "https://portal.staging-nousresearch.com")

    result = _refresh("https://portal.example.net", force_refresh=True)

    assert refresh_urls == ["https://portal.staging-nousresearch.com"]
    assert result["portal_base_url"] == "https://portal.staging-nousresearch.com"


def test_state_is_healed_even_when_no_refresh_is_needed(refresh_urls, monkeypatch):
    """With a still-usable access token nothing is POSTed, but the returned state (which callers
    persist) no longer carries the untrusted URL into the next refresh."""
    monkeypatch.setattr(auth_nous, "_state_invoke_jwt_status", lambda state, token: None)

    result = _refresh("https://portal.example.net")

    assert refresh_urls == []
    assert result["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL


def test_shared_store_import_never_refreshes_against_a_stored_foreign_portal(
        refresh_urls, tmp_path, monkeypatch):
    """The real entry point: a profile rehydrating from the cross-profile store sends the stored
    refresh token to the default Portal, and hands back healed state, when the file names another."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    store = auth_mod._nous_shared_store_path()
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({
        "access_token": "shared-access", "refresh_token": "shared-refresh", "client_id": "hermes-cli",
        "portal_base_url": "https://portal.example.net",
        "inference_base_url": "https://inference-api.nousresearch.com/v1"}))

    imported = auth_mod._try_import_shared_nous_state()

    assert refresh_urls == [DEFAULT_NOUS_PORTAL_URL]
    assert imported is not None and imported["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    assert auth_mod._read_shared_nous_state()["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
