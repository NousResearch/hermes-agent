"""A profile importing the shared Nous sign-in checks its portal_base_url before the refresh.

``_try_import_shared_nous_state`` rehydrates a profile from the cross-profile store with a forced
refresh, which POSTs the stored refresh token to the stored Portal URL. That file is not the
profile's own sign-in, so its URL gets the same host-and-scheme gate as ``resolve_nous_access_token``
and ``resolve_nous_runtime_credentials``, and the operator's ``HERMES_PORTAL_BASE_URL`` /
``NOUS_PORTAL_BASE_URL`` override still wins outright. When that gate names another host than the
file does, the import is skipped: the token would only be rejected there.
A sign-in's own state (``refresh_nous_oauth_from_state`` called by the login) keeps the Portal the
operator signed in at.
"""

from __future__ import annotations

import base64
import json
import logging
import time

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


STAGING = "https://portal.staging-nousresearch.com"


@pytest.mark.parametrize("stored", [
    "http://portal.nousresearch.com",  # the production host over plain http
    "portal.nousresearch.com",         # the production host with no scheme
    "//portal.nousresearch.com",
    "https://portal.nousresearch.com ",  # stray whitespace
])
def test_shared_import_reaches_the_production_portal_over_https_only(refresh_urls, import_shared, caplog, stored):
    """Same Portal, so the token is still good there: the import goes ahead on the healed URL."""
    with caplog.at_level(logging.WARNING, logger="hermes_cli.auth_nous"):
        imported = import_shared(stored)

    assert refresh_urls == [DEFAULT_NOUS_PORTAL_URL]
    assert imported is not None and imported["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    # The refreshed state is written back, so the next import starts from the healed URL.
    assert auth_mod._read_shared_nous_state()["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    if stored.strip() != DEFAULT_NOUS_PORTAL_URL:
        assert any("ignoring invalid portal_base_url" in rec.getMessage() for rec in caplog.records)


def test_shared_import_reads_the_retired_production_address_as_the_default_portal(refresh_urls, import_shared):
    """``auth.json`` maps ``api.nousresearch.com`` to the default Portal when it loads; an older
    shared store can still hold it, and its token belongs to the same Portal."""
    imported = import_shared("https://api.nousresearch.com")

    assert refresh_urls == [DEFAULT_NOUS_PORTAL_URL]
    assert imported is not None and imported["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL
    assert auth_mod._read_shared_nous_state()["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL


@pytest.mark.parametrize("stored, override", [
    ("https://portal.example.net", None),        # host outside the allowlist
    (STAGING, None),                             # a staging sign-in, importing profile has no override
    ("portal.staging-nousresearch.com", None),   # the same without a scheme
    ("https://[portal.nousresearch.com", None),  # unparseable authority
    ("https://api.nousresearch.com", STAGING),   # the retired production address
    ("https://portal.nousresearch.com", STAGING),  # a production sign-in under a staging override
    ("", STAGING),                               # blank means the default Portal
])
def test_shared_import_is_skipped_when_the_gate_names_another_portal(
        refresh_urls, import_shared, monkeypatch, stored, override):
    """A refresh token is only good at the Portal that issued it, and a terminal rejection clears
    the shared file for every profile. So when the gate (or the operator override) would send it
    to another host, nothing is sent, the file stays as it was, and the caller signs in instead."""
    if override:
        monkeypatch.setenv("HERMES_PORTAL_BASE_URL", override)

    def rejecting_refresh(**kwargs):
        refresh_urls.append(kwargs["portal_base_url"])
        raise auth_mod.AuthError("Refresh token is invalid", provider="nous", code="invalid_grant", relogin_required=True)

    monkeypatch.setattr(auth_mod, "_refresh_access_token", rejecting_refresh)

    imported = import_shared(stored)

    assert refresh_urls == []
    assert imported is None
    assert json.loads(auth_mod._nous_shared_store_path().read_text())["portal_base_url"] == stored


@pytest.mark.parametrize("portal_base_url", [
    "https://portal.nousresearch.com:443", "http://localhost:3000", "http://127.0.0.1:3000"])
def test_shared_import_uses_a_trusted_portal_url_unchanged(refresh_urls, import_shared, portal_base_url):
    imported = import_shared(portal_base_url)

    assert refresh_urls == [portal_base_url]
    assert imported is not None and imported["portal_base_url"] == portal_base_url


def test_shared_import_reads_a_blank_stored_url_as_the_default_portal(refresh_urls, import_shared):
    imported = import_shared("  ")

    assert refresh_urls == [DEFAULT_NOUS_PORTAL_URL]
    assert imported is not None and imported["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL


@pytest.mark.parametrize("stored", [STAGING + "/", STAGING + " ", "portal.staging-nousresearch.com"])
def test_shared_import_uses_the_operator_override_for_its_own_portal(
        refresh_urls, import_shared, monkeypatch, stored):
    """The documented dev/staging override is trusted operator config and bypasses the allowlist:
    a staging deployment imports a staging sign-in at the staging Portal."""
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", STAGING)

    imported = import_shared(stored)

    assert refresh_urls == [STAGING]
    assert imported is not None and imported["portal_base_url"] == STAGING


@pytest.mark.parametrize("override", [None, STAGING])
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


UNPARSEABLE = "https://[portal.nousresearch.com"


def _sign_in(tag: str, *, issued: int, ttl: int, portal_base_url: str) -> dict:
    """A Nous sign-in of one account whose access token was issued *issued* seconds from now."""
    def part(claims: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(claims).encode()).rstrip(b"=").decode()

    now = int(time.time())
    claims = {"sub": "user-1", "scope": auth_mod.DEFAULT_NOUS_SCOPE, "iat": now + issued, "exp": now + issued + ttl}
    return {
        "access_token": f"{part({'alg': 'none'})}.{part(claims)}.sig", "refresh_token": f"refresh-{tag}",
        "client_id": "hermes-cli", "scope": auth_mod.DEFAULT_NOUS_SCOPE, "portal_base_url": portal_base_url,
        "expires_at": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(now + issued + ttl))}


@pytest.fixture
def adopt_shared(tmp_path, monkeypatch):
    """A profile with an expired sign-in next to a newer shared one with an unparseable Portal URL;
    returns the list that records the Portal URL of every refresh POST."""
    for name in ("HERMES_PORTAL_BASE_URL", "NOUS_PORTAL_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    posted: list[str] = []
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    monkeypatch.setattr(auth_mod, "_RESOLVE_TOKEN_CACHE", {})

    def refresh(*, client, portal_base_url, client_id, refresh_token, scope=None):
        posted.append(portal_base_url)
        fresh = _sign_in("fresh", issued=0, ttl=3600, portal_base_url=portal_base_url)
        return {"access_token": fresh["access_token"], "refresh_token": "refresh-fresh", "expires_in": 3600}

    monkeypatch.setattr(auth_mod, "_refresh_access_token", refresh)
    monkeypatch.setattr(auth_nous, "_refresh_access_token", refresh)

    def seed(*, shared_ttl: int) -> list[str]:
        for path, payload in (
                (tmp_path / "hermes" / "auth.json", {"version": 1, "active_provider": "nous", "providers": {
                    "nous": _sign_in("old", issued=-9000, ttl=900, portal_base_url=DEFAULT_NOUS_PORTAL_URL)}}),
                (auth_mod._nous_shared_store_path(),
                 _sign_in("shared", issued=-1000, ttl=shared_ttl, portal_base_url=UNPARSEABLE))):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(payload))
        return posted

    return seed


@pytest.mark.parametrize("resolve", ["resolve_nous_access_token", "resolve_nous_runtime_credentials"])
@pytest.mark.parametrize("shared_ttl, refreshes", [(900, [DEFAULT_NOUS_PORTAL_URL]), (9000, [])])
def test_an_unparseable_portal_url_adopted_from_the_shared_store_does_not_stop_a_profile(
        adopt_shared, monkeypatch, resolve, shared_ttl, refreshes):
    """A profile adopts a sibling's newer tokens together with the Portal URL beside them. A URL that
    does not parse reads as the default, before the refresh and again when ``auth.json``, which now
    holds it, is loaded the next time."""
    posted = adopt_shared(shared_ttl=shared_ttl)

    getattr(auth_mod, resolve)()
    assert posted == refreshes

    monkeypatch.setattr(auth_mod, "_RESOLVE_TOKEN_CACHE", {})
    getattr(auth_mod, resolve)()
    assert posted == refreshes
    state = auth_mod.get_provider_auth_state("nous")
    assert state["refresh_token"] == ("refresh-fresh" if refreshes else "refresh-shared")
