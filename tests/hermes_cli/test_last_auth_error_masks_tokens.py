"""``last_auth_error.message`` keeps the provider's words but none of the credentials they repeat."""

from __future__ import annotations

import base64
import json

import httpx
import pytest

from agent.credential_pool import load_pool
from hermes_cli import auth, auth_nous, auth_xai
from hermes_cli.auth import AuthError
from hermes_constants import get_hermes_home

ACCESS, REFRESH = "opaqueaccess7Kq2vXw9", "opaquerefresh5Tn8bLm3"  # no vendor prefix: only their value gives them away
KEYED = "client_secret=Zq81mPlw55xc"


def _rejected(provider: str, code: str = "invalid_grant") -> AuthError:
    return AuthError(f"invalid_grant: token {REFRESH} (access {ACCESS}) was revoked; {KEYED}",
                     provider=provider, code=code, relogin_required=True)


def _seed(provider: str, state: dict, pool: list | None = None) -> None:
    (get_hermes_home() / "auth.json").write_text(json.dumps({
        "version": 1, "active_provider": provider, "providers": {provider: state},
        "credential_pool": {provider: pool or []}}))


def _saved_state(provider: str) -> dict:
    return json.loads((get_hermes_home() / "auth.json").read_text())["providers"][provider]


def _pool_refresh(provider: str, code: str) -> dict:
    tokens = {"access_token": ACCESS, "refresh_token": REFRESH}
    nous = {**tokens, "client_id": "hermes-cli", "portal_base_url": "https://portal.example.org"}
    _seed(provider, nous if provider == "nous" else {"tokens": dict(tokens)},
          [{"id": "s", "label": "device_code", "auth_type": "oauth", "source": "device_code", **tokens}])
    pool = load_pool(provider)
    entry = next(e for e in pool.entries() if e.refresh_token == REFRESH)
    assert pool._recover_failed_refresh(entry, _rejected(provider, code)) is None
    return _saved_state(provider)


def _xai_direct() -> dict:
    _seed("xai-oauth", {"tokens": {"access_token": ACCESS, "refresh_token": REFRESH}})
    auth_xai._quarantine_xai_oauth_tokens(_rejected("xai-oauth"))
    return _saved_state("xai-oauth")


def _flat() -> dict:
    state = {"access_token": ACCESS, "refresh_token": REFRESH}
    auth._quarantine_flat_oauth_state(state, "minimax-oauth", _rejected("minimax-oauth"))
    return state


def _nous_direct() -> dict:
    state = {"access_token": ACCESS, "refresh_token": REFRESH}
    auth_nous._quarantine_nous_oauth_state(state, _rejected("nous"), reason="test")
    return state


@pytest.mark.parametrize("clean_up", [
    lambda: _pool_refresh("openai-codex", "codex_refresh_failed"),
    lambda: _pool_refresh("xai-oauth", "xai_refresh_failed"),
    lambda: _pool_refresh("nous", "invalid_grant"),
    _xai_direct, _flat, _nous_direct,
], ids=["pool-codex", "pool-xai", "pool-nous", "xai", "flat", "nous"])
def test_saved_error_repeats_no_credential(clean_up):
    marker = clean_up()["last_auth_error"]
    assert marker["relogin_required"] is True
    assert "invalid_grant" in marker["message"] and "was revoked" in marker["message"]
    for secret in (ACCESS, REFRESH, KEYED):
        assert secret not in marker["message"]


@pytest.mark.parametrize("shared_login", [False, True], ids=["own-login", "newer-shared-login"])
def test_nous_refresh_through_the_pool_saves_no_credential(monkeypatch, tmp_path, shared_login):
    """The refresh cleans up, then the pool cleans up again for the same error, when the tokens are already gone."""
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    sent = []

    def reject(_client, _url, *, headers, **_kwargs):
        sent.append(headers["x-nous-refresh-token"])
        return httpx.Response(400, json={
            "error": "invalid_grant", "error_description": f"token {sent[-1]} was revoked; {KEYED}"})

    monkeypatch.setattr(httpx.Client, "post", reject)
    login = {"client_id": "hermes-cli", "portal_base_url": "https://portal.nousresearch.com"}
    claims = base64.urlsafe_b64encode(b'{"sub": "user-1"}').decode().rstrip("=")
    access = f"e30.{claims}.sig"  # both logins are the same account
    own = {"access_token": access, "refresh_token": REFRESH, "obtained_at": "2026-01-01T00:00:00+00:00"}
    _seed("nous", {**login, **own},
          [{"id": "s", "label": "device_code", "auth_type": "oauth", "source": "device_code", **own}])
    rejected = REFRESH
    if shared_login:  # adopted during the refresh, so the pool's row never holds the token that is rejected
        rejected = "opaqueshared4Jd6sPz1"
        (tmp_path / "shared").mkdir()
        (tmp_path / "shared" / "nous_auth.json").write_text(json.dumps({
            **login, "access_token": access, "refresh_token": rejected, "obtained_at": "2026-02-01T00:00:00+00:00"}))
    pool = load_pool("nous")
    assert pool._refresh_entry(pool.entries()[0], force=True) is None
    assert sent == [rejected]
    marker = _saved_state("nous")["last_auth_error"]
    assert marker["reason"] == "credential_pool_refresh_failure" and "was revoked" in marker["message"]
    saved = (get_hermes_home() / "auth.json").read_text()
    assert rejected not in saved and KEYED not in saved


def test_xai_profile_falling_back_to_the_root_login_saves_no_credential(monkeypatch, tmp_path):
    """The rejected tokens come from the root auth.json; the profile entry that records the error never held them."""
    from hermes_cli.auth import resolve_xai_oauth_runtime_credentials

    root = tmp_path / "root"
    profile = root / "profiles" / "work"
    profile.mkdir(parents=True)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(profile))
    monkeypatch.setattr("hermes_cli.auth._global_auth_file_path", lambda: root / "auth.json")
    for home, tokens in ((root, {"access_token": ACCESS, "refresh_token": REFRESH}), (profile, {})):
        (home / "auth.json").write_text(json.dumps({"version": 1, "providers": {"xai-oauth": {
            "tokens": tokens, "discovery": {"token_endpoint": "https://auth.x.ai/oauth2/token"}}}}))

    def reject(*_args, **_kwargs):
        raise _rejected("xai-oauth", "xai_refresh_failed")

    monkeypatch.setattr("hermes_cli.auth.refresh_xai_oauth_pure", reject)
    with pytest.raises(AuthError):
        resolve_xai_oauth_runtime_credentials(force_refresh=True)
    saved = (profile / "auth.json").read_text()
    assert "was revoked" in json.loads(saved)["providers"]["xai-oauth"]["last_auth_error"]["message"]
    assert ACCESS not in saved and REFRESH not in saved


@pytest.mark.parametrize("provider, code", [("openai-codex", "codex_refresh_failed"), ("xai-oauth", "xai_refresh_failed")])
def test_pool_masks_the_access_token_it_deletes(provider, code):
    """The saved login shares the row's refresh token but holds another access token; a kept row records the error too."""
    row = {"access_token": "opaquerowaccess3Hc8yRt5", "refresh_token": REFRESH}
    _seed(provider, {"tokens": {"access_token": ACCESS, "refresh_token": REFRESH}},
          [{"id": "m", "label": "mine", "auth_type": "oauth", "source": "manual:device_code", **row}])
    pool = load_pool(provider)
    entry = next(e for e in pool.entries() if e.id == "m")
    assert pool._recover_failed_refresh(entry, _rejected(provider, code)) is None
    assert "was revoked" in _saved_state(provider)["last_auth_error"]["message"]
    kept = next(e for e in pool.entries() if e.id == "m")
    assert "was revoked" in kept.last_error_message
    assert ACCESS not in (get_hermes_home() / "auth.json").read_text()
