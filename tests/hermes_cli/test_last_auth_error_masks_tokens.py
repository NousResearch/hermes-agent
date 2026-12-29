"""``last_auth_error.message`` keeps the provider's words but none of the credentials they repeat."""

from __future__ import annotations

import json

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
