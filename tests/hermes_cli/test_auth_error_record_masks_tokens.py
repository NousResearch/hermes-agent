"""The ``last_auth_error`` record kept in auth.json never holds the tokens its quarantine removed.

A token endpoint can echo the rejected token in its error text. The tokens leave auth.json at that
point, but the record stays until the next login and is shown by status commands.
"""

import json

import pytest

from agent.credential_pool import load_pool
from agent.credential_pool import pool as pool_mod
from hermes_cli import auth as auth_mod
from hermes_cli import auth_nous
from hermes_cli.auth import AuthError
from tests.hermes_cli.test_nous_shared_store_freshness import _state as _nous_state

# Opaque on purpose: no known prefix, so only the caller's knowledge of the token can mask it.
_ACCESS = "opaqueaccess5511aa77"
_REFRESH = "opaquerefresh9922bb88"


def _error(provider, code="invalid_grant"):
    return AuthError(f"Refresh failed. Response: token {_REFRESH} for {_ACCESS} was revoked",
                     provider=provider, code=code, relogin_required=True)


def _home(tmp_path, monkeypatch, store):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "auth.json").write_text(json.dumps({"version": 1, **store}), encoding="utf-8")


def _saved(tmp_path, provider):
    text = (tmp_path / "auth.json").read_text(encoding="utf-8")
    return json.loads(text)["providers"][provider]["last_auth_error"]


def _assert_masked(record, code="invalid_grant"):
    assert _ACCESS not in record["message"] and _REFRESH not in record["message"]
    assert record["message"].startswith("Refresh failed. Response: token ")
    assert record["message"].endswith(" was revoked")
    assert record["code"] == code and record["relogin_required"] is True


def test_flat_state_record_masks_the_removed_tokens():
    state = {"access_token": _ACCESS, "refresh_token": _REFRESH, "region": "global"}
    auth_mod._quarantine_flat_oauth_state(state, "minimax-oauth", _error("minimax-oauth"))
    _assert_masked(state["last_auth_error"])
    assert "access_token" not in state and "refresh_token" not in state and state["region"] == "global"


def test_nous_record_masks_the_removed_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    state = {"access_token": _ACCESS, "refresh_token": _REFRESH}
    auth_mod._quarantine_nous_oauth_state(state, _error("nous"), reason="test")
    _assert_masked(state["last_auth_error"])
    assert "access_token" not in state and "refresh_token" not in state


def test_xai_record_masks_the_removed_tokens(tmp_path, monkeypatch):
    from hermes_cli.auth_xai import _quarantine_xai_oauth_tokens

    tokens = {"access_token": _ACCESS, "refresh_token": _REFRESH, "token_type": "Bearer"}
    _home(tmp_path, monkeypatch, {"providers": {"xai-oauth": {"tokens": tokens}}})
    _quarantine_xai_oauth_tokens(_error("xai-oauth"), tokens)
    _assert_masked(_saved(tmp_path, "xai-oauth"))
    assert _REFRESH not in (tmp_path / "auth.json").read_text(encoding="utf-8")


def test_codex_pool_record_masks_the_failed_rows_tokens(tmp_path, monkeypatch):
    _home(tmp_path, monkeypatch, {"providers": {"openai-codex": {
        "tokens": {"access_token": _ACCESS, "refresh_token": _REFRESH}}}})
    pool = load_pool("openai-codex")
    monkeypatch.setattr(pool_mod.auth_mod, "_is_terminal_codex_oauth_refresh_error", lambda exc: True)

    assert pool._recover_failed_refresh(pool.entries()[0], _error("openai-codex")) is None

    _assert_masked(_saved(tmp_path, "openai-codex"))
    assert _REFRESH not in (tmp_path / "auth.json").read_text(encoding="utf-8")


def test_nous_pool_record_masks_tokens_only_the_row_still_holds(tmp_path, monkeypatch):
    """Another process cleared the shared login first: the store no longer knows the tokens, the row does."""
    _home(tmp_path, monkeypatch, {"providers": {"nous": {"access_token": _ACCESS, "refresh_token": _REFRESH}}})
    pool = load_pool("nous")
    row = pool.entries()[0]
    _home(tmp_path, monkeypatch, {"providers": {"nous": {"client_id": "c"}}})
    monkeypatch.setattr(pool_mod.auth_mod, "_is_terminal_nous_refresh_error", lambda exc: True)

    assert pool._recover_failed_refresh(row, _error("nous")) is None

    _assert_masked(_saved(tmp_path, "nous"))


def test_nous_pool_keeps_a_rotated_token_masked(tmp_path, monkeypatch):
    """The refresh sent a newer token from the shared store, which the pool row never held."""
    row_state = _nous_state("K1", "opaquerowrefresh11", issued=-1000)
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared-login"))
    _home(tmp_path, monkeypatch, {"active_provider": "nous", "providers": {"nous": row_state}})
    pool = load_pool("nous")
    auth_nous._write_shared_nous_state(_nous_state("K2", _REFRESH, issued=-500, ttl=400), renewal=False)
    sent = []

    def refuse(*, refresh_token, **_kwargs):
        sent.append(refresh_token)
        raise _error("nous")

    monkeypatch.setattr(auth_mod, "_refresh_access_token", refuse)

    assert pool._refresh_entry(pool.entries()[0], force=True) is None

    assert sent == [_REFRESH]
    record = _saved(tmp_path, "nous")
    assert record["reason"] == "credential_pool_refresh_failure"
    assert record["message"].startswith("Refresh failed. Response: token *** for ")
    assert _REFRESH not in (tmp_path / "auth.json").read_text(encoding="utf-8")


def test_nous_pool_saves_a_later_errors_own_message(tmp_path, monkeypatch):
    """Another process was rejected and cleared the shared login; this pool's next refresh fails differently."""
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared-login"))
    row_state = _nous_state("K1", _REFRESH, issued=-1000)
    _home(tmp_path, monkeypatch, {"active_provider": "nous", "providers": {"nous": row_state}})
    pool = load_pool("nous")
    cleared = dict(row_state)
    auth_mod._quarantine_nous_oauth_state(cleared, _error("nous"), reason="runtime_access_refresh_failure")
    _home(tmp_path, monkeypatch, {"active_provider": "nous", "providers": {"nous": cleared}})

    assert pool._refresh_entry(pool.entries()[0], force=True) is None

    record = _saved(tmp_path, "nous")
    assert record["reason"] == "credential_pool_refresh_failure"
    assert (record["code"], record["message"]) == (
        "nous_auth_missing_access_token", "No access token found for Nous Portal login.")


def test_xai_profile_record_masks_the_global_sign_ins_tokens(tmp_path, monkeypatch):
    """The profile's own entry is empty, so the refresh sends the tokens of the global sign-in."""
    root, profile = tmp_path / "root", tmp_path / "root" / "profiles" / "work"
    profile.mkdir(parents=True)
    _home(root, monkeypatch, {"providers": {"xai-oauth": {
        "tokens": {"access_token": _ACCESS, "refresh_token": _REFRESH},
        "discovery": {"token_endpoint": "https://auth.x.ai/oauth2/token"}}}})
    before = (root / "auth.json").read_bytes()
    _home(profile, monkeypatch, {"providers": {"xai-oauth": {"tokens": {}}}})

    def refuse(access_token, refresh_token, **_kwargs):
        assert (access_token, refresh_token) == (_ACCESS, _REFRESH)
        raise _error("xai-oauth", code="xai_refresh_failed")

    monkeypatch.setattr(auth_mod, "refresh_xai_oauth_pure", refuse)

    with pytest.raises(AuthError, match="Refresh failed"):
        auth_mod.resolve_xai_oauth_runtime_credentials(force_refresh=True)

    _assert_masked(_saved(profile, "xai-oauth"), code="xai_refresh_failed")
    assert (root / "auth.json").read_bytes() == before
