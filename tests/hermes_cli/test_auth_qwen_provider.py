"""Tests for Qwen OAuth provider authentication (hermes_cli/auth.py).

Covers: _qwen_cli_auth_path, _read_qwen_cli_tokens, _save_qwen_cli_tokens,
_qwen_access_token_is_expiring, _refresh_qwen_cli_tokens,
resolve_qwen_runtime_credentials, get_qwen_auth_status.
"""

import json
import time
from unittest.mock import patch

import pytest

from hermes_cli.auth import (
    AuthError,
    DEFAULT_QWEN_BASE_URL,
    resolve_qwen_runtime_credentials,
    get_qwen_auth_status,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_qwen_tokens(
    access_token="test-access-token",
    refresh_token="test-refresh-token",
    expiry_date=None,
    **extra,
):
    """Create a minimal Qwen CLI OAuth credential dict."""
    if expiry_date is None:
        # 1 hour from now in milliseconds
        expiry_date = int((time.time() + 3600) * 1000)
    data = {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "Bearer",
        "expiry_date": expiry_date,
        "resource_url": "portal.qwen.ai",
    }
    data.update(extra)
    return data


def _write_qwen_creds(tmp_path, tokens=None):
    """Write tokens to the Qwen CLI credentials file and return the path."""
    qwen_dir = tmp_path / ".qwen"
    qwen_dir.mkdir(parents=True, exist_ok=True)
    creds_path = qwen_dir / "oauth_creds.json"
    if tokens is None:
        tokens = _make_qwen_tokens()
    creds_path.write_text(json.dumps(tokens), encoding="utf-8")
    return creds_path


@pytest.fixture()
def qwen_env(tmp_path, monkeypatch):
    """Redirect _qwen_cli_auth_path to tmp_path/.qwen/oauth_creds.json."""
    creds_path = tmp_path / ".qwen" / "oauth_creds.json"
    monkeypatch.setattr(
        "hermes_cli.auth._qwen_cli_auth_path", lambda: creds_path
    )
    return tmp_path


# ---------------------------------------------------------------------------
# _qwen_cli_auth_path
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# _read_qwen_cli_tokens
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# _save_qwen_cli_tokens
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# _qwen_access_token_is_expiring
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# _refresh_qwen_cli_tokens
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# resolve_qwen_runtime_credentials
# ---------------------------------------------------------------------------

def test_resolve_qwen_runtime_credentials_fresh_token(qwen_env):
    tokens = _make_qwen_tokens(access_token="fresh-at")
    _write_qwen_creds(qwen_env, tokens)

    creds = resolve_qwen_runtime_credentials(refresh_if_expiring=False)
    assert creds["provider"] == "qwen-oauth"
    assert creds["api_key"] == "fresh-at"
    assert creds["base_url"] == DEFAULT_QWEN_BASE_URL
    assert creds["source"] == "qwen-cli"


def test_resolve_qwen_runtime_credentials_missing_access_token(qwen_env):
    tokens = _make_qwen_tokens(access_token="")
    _write_qwen_creds(qwen_env, tokens)

    with pytest.raises(AuthError) as exc:
        resolve_qwen_runtime_credentials(refresh_if_expiring=False)
    assert exc.value.code == "qwen_access_token_missing"


# ---------------------------------------------------------------------------
# get_qwen_auth_status
# ---------------------------------------------------------------------------

def test_get_qwen_auth_status_logged_in(qwen_env):
    tokens = _make_qwen_tokens(access_token="status-at")
    _write_qwen_creds(qwen_env, tokens)

    status = get_qwen_auth_status()
    assert status["logged_in"] is True
    assert status["api_key"] == "status-at"


def test_get_qwen_auth_status_refreshes_expired_token(qwen_env):
    expired_ms = int((time.time() - 3600) * 1000)
    tokens = _make_qwen_tokens(access_token="old-at", expiry_date=expired_ms)
    _write_qwen_creds(qwen_env, tokens)

    refreshed = _make_qwen_tokens(access_token="refreshed-at")

    with patch(
        "hermes_cli.auth._refresh_qwen_cli_tokens", return_value=refreshed
    ) as mock_refresh:
        status = get_qwen_auth_status()

    mock_refresh.assert_called_once()
    assert status["logged_in"] is True
    assert status["api_key"] == "refreshed-at"


def test_model_flow_qwen_oauth_stale_token_shows_reauth_guidance(qwen_env, monkeypatch, capsys):
    from hermes_cli.model_setup_flows import _model_flow_qwen_oauth

    expired_ms = int((time.time() - 3600) * 1000)
    tokens = _make_qwen_tokens(access_token="dead-at", expiry_date=expired_ms)
    _write_qwen_creds(qwen_env, tokens)

    monkeypatch.setattr(
        "hermes_cli.auth._refresh_qwen_cli_tokens",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AuthError(
                "Qwen refresh rejected.",
                provider="qwen-oauth",
                code="qwen_refresh_failed",
            )
        ),
    )

    prompt_called = {"value": False}
    update_called = {"value": False}

    monkeypatch.setattr(
        "hermes_cli.auth._prompt_model_selection",
        lambda *args, **kwargs: prompt_called.__setitem__("value", True),
    )
    monkeypatch.setattr(
        "hermes_cli.auth._update_config_for_provider",
        lambda *args, **kwargs: update_called.__setitem__("value", True),
    )

    _model_flow_qwen_oauth({}, current_model="qwen3-coder-plus")

    out = capsys.readouterr().out
    assert "Qwen refresh rejected" in out
    assert "Alibaba Cloud (Token Plan)" in out
    assert prompt_called["value"] is False
    assert update_called["value"] is False


def test_qwen_refresh_rejection_names_api_key_providers(qwen_env):
    """A rejected refresh keeps its error code and the server body, and names the live alternatives."""
    from hermes_cli.auth import _refresh_qwen_cli_tokens

    class _Rejected:
        status_code = 405
        text = "blocked"

    with patch("hermes_cli.auth_qwen.httpx.post", return_value=_Rejected()):
        with pytest.raises(AuthError) as excinfo:
            _refresh_qwen_cli_tokens(_make_qwen_tokens())
    assert excinfo.value.code == "qwen_refresh_failed"
    message = str(excinfo.value)
    assert "Alibaba Cloud (Token Plan)" in message and "Response: blocked" in message
    assert "qwen auth" not in message


def test_qwen_relogin_command_is_the_model_picker(monkeypatch):
    """A rejected Qwen OAuth grant cannot be re-created, so the hint sends the user to `hermes model`."""
    monkeypatch.setattr("hermes_constants.profile_cli_selector", lambda: "")
    from agent.turn_failure_copy import oauth_relogin_command, relogin_command_hint

    assert oauth_relogin_command("qwen-oauth") == "hermes model"
    assert relogin_command_hint("qwen-oauth") == "hermes model"


def test_qwen_rejected_sign_in_copy_says_switch_not_sign_in_again(monkeypatch):
    """The rendered auth-failure message tells a Qwen OAuth user to switch providers."""
    from types import SimpleNamespace

    monkeypatch.setattr("hermes_constants.profile_cli_selector", lambda: "")
    from agent.turn_failure_copy import nonretryable_copy

    text = nonretryable_copy(SimpleNamespace(is_auth=True), provider="qwen-oauth", model="qwen3-coder-plus",
                             summary="401 invalid token")
    assert "can't be renewed" in text and "`hermes model`" in text
    assert "Alibaba Cloud (Token Plan)" in text
    assert "Sign in again" not in text


def test_qwen_backup_fallback_notice_says_switch_not_sign_in_again():
    """The primary-auth fallback notice for Qwen OAuth points at switching providers."""
    from agent.primary_auth_fallback import PrimaryAuthFailure, primary_auth_lead

    failure = PrimaryAuthFailure(provider="qwen-oauth", error="401 invalid token", relogin="hermes model")
    text = primary_auth_lead(failure, backup="openrouter", failure_reason="billing", error=None)
    assert "can't be renewed" in text and "`hermes model`" in text
    assert "sign in again" not in text.lower()


def test_model_flow_qwen_oauth_missing_creds_points_at_api_key_providers(qwen_env, monkeypatch, capsys):
    """No oauth_creds.json: the flow names the live alternatives, not the removed `qwen auth` command."""
    from hermes_cli.model_setup_flows import _model_flow_qwen_oauth

    prompt_called = {"value": False}
    monkeypatch.setattr(
        "hermes_cli.auth._prompt_model_selection",
        lambda *args, **kwargs: prompt_called.__setitem__("value", True),
    )

    _model_flow_qwen_oauth({}, current_model="qwen3-coder-plus")

    out = capsys.readouterr().out
    assert "discontinued on 2026-04-15" in out
    assert "Alibaba Cloud (Token Plan)" in out and "Alibaba Cloud (Coding Plan)" in out
    assert "qwen auth" not in out
    assert out.count("discontinued on 2026-04-15") == 1
    assert prompt_called["value"] is False
