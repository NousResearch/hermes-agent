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


def test_model_flow_qwen_oauth_routes_to_cli_login_even_with_stale_portal_creds(qwen_env, monkeypatch, capsys):
    """The retired portal is never consulted: a stale oauth_creds.json does not
    change the routing — the Qwen OAuth entry goes straight to the CLI login."""
    from hermes_cli.model_setup_flows import _model_flow_qwen_oauth

    expired_ms = int((time.time() - 3600) * 1000)
    _write_qwen_creds(qwen_env, _make_qwen_tokens(access_token="dead-at", expiry_date=expired_ms))

    status_called = {"value": False}
    prompt_called = {"value": False}
    delegated = {}

    monkeypatch.setattr(
        "hermes_cli.auth.get_qwen_auth_status",
        lambda *a, **k: status_called.__setitem__("value", True) or {"logged_in": False},
    )
    monkeypatch.setattr(
        "hermes_cli.auth._prompt_model_selection",
        lambda *args, **kwargs: prompt_called.__setitem__("value", True),
    )
    monkeypatch.setattr(
        "hermes_cli.model_setup_flows._model_flow_qwen_subscription",
        lambda config, current_model="", *, args=None: delegated.update(
            config=config, current_model=current_model, args=args),
    )

    sentinel_args = object()
    _model_flow_qwen_oauth({}, current_model="qwen3-coder-plus", args=sentinel_args)

    out = capsys.readouterr().out
    assert "discontinued on 2026-04-15" in out
    assert "Using the Qwen CLI login" in out
    assert status_called["value"] is False  # portal credentials never read
    assert prompt_called["value"] is False  # legacy portal model picker never used
    assert delegated.get("current_model") == "qwen3-coder-plus"
    assert delegated.get("args") is sentinel_args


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


def test_model_flow_qwen_oauth_missing_creds_routes_to_cli_login(qwen_env, monkeypatch, capsys):
    """No oauth_creds.json: the entry names the discontinuation once and routes
    to the current CLI login; the legacy portal model picker is never used."""
    from hermes_cli.model_setup_flows import _model_flow_qwen_oauth

    prompt_called = {"value": False}
    delegated = {}
    monkeypatch.setattr(
        "hermes_cli.auth._prompt_model_selection",
        lambda *args, **kwargs: prompt_called.__setitem__("value", True),
    )
    monkeypatch.setattr(
        "hermes_cli.model_setup_flows._model_flow_qwen_subscription",
        lambda config, current_model="", *, args=None: delegated.update(
            config=config, current_model=current_model, args=args),
    )

    _model_flow_qwen_oauth({}, current_model="qwen3-coder-plus")

    out = capsys.readouterr().out
    assert "discontinued on 2026-04-15" in out
    assert "Alibaba Cloud (Token Plan)" in out and "Alibaba Cloud (Coding Plan)" in out
    assert "qwen auth" not in out
    assert out.count("discontinued on 2026-04-15") == 1
    assert "Using the Qwen CLI login" in out
    assert prompt_called["value"] is False
    assert delegated.get("current_model") == "qwen3-coder-plus"
