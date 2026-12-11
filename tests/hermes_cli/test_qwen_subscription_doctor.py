"""hermes doctor must show a Qwen Plus/Pro login row, read-only (refresh=False),
under its own warn_on_error boundary like the xAI row. Doctor must never trigger a refresh.
"""

import contextlib
import io
import json
import time
from unittest.mock import patch

import pytest

from hermes_cli.auth_constants import (
    QWEN_SUBSCRIPTION_AUTH_BASE_URL,
    QWEN_SUBSCRIPTION_CLIENT_ID,
    QWEN_SUBSCRIPTION_SCOPE,
)


def _run_auth_check(monkeypatch, qwen_fn):
    from hermes_cli import auth as _auth
    from hermes_cli import doctor as doctor_mod
    monkeypatch.setattr(_auth, "get_nous_auth_status_local", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_codex_auth_status", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_minimax_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_xai_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_qwen_subscription_auth_status", qwen_fn)
    monkeypatch.setattr(doctor_mod, "_safe_which", lambda *a, **k: None, raising=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        doctor_mod._check_auth_providers(False)
    return buf.getvalue()


def _qwen_line(out):
    return next(line for line in out.splitlines() if "Qwen Plus/Pro" in line)


def test_doctor_qwen_plus_row_logged_in_refresh_free(monkeypatch):
    calls = []

    def spy(**kw):
        calls.append(kw)
        return {"logged_in": True}

    out = _run_auth_check(monkeypatch, spy)
    assert "Qwen Plus/Pro (Qwen CLI login)" in out
    line = _qwen_line(out)
    assert "(logged in)" in line
    assert "(not logged in)" not in line
    assert calls == [{"refresh": False}]  # read-only, never a no-arg refresh=True call


def test_doctor_qwen_plus_row_signed_out(monkeypatch):
    out = _run_auth_check(monkeypatch, lambda **kw: {"logged_in": False})
    assert "Qwen Plus/Pro (Qwen CLI login)" in out
    assert "(not logged in)" in _qwen_line(out)


@pytest.fixture()
def sub_env(tmp_path, monkeypatch):
    path = tmp_path / ".qwen" / "subscription_credentials.json"
    monkeypatch.setattr("hermes_cli.auth._qwen_subscription_auth_path", lambda: path)
    return tmp_path


def test_doctor_qwen_plus_near_expiry_issues_zero_refresh_http(sub_env, monkeypatch):
    from hermes_cli import auth as _auth
    from hermes_cli import doctor as doctor_mod

    access, refresh = "near-expiry-access-token", "near-expiry-refresh-token"
    doc = {
        "revision": "11111111-2222-3333-4444-555555555555",
        "baseUrl": QWEN_SUBSCRIPTION_AUTH_BASE_URL,
        "clientId": QWEN_SUBSCRIPTION_CLIENT_ID,
        "tokens": {
            "access_token": access, "refresh_token": refresh,
            "token_type": "Bearer", "scope": QWEN_SUBSCRIPTION_SCOPE,
            "expires_in": 3600, "expiresAt": int(time.time() * 1000) + 5000,
        },
        "models": ["qwen4-max"],
    }
    path = sub_env / ".qwen" / "subscription_credentials.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc), encoding="utf-8")

    monkeypatch.setattr(_auth, "get_nous_auth_status_local", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_codex_auth_status", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_minimax_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.setattr(_auth, "get_xai_oauth_auth_status", lambda: {"logged_in": False})
    monkeypatch.setattr(doctor_mod, "_safe_which", lambda *a, **k: None, raising=False)

    buf = io.StringIO()
    with patch("hermes_cli.auth_qwen_subscription.httpx.post") as post, \
            contextlib.redirect_stdout(buf):
        doctor_mod._check_auth_providers(False)
    out = buf.getvalue()
    assert "Qwen Plus/Pro (Qwen CLI login)" in out
    assert "(logged in)" in _qwen_line(out)
    assert post.call_count == 0  # doctor must never redeem the rotating grant


def test_doctor_config_credential_probe_is_refresh_free(monkeypatch):
    """``hermes doctor``'s credential-present probe reads the stored login too.

    It reaches the provider through ``auth.get_auth_status``, whose bespoke builder is looked up by
    name and called with no arguments — i.e. ``refresh=True`` — so without a read-only branch a plain
    doctor run redeems the single-use rotating grant and signs the Qwen CLI out everywhere else.
    """
    from hermes_cli import auth as _auth
    from hermes_cli.doctor_config import _provider_credential_present

    calls = []

    def spy(*, refresh: bool = True):
        calls.append(refresh)
        return {"logged_in": True}

    monkeypatch.setattr(_auth, "get_qwen_subscription_auth_status", spy)
    assert _provider_credential_present("qwen-subscription") is True
    assert calls == [False]  # never a no-arg refresh=True call


def test_doctor_config_credential_probe_signed_out(monkeypatch):
    from hermes_cli import auth as _auth
    from hermes_cli.doctor_config import _provider_credential_present

    monkeypatch.setattr(
        _auth, "get_qwen_subscription_auth_status", lambda **kw: {"logged_in": False})
    assert _provider_credential_present("qwen-subscription") is False
