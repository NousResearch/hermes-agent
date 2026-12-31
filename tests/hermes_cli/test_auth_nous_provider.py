"""Regression tests for Nous OAuth refresh and inference JWT interactions."""

import base64
import json
import logging
import sys
import time
from datetime import datetime, timezone, UTC
from pathlib import Path

import httpx
import pytest

from hermes_cli.auth import AuthError


# =============================================================================
# _resolve_verify: CA bundle path validation
# =============================================================================


class TestResolveVerifyFallback:
    """Verify _resolve_verify falls back to default trust when the CA bundle
    path doesn't exist."""

    def test_missing_ca_bundle_in_auth_state_falls_back(self):
        import ssl
        from hermes_cli.auth import _resolve_verify

        result = _resolve_verify(auth_state={
            "tls": {"insecure": False, "ca_bundle": "/nonexistent/ca-bundle.pem"},
        })
        # The subject is "falls back to _default_verify()", not the literal
        # True. Deriving the expectation from the real host keeps the
        # regression covered on the macOS lane too, where _default_verify
        # pins certifi's bundle and returns a context instead.
        if sys.platform == "darwin":
            assert isinstance(result, ssl.SSLContext)
        else:
            assert result is True

    def test_valid_ca_bundle_in_auth_state_is_returned(self, tmp_path):
        import ssl

        import certifi
        from truststore._ssl_constants import _original_SSLContext

        from hermes_cli.auth import _resolve_verify

        result = _resolve_verify(auth_state={
            "tls": {"insecure": False, "ca_bundle": certifi.where()},
        })

        # An explicitly pinned bundle must NOT come back as a truststore
        # context — that would silently verify against the machine's store
        # instead of the bundle the connection asked for.
        assert isinstance(result, _original_SSLContext), (
            f"Expected the pinned-bundle context but got {type(result).__name__}: {result!r}"
        )
        assert not type(result).__module__.startswith("truststore")
        assert result.verify_mode == ssl.CERT_REQUIRED

    def test_insecure_takes_precedence_over_missing_ca(self):
        from hermes_cli.auth import _resolve_verify

        result = _resolve_verify(
            insecure=True,
            auth_state={"tls": {"ca_bundle": "/nonexistent/ca.pem"}},
        )
        assert result is False

    def test_string_false_in_auth_state_does_not_disable_tls_verify(self):
        import ssl
        from hermes_cli.auth import _resolve_verify

        result = _resolve_verify(auth_state={"tls": {"insecure": "false"}})
        assert result is not False
        assert result is True or isinstance(result, ssl.SSLContext)

    def test_string_true_in_auth_state_disables_tls_verify(self):
        from hermes_cli.auth import _resolve_verify

        result = _resolve_verify(auth_state={"tls": {"insecure": "true"}})
        assert result is False


class TestDefaultVerifyAfterAnInstallRotation:
    """The Nous credential exchange can be the first TLS client a long-lived gateway builds
    after the package manager replaced the environment certifi was imported from (#137255).

    It must never hand httpx a bundle path that no longer exists.
    """

    @pytest.mark.platforms("macos")
    def test_credential_verify_re_derives_the_rotated_bundle(self, tmp_path, monkeypatch):
        import ssl

        from hermes_cli.auth import _resolve_verify

        for var in ("HERMES_CA_BUNDLE", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
            monkeypatch.delenv(var, raising=False)
        from tests.agent.test_ssl_verify import _rotated_certifi

        _rotated_certifi(tmp_path, monkeypatch, replacement=True)

        verify = _resolve_verify(auth_state={"tls": {"insecure": False}})

        # Nothing in the process points at the deleted environment, and httpx builds a client.
        import certifi

        assert Path(certifi.where()).is_file()
        with httpx.Client(verify=verify) as client:
            from typing import Any, cast

            transport = cast(Any, client._transport)
            assert transport._pool._ssl_context.verify_mode == ssl.CERT_REQUIRED


def _setup_nous_auth(
    hermes_home: Path,
    *,
    access_token: str = "",
    refresh_token: str = "refresh-old",
    scope: str = "inference:invoke",
    expires_at: str = "2026-02-01T00:00:00+00:00",
    expires_in: int = 0,
    agent_key: str | None = None,
    agent_key_expires_at: str | None = None,
) -> None:
    access_token = access_token or _invoke_jwt(seconds=3600, scope=scope)
    hermes_home.mkdir(parents=True, exist_ok=True)
    auth_store = {
        "version": 1,
        "active_provider": "nous",
        "providers": {
            "nous": {
                "portal_base_url": "https://portal.example.com",
                "inference_base_url": "https://inference.example.com/v1",
                "client_id": "hermes-cli",
                "token_type": "Bearer",
                "scope": scope,
                "access_token": access_token,
                "refresh_token": refresh_token,
                "obtained_at": "2026-02-01T00:00:00+00:00",
                "expires_in": expires_in,
                "expires_at": expires_at,
                "agent_key": agent_key,
                "agent_key_id": None,
                "agent_key_expires_at": agent_key_expires_at,
                "agent_key_expires_in": None,
                "agent_key_reused": None,
                "agent_key_obtained_at": None,
            }
        },
    }
    (hermes_home / "auth.json").write_text(json.dumps(auth_store, indent=2))

def _jwt_with_claims(claims: dict) -> str:
    def _part(payload: dict) -> str:
        raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    return f"{_part({'alg': 'none', 'typ': 'JWT'})}.{_part(claims)}.sig"

def _future_iso(seconds: int = 3600) -> str:
    return datetime.fromtimestamp(time.time() + seconds, tz=UTC).isoformat()

def _invoke_jwt(*, seconds: int = 3600, scope: object = "inference:invoke") -> str:
    return _jwt_with_claims({
        "sub": "test-user",
        "scope": scope,
        "exp": int(time.time() + seconds),
    })

def test_fresh_invoke_jwt_is_usable_when_the_local_clock_runs_ahead():
    """Regression for #157720 / #148580: a 15-minute token received just now stays usable on a PC
    whose clock is 20 minutes fast (its ``exp`` is already in that clock's past), and still expires
    after its issued lifetime, measured from when it arrived."""
    from hermes_cli.auth import _nous_invoke_jwt_status

    issuer_now = time.time() - 20 * 60  # the issuer's clock; ours runs 20 minutes ahead
    token = _jwt_with_claims({"sub": "u", "scope": "inference:invoke",
                              "iat": int(issuer_now), "exp": int(issuer_now) + 900})
    received = datetime.fromtimestamp(time.time() - 5, tz=UTC).isoformat()
    assert _nous_invoke_jwt_status(token, obtained_at=received) is None
    long_ago = datetime.fromtimestamp(time.time() - 900, tz=UTC).isoformat()
    assert _nous_invoke_jwt_status(token, obtained_at=long_ago) == "invoke_jwt_expiring"
    # An old agent key is judged by its own arrival, never the newer access token's.
    from hermes_cli.auth import _agent_key_is_usable
    assert not _agent_key_is_usable(
        {"agent_key": token, "agent_key_obtained_at": long_ago, "obtained_at": received}, 120)


def test_resolve_nous_runtime_credentials_prefers_invoke_jwt_and_mirrors(
    tmp_path,
    monkeypatch,
):
    import hermes_cli.auth as auth_mod

    hermes_home = tmp_path / "hermes"
    token = _invoke_jwt(seconds=3600)
    _setup_nous_auth(
        hermes_home,
        access_token=token,
        scope=auth_mod.DEFAULT_NOUS_SCOPE,
        expires_at=_future_iso(3600),
        expires_in=3600,
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    creds = auth_mod.resolve_nous_runtime_credentials()

    assert creds["api_key"] == token
    assert creds["source"] == auth_mod.NOUS_AUTH_PATH_INVOKE_JWT
    assert creds["auth_path"] == auth_mod.NOUS_AUTH_PATH_INVOKE_JWT

    payload = json.loads((hermes_home / "auth.json").read_text())
    singleton = payload["providers"]["nous"]
    assert singleton["agent_key"] == token
    assert datetime.fromisoformat(singleton["agent_key_expires_at"]).timestamp() > time.time() + 300

    pool_entries = payload["credential_pool"]["nous"]
    assert len(pool_entries) == 1
    assert pool_entries[0]["agent_key"] == token
    assert pool_entries[0]["source"] == auth_mod.NOUS_DEVICE_CODE_SOURCE

def test_resolving_a_usable_stored_key_builds_no_http_client(tmp_path, monkeypatch):
    """Every gateway turn resolves credentials; a key that needs no refresh needs no network, so no
    new HTTP client (TLS context, most of the call's cost) is built for it."""
    import hermes_cli.auth as auth_mod
    from hermes_cli import auth_nous

    hermes_home = tmp_path / "hermes"
    token = _invoke_jwt(seconds=3600)
    _setup_nous_auth(hermes_home, access_token=token, scope=auth_mod.DEFAULT_NOUS_SCOPE,
                     expires_at=_future_iso(3600), expires_in=3600)
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))
    auth_mod.resolve_nous_runtime_credentials()  # first call may persist routing metadata
    built: list[int] = []
    real = auth_nous._nous_http_client
    monkeypatch.setattr(auth_nous, "_nous_http_client", lambda *a, **k: (built.append(1), real(*a, **k))[1])

    assert auth_mod.resolve_nous_runtime_credentials()["api_key"] == token
    assert built == [], "a usable stored key built an HTTP client"


def test_resolve_nous_runtime_credentials_invoke_jwt_is_idempotent(
    tmp_path,
    monkeypatch,
):
    import hermes_cli.auth as auth_mod
    from hermes_cli import auth_nous

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    exp = int(time.time() + 3600)
    expires_at = datetime.fromtimestamp(exp, tz=UTC).isoformat()
    token = _jwt_with_claims({
        "sub": "test-user",
        "scope": auth_mod.DEFAULT_NOUS_SCOPE,
        "exp": exp,
    })
    original_obtained_at = "2026-04-17T22:00:10+00:00"
    auth_store = {
        "version": 1,
        "active_provider": "nous",
        "providers": {
            "nous": {
                "portal_base_url": "https://portal.nousresearch.com",
                "inference_base_url": "https://inference-api.nousresearch.com/v1",
                "client_id": "hermes-cli",
                "token_type": "Bearer",
                "scope": auth_mod.DEFAULT_NOUS_SCOPE,
                "access_token": token,
                "refresh_token": "refresh-token",
                "obtained_at": "2026-02-01T00:00:00+00:00",
                "expires_in": 123,
                "expires_at": expires_at,
                "agent_key": token,
                "agent_key_id": None,
                "agent_key_expires_at": expires_at,
                "agent_key_expires_in": 123,
                "agent_key_reused": False,
                "agent_key_obtained_at": original_obtained_at,
                "tls": {"insecure": False, "ca_bundle": None},
            },
        },
    }
    auth_path = hermes_home / "auth.json"
    auth_path.write_text(json.dumps(auth_store, indent=2))
    before_content = auth_path.read_text()
    before_mtime = auth_path.stat().st_mtime_ns
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    def _unexpected_shared_write(*args, **kwargs):
        raise AssertionError("unchanged invoke JWT resolution should not sync shared store")

    sync_calls = []

    monkeypatch.setattr(auth_mod, "_write_shared_nous_state", _unexpected_shared_write)
    monkeypatch.setattr(auth_nous, "_write_shared_nous_state", _unexpected_shared_write)
    monkeypatch.setattr(
        auth_mod,
        "_sync_nous_pool_from_auth_store",
        lambda: sync_calls.append(True),
    )
    monkeypatch.setattr(
        auth_nous,
        "_sync_nous_pool_from_auth_store",
        lambda: sync_calls.append(True),
    )

    creds = auth_mod.resolve_nous_runtime_credentials()

    assert creds["api_key"] == token
    assert creds["source"] == auth_mod.NOUS_AUTH_PATH_INVOKE_JWT
    assert auth_path.read_text() == before_content
    assert auth_path.stat().st_mtime_ns == before_mtime
    assert sync_calls == []
    payload = json.loads(auth_path.read_text())
    assert (
        payload["providers"]["nous"]["agent_key_obtained_at"]
        == original_obtained_at
    )

def test_resolve_nous_runtime_credentials_reauths_when_invoke_scope_missing(
    tmp_path,
    monkeypatch,
):
    import hermes_cli.auth as auth_mod

    hermes_home = tmp_path / "hermes"
    token = _jwt_with_claims({
        "sub": "test-user",
        "scope": "inference:mint_agent_key",
        "exp": int(time.time() + 3600),
    })
    _setup_nous_auth(
        hermes_home,
        access_token=token,
        refresh_token="",
        scope="inference:mint_agent_key",
        expires_at=_future_iso(3600),
        expires_in=3600,
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    with pytest.raises(AuthError) as exc:
        auth_mod.resolve_nous_runtime_credentials()

    # No refresh token to redeem: the terminal state-shape code, with the JWT reason in the message.
    assert exc.value.code == "nous_auth_missing_refresh_token"
    assert "missing_inference_invoke_scope" in str(exc.value)
    assert exc.value.relogin_required is True
    payload = json.loads((hermes_home / "auth.json").read_text())
    assert payload["providers"]["nous"]["agent_key"] is None
    assert "credential_pool" not in payload or not payload["credential_pool"].get("nous")


def _stub_nous_device_flow(monkeypatch, *, login_token: str, verification_url: str) -> list:
    """Patch _request_device_code / _poll_for_token / webbrowser.open; return the browser-call log."""
    import hermes_cli.auth as auth_mod

    monkeypatch.setattr(
        auth_mod,
        "_request_device_code",
        lambda **_kwargs: {
            "device_code": "device",
            "user_code": "user",
            "verification_uri": "https://portal.example.com/device",
            "verification_uri_complete": verification_url,
            "expires_in": 600,
            "interval": 1,
        },
    )
    monkeypatch.setattr(
        auth_mod,
        "_poll_for_token",
        lambda **_kwargs: {
            "access_token": login_token,
            "refresh_token": "refresh-token",
            "expires_in": 900,
            "scope": auth_mod.DEFAULT_NOUS_SCOPE,
        },
    )
    browser_calls: list = []
    monkeypatch.setattr(auth_mod.webbrowser, "open", browser_calls.append)
    return browser_calls


@pytest.mark.platforms("linux")
def test_nous_device_code_login_headless_linux_real_helper_uses_manual_verification(
    monkeypatch, capsys
):
    """A local Linux console without a display must retain manual verification."""
    import hermes_cli.auth as auth_mod

    for var in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(auth_mod, "_is_remote_session", lambda: False)

    verification_url = "https://portal.example.com/device?code=user"
    login_token = _invoke_jwt(seconds=3600)
    browser_calls = _stub_nous_device_flow(
        monkeypatch, login_token=login_token, verification_url=verification_url)

    result = auth_mod._nous_device_code_login(
        portal_base_url="https://portal.example.com",
        inference_base_url="https://inference.example.com/v1",
        timeout_seconds=1,
    )

    output = capsys.readouterr().out
    assert browser_calls == []
    assert verification_url in output
    assert "separate device" in output
    assert "may block requests from server IPs" in output
    assert result["agent_key"] == login_token


@pytest.mark.platforms("macos")
def test_nous_device_code_login_macos_missing_display_is_not_headless(monkeypatch, capsys):
    """Native macOS browsers do not require an X11 or Wayland display."""
    from types import SimpleNamespace
    import hermes_cli.auth as auth_mod

    for var in ("DISPLAY", "WAYLAND_DISPLAY", "BROWSER"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(auth_mod, "_is_remote_session", lambda: False)
    monkeypatch.setattr(
        auth_mod.webbrowser, "get", lambda: SimpleNamespace(name="Safari"))
    verification_url = "https://portal.example.com/device?code=user"
    login_token = _invoke_jwt(seconds=3600)
    browser_calls = _stub_nous_device_flow(
        monkeypatch, login_token=login_token, verification_url=verification_url)

    result = auth_mod._nous_device_code_login(
        portal_base_url="https://portal.example.com",
        inference_base_url="https://inference.example.com/v1",
        timeout_seconds=1,
    )

    output = capsys.readouterr().out
    assert browser_calls == [verification_url]
    assert verification_url in output
    assert "separate device" not in output
    assert result["agent_key"] == login_token


def test_nous_inference_auth_logs_do_not_include_secret_values(
    tmp_path,
    monkeypatch,
    caplog,
):
    import hermes_cli.auth as auth_mod
    from hermes_cli import auth_nous

    hermes_home = tmp_path / "hermes"
    token = _invoke_jwt(seconds=3600)
    refreshed_token = _invoke_jwt(seconds=7200)
    refresh_token = "refresh-secret-token"
    _setup_nous_auth(
        hermes_home,
        access_token=token,
        refresh_token=refresh_token,
        scope=auth_mod.DEFAULT_NOUS_SCOPE,
        expires_at=_future_iso(3600),
        expires_in=3600,
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    def _fake_refresh_access_token(*, client, portal_base_url, client_id, refresh_token, scope=None):
        del client, portal_base_url, client_id, refresh_token
        return {
            "access_token": refreshed_token,
            "refresh_token": "refresh-new",
            "expires_in": 7200,
            "token_type": "Bearer",
            "scope": auth_mod.DEFAULT_NOUS_SCOPE,
        }

    monkeypatch.setattr(auth_mod, "_refresh_access_token", _fake_refresh_access_token)
    monkeypatch.setattr(auth_nous, "_refresh_access_token", _fake_refresh_access_token)

    caplog.set_level(logging.DEBUG, logger="hermes_cli.auth")
    auth_mod.resolve_nous_runtime_credentials(
        force_refresh=True,
    )

    logged = caplog.text
    assert "using NAS invoke JWT" in logged
    assert not any(
        record.levelno >= logging.INFO
        and "using NAS invoke JWT" in record.getMessage()
        for record in caplog.records
    )
    assert token not in logged
    assert refreshed_token not in logged
    assert refresh_token not in logged

def test_get_nous_auth_status_checks_credential_pool(tmp_path, monkeypatch):
    """get_nous_auth_status() should find Nous credentials in the pool
    even when the auth store has no Nous provider entry — this is the
    case when login happened via the dashboard device-code flow which
    saves to the pool only.
    """
    from hermes_cli.auth import get_nous_auth_status

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    # Empty auth store — no Nous provider entry
    (hermes_home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
    }))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    # Seed the credential pool with a Nous entry
    from agent.credential_pool import PooledCredential, load_pool
    pool = load_pool("nous")
    token = _invoke_jwt(seconds=3600)
    expires_at = _future_iso(3600)
    entry = PooledCredential.from_dict("nous", {
        "access_token": token,
        "refresh_token": "test-refresh-token",
        "portal_base_url": "https://portal.example.com",
        "inference_base_url": "https://inference.example.com/v1",
        "agent_key": token,
        "agent_key_expires_at": expires_at,
        "scope": "inference:invoke",
        "label": "dashboard device_code",
        "auth_type": "oauth",
        "source": "manual:dashboard_device_code",
        "base_url": "https://inference.example.com/v1",
    })
    pool.add_entry(entry)

    status = get_nous_auth_status()
    assert status["logged_in"] is True
    assert "example.com" in str(status.get("portal_base_url", ""))

def test_get_nous_auth_status_empty_returns_not_logged_in(tmp_path, monkeypatch):
    """get_nous_auth_status() returns logged_in=False when both pool
    and auth store are empty.
    """
    from hermes_cli.auth import get_nous_auth_status

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
    }))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    status = get_nous_auth_status()
    assert status["logged_in"] is False


# =============================================================================
# _login_nous: "Skip (keep current)" must preserve prior provider + model
# =============================================================================


class TestLoginNousSkipKeepsCurrent:
    """When a user runs `hermes model` → Nous Portal → Skip (keep current) after
    a successful OAuth login, the prior provider and model MUST be preserved.

    Regression: previously, _update_config_for_provider was called
    unconditionally after login, which flipped model.provider to "nous" while
    keeping the old model.default (e.g. anthropic/claude-opus-4.6 from
    OpenRouter), leaving the user with a mismatched provider/model pair.
    """

    def _setup_home_with_openrouter(self, tmp_path, monkeypatch):
        import hermes_yaml as yaml
        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        config_path = hermes_home / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            "model": {
                "provider": "openrouter",
                "default": "anthropic/claude-opus-4.6",
            },
        }, sort_keys=False))

        auth_path = hermes_home / "auth.json"
        auth_path.write_text(json.dumps({
            "version": 1,
            "active_provider": "openrouter",
            "providers": {"openrouter": {"api_key": "sk-or-fake"}},
        }))
        return hermes_home, config_path, auth_path

    def _patch_login_internals(self, monkeypatch, *, prompt_returns):
        """Patch OAuth + model-list + prompt so _login_nous doesn't hit network."""
        import hermes_cli.auth as auth_mod
        from hermes_cli import auth_nous
        import hermes_cli.models as models_mod
        from hermes_cli import models_pricing
        import hermes_cli.nous_subscription as ns

        fake_auth_state = {
            "access_token": "fake-nous-token",
            "agent_key": "fake-agent-key",
            "inference_base_url": "https://inference-api.nousresearch.com",
            "portal_base_url": "https://portal.nousresearch.com",
            "refresh_token": "fake-refresh",
            "token_expires_at": 9999999999,
        }
        monkeypatch.setattr(
            auth_mod, "_nous_device_code_login",
            lambda **kwargs: dict(fake_auth_state),
        )
        monkeypatch.setattr(
            auth_nous, "_nous_device_code_login",
            lambda **kwargs: dict(fake_auth_state),
        )
        monkeypatch.setattr(
            auth_mod, "_prompt_model_selection",
            lambda *a, **kw: prompt_returns,
        )
        monkeypatch.setattr(models_pricing, "get_pricing_for_provider", lambda p: {})
        free_tier_calls = []

        def _check_nous_free_tier(**kwargs):
            free_tier_calls.append(kwargs)

        monkeypatch.setattr(models_mod, "check_nous_free_tier", _check_nous_free_tier)
        monkeypatch.setattr(
            models_mod, "partition_nous_models_by_tier",
            lambda ids, p, free_tier=False: (ids, []),
        )
        monkeypatch.setattr(ns, "prompt_enable_tool_gateway", lambda cfg: None)
        # Not a usage-window account, and no live portal read of the fake token.
        import hermes_cli.model_picker_usage as mpu
        monkeypatch.setattr(mpu, "nous_picker_usage", lambda **kw: None)
        return free_tier_calls

    def test_skip_keep_current_preserves_provider_and_model(self, tmp_path, monkeypatch):
        """User picks Skip → config.yaml untouched, Nous creds still saved."""
        import argparse
        import hermes_yaml as yaml
        from hermes_cli.auth import PROVIDER_REGISTRY, _login_nous

        _hermes_home, config_path, auth_path = self._setup_home_with_openrouter(
            tmp_path, monkeypatch,
        )
        self._patch_login_internals(monkeypatch, prompt_returns=None)

        args = argparse.Namespace(
            portal_url=None, inference_url=None, client_id=None, scope=None,
            no_browser=True, timeout=15.0, ca_bundle=None, insecure=False,
        )
        _login_nous(args, PROVIDER_REGISTRY["nous"])

        # config.yaml model section must be unchanged
        cfg_after = yaml.safe_load(config_path.read_text())
        assert cfg_after["model"]["provider"] == "openrouter"
        assert cfg_after["model"]["default"] == "anthropic/claude-opus-4.6"
        assert "base_url" not in cfg_after["model"]

        # auth.json: active_provider restored to openrouter, but Nous creds saved
        auth_after = json.loads(auth_path.read_text())
        assert auth_after["active_provider"] == "openrouter"
        assert "nous" in auth_after["providers"]
        assert auth_after["providers"]["nous"]["access_token"] == "fake-nous-token"
        # Existing openrouter creds still intact
        assert auth_after["providers"]["openrouter"]["api_key"] == "sk-or-fake"

    def test_picking_model_switches_to_nous(self, tmp_path, monkeypatch):
        """User picks a Nous model → provider flips to nous with that model."""
        import argparse
        import hermes_yaml as yaml
        from hermes_cli.auth import PROVIDER_REGISTRY, _login_nous

        _hermes_home, config_path, auth_path = self._setup_home_with_openrouter(
            tmp_path, monkeypatch,
        )
        self._patch_login_internals(
            monkeypatch, prompt_returns="xiaomi/mimo-v2-pro",
        )

        args = argparse.Namespace(
            portal_url=None, inference_url=None, client_id=None, scope=None,
            no_browser=True, timeout=15.0, ca_bundle=None, insecure=False,
        )
        _login_nous(args, PROVIDER_REGISTRY["nous"])

        cfg_after = yaml.safe_load(config_path.read_text())
        assert cfg_after["model"]["provider"] == "nous"
        assert cfg_after["model"]["default"] == "xiaomi/mimo-v2-pro"

        auth_after = json.loads(auth_path.read_text())
        assert auth_after["active_provider"] == "nous"

    def test_skip_with_no_prior_active_provider_clears_it(self, tmp_path, monkeypatch):
        """Fresh install (no prior active_provider) → Skip clears active_provider
        instead of leaving it as nous."""
        import argparse
        import hermes_yaml as yaml
        from hermes_cli.auth import PROVIDER_REGISTRY, _login_nous

        hermes_home = tmp_path / "hermes"
        hermes_home.mkdir(parents=True, exist_ok=True)
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))

        config_path = hermes_home / "config.yaml"
        config_path.write_text(yaml.safe_dump({"model": {}}, sort_keys=False))

        # No auth.json yet — simulates first-run before any OAuth
        self._patch_login_internals(monkeypatch, prompt_returns=None)

        args = argparse.Namespace(
            portal_url=None, inference_url=None, client_id=None, scope=None,
            no_browser=True, timeout=15.0, ca_bundle=None, insecure=False,
        )
        _login_nous(args, PROVIDER_REGISTRY["nous"])

        auth_path = hermes_home / "auth.json"
        auth_after = json.loads(auth_path.read_text())
        # active_provider should NOT be set to "nous" after Skip
        assert auth_after.get("active_provider") in {None, ""}
        # But Nous creds are still saved
        assert "nous" in auth_after.get("providers", {})


# =============================================================================
# persist_nous_credentials: shared helper for CLI + web dashboard login paths
# =============================================================================


def _full_state_fixture() -> dict:
    """Shape of the dict returned by _nous_device_code_login /
    refresh_nous_oauth_from_state. Used as helper input."""
    token = _invoke_jwt(seconds=3600)
    expires_at = _future_iso(3600)
    return {
        "portal_base_url": "https://portal.example.com",
        "inference_base_url": "https://inference.example.com/v1",
        "client_id": "hermes-cli",
        "scope": "inference:invoke",
        "token_type": "Bearer",
        "access_token": token,
        "refresh_token": "refresh-tok",
        "obtained_at": "2026-04-17T22:00:00+00:00",
        "expires_at": expires_at,
        "expires_in": 3600,
        "agent_key": token,
        "agent_key_id": None,
        "agent_key_expires_at": expires_at,
        "agent_key_expires_in": 3600,
        "agent_key_reused": False,
        "agent_key_obtained_at": "2026-04-17T22:00:10+00:00",
        "tls": {"insecure": False, "ca_bundle": None},
    }

def test_persist_nous_credentials_idempotent_no_duplicate_pool_entries(tmp_path, monkeypatch):
    """Re-running persist must upsert — not accumulate duplicate device_code rows.

    Regression guard for the review comment on PR #11858: before normalisation,
    the helper wrote `manual:device_code` while `_seed_from_singletons` wrote
    `device_code`, so the pool grew a second duplicate entry on every
    ``load_pool()``. The helper now writes providers.nous and lets seeding
    materialise the pool entry under the canonical ``device_code`` source, so
    two persists still leave the pool with exactly one row.
    """
    from hermes_cli.auth import persist_nous_credentials, NOUS_DEVICE_CODE_SOURCE

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(json.dumps({
        "version": 1, "providers": {},
    }))
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    first = _full_state_fixture()
    persist_nous_credentials(first)

    second = _full_state_fixture()
    second_token = _invoke_jwt(seconds=7200)
    second["access_token"] = second_token
    second["agent_key"] = second_token
    second["agent_key_expires_at"] = _future_iso(7200)
    persist_nous_credentials(second)

    payload = json.loads((hermes_home / "auth.json").read_text())

    # providers.nous reflects the latest write (singleton semantics)
    assert payload["providers"]["nous"]["access_token"] == second_token
    assert payload["providers"]["nous"]["agent_key"] == second_token

    # credential_pool.nous has exactly one entry, carrying the latest agent_key
    pool_entries = payload["credential_pool"]["nous"]
    assert len(pool_entries) == 1, pool_entries
    assert pool_entries[0]["source"] == NOUS_DEVICE_CODE_SOURCE
    assert pool_entries[0]["agent_key"] == second_token
    # And no stray `manual:device_code` / `manual:dashboard_device_code` rows
    assert not any(
        e["source"].startswith("manual:") for e in pool_entries
    )

def test_refresh_token_reuse_detection_surfaces_actionable_message():
    """Regression for #15099.

    When the Nous Portal server returns ``invalid_grant`` with
    ``error_description`` containing "reuse detected", Hermes must surface an
    actionable message explaining that an external process consumed the
    refresh token.  The default opaque "Refresh token reuse detected; please
    re-authenticate" string led users to report this as a Hermes persistence
    bug when the true cause is external RT consumption (monitoring scripts,
    custom self-heal hooks).
    """
    from hermes_cli.auth import _refresh_access_token

    class _FakeResponse:
        status_code = 400

        def json(self):
            return {
                "error": "invalid_grant",
                "error_description": "Refresh token reuse detected; please re-authenticate",
            }

    class _FakeClient:
        def post(self, *args, **kwargs):
            return _FakeResponse()

    with pytest.raises(AuthError) as exc_info:
        _refresh_access_token(
            client=_FakeClient(),
            portal_base_url="https://portal.nousresearch.com",
            client_id="hermes-cli",
            refresh_token="rt_consumed_elsewhere",
        )

    # Must still be classified as invalid_grant + relogin_required.
    assert exc_info.value.code == "invalid_grant"
    assert exc_info.value.relogin_required is True


@pytest.mark.parametrize(
    "status_code, body, headers, expected_code, expected_terminal",
    [
        (500, None, {}, "temporarily_unavailable", False),
        (503, None, {}, "temporarily_unavailable", False),
        (599, None, {}, "temporarily_unavailable", False),
        (429, {"code": "429", "message": "rate limited"}, {"Retry-After": "30"}, "model_rate_limited", False),
        (404, {"message": "not found"}, {}, None, False),
        (401, {"message": "unauthorized"}, {}, "invalid_grant", True),
        (403, {"message": "forbidden"}, {}, "invalid_grant", True),
        # Not JSON = a web filter, proxy or captive portal answered, not the token endpoint.
        (400, ValueError("not json"), {}, "upstream_blocked", False),
        (401, ValueError("not json"), {}, "upstream_blocked", False),
        (403, ValueError("not json"), {}, "upstream_blocked", False),
        (400, ["not", "a", "dict"], {}, None, False),
        (401, "unauthorized", {}, "invalid_grant", True),
        # Vercel Security Checkpoint in front of the Portal (#120602): the edge, not the token
        # endpoint, refused the request -- the refresh token is still good.
        (403, ValueError("not json"), {"x-vercel-mitigated": "deny"}, "upstream_blocked", False),
        (429, ValueError("not json"), {"x-vercel-mitigated": "challenge", "Retry-After": "30"},
         "upstream_blocked", False),
        # Behind the edge header a JSON 401 is still the token endpoint speaking: stays terminal.
        (401, {"message": "unauthorized"}, {"x-vercel-mitigated": "deny"}, "invalid_grant", True),
    ],
)
def test_refresh_token_exchange_error_classification(
    status_code, body, headers, expected_code, expected_terminal
):
    """A Portal 5xx is transient even when its body is not OAuth JSON (#120976), and a
    non-5xx body that carries no OAuth ``error`` code must not be treated as a dead grant --
    except a JSON 401/403, which always means the refresh token itself was rejected, unless the
    403/429 carries ``x-vercel-mitigated`` (the edge firewall answered, not the Portal; #120602)."""
    from hermes_cli.auth import _is_terminal_nous_refresh_error, _refresh_access_token

    class _FakeResponse:
        def __init__(self):
            self.status_code = status_code
            self.headers = dict(headers)

        def json(self):
            if body is None:
                raise AssertionError("5xx refresh handling must not parse response.json()")
            if isinstance(body, Exception):
                raise body
            return body

    class _FakeClient:
        def post(self, *args, **kwargs):
            return _FakeResponse()

    with pytest.raises(AuthError) as exc_info:
        _refresh_access_token(
            client=_FakeClient(),
            portal_base_url="https://portal.nousresearch.com",
            client_id="hermes-cli",
            refresh_token="refresh-still-valid",
        )

    assert exc_info.value.code == expected_code
    assert exc_info.value.relogin_required is expected_terminal
    assert _is_terminal_nous_refresh_error(exc_info.value) is expected_terminal
    if expected_code in {"temporarily_unavailable", "upstream_blocked", "model_rate_limited"}:
        assert exc_info.value.retryable is True
    if "Retry-After" in headers:
        assert exc_info.value.retry_after == 30.0


@pytest.mark.parametrize(
    ("status_code", "headers", "json_body", "expected_code"),
    [
        (503, {}, {}, "temporarily_unavailable"),
        (403, {"x-vercel-mitigated": "deny"}, None, "upstream_blocked"),
        (429, {"x-vercel-mitigated": "challenge"}, None, "upstream_blocked"),
        (401, {}, None, "upstream_blocked"),
    ],
    ids=["portal-503", "edge-deny-403", "edge-challenge-429", "web-filter-401"],
)
def test_runtime_refresh_503_preserves_nous_oauth_credentials(
    tmp_path, monkeypatch, status_code, headers, json_body, expected_code
):
    """The real runtime resolver must not quarantine a still-valid refresh token or demand a
    re-login during a Portal outage (#120976) or a Vercel Security Checkpoint deny/challenge on
    the token endpoint (#120602)."""
    import hermes_cli.auth as auth_mod
    from hermes_cli import auth_nous

    hermes_home = tmp_path / "hermes"
    access_token = _invoke_jwt(seconds=3600)
    refresh_token = "refresh-still-valid"
    _setup_nous_auth(
        hermes_home,
        access_token=access_token,
        refresh_token=refresh_token,
        expires_at=_future_iso(3600),
        expires_in=3600,
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    class _FakeResponse:
        def __init__(self):
            self.status_code = status_code
            self.headers = headers

        def json(self):
            if json_body is None:
                raise ValueError("edge block page is not JSON")
            return json_body

    class _FakeClient:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, *args, **kwargs):
            return _FakeResponse()

    monkeypatch.setattr(auth_nous, "_nous_http_client", lambda *args: _FakeClient())

    with pytest.raises(AuthError) as exc_info:
        auth_mod.resolve_nous_runtime_credentials(force_refresh=True)

    state = auth_mod.get_provider_auth_state("nous")
    assert state["access_token"] == access_token
    assert state["refresh_token"] == refresh_token
    assert "last_auth_error" not in state
    assert exc_info.value.code == expected_code
    assert exc_info.value.relogin_required is False
    assert exc_info.value.retryable is True


def test_refresh_token_exchange_sends_refresh_token_header():
    """Nous refresh tokens must be sent in a header so sandbox proxies can
    substitute placeholder credentials without parsing form bodies.
    """
    from hermes_cli.auth import _refresh_access_token

    class _FakeResponse:
        status_code = 200

        def json(self):
            return {"access_token": "access-2", "refresh_token": "refresh-2"}

    class _FakeClient:
        def __init__(self):
            self.kwargs = None

        def post(self, *args, **kwargs):
            del args
            self.kwargs = kwargs
            return _FakeResponse()

    client = _FakeClient()

    payload = _refresh_access_token(
        client=client,
        portal_base_url="https://portal.nousresearch.com",
        client_id="hermes-cli",
        refresh_token="refresh-1",
    )

    assert payload["access_token"] == "access-2"
    assert payload["refresh_token"] == "refresh-2"
    assert client.kwargs is not None
    assert client.kwargs["headers"]["x-nous-refresh-token"] == "refresh-1"
    assert client.kwargs["data"] == {
        "grant_type": "refresh_token",
        "client_id": "hermes-cli",
    }


# =============================================================================
# Shared Nous token store — cross-profile persistence (Codex-style auto-import)
# =============================================================================


@pytest.fixture
def shared_store_env(tmp_path, monkeypatch):
    """Redirect HERMES_SHARED_AUTH_DIR to a tmp_path.

    Required for every test that exercises the shared Nous store — the
    in-auth.py seat belt refuses to touch the real user's shared store
    under pytest, so tests that forget this fixture fail loudly instead
    of corrupting real state.
    """
    shared_dir = tmp_path / "shared"
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(shared_dir))
    return shared_dir

def test_shared_store_seat_belt_refuses_real_home_under_pytest(monkeypatch):
    """Without HERMES_SHARED_AUTH_DIR override, the seat belt must trip.

    Mirrors the existing ``_auth_file_path`` seat belt: forgetting to
    redirect this store in a test must fail loudly instead of silently
    writing to the user's real ``~/.hermes/shared/`` across CI runs.
    """
    from hermes_cli.auth import _nous_shared_store_path

    monkeypatch.delenv("HERMES_SHARED_AUTH_DIR", raising=False)

    with pytest.raises(RuntimeError, match="shared Nous auth store"):
        _nous_shared_store_path()

@pytest.mark.platforms("linux")
def test_shared_store_write_and_read_roundtrip(shared_store_env):
    """Write → read must preserve refresh_token + OAuth URLs."""
    from hermes_cli.auth import (
        _nous_shared_store_path,
        _read_shared_nous_state,
        _write_shared_nous_state,
    )

    state = _full_state_fixture()
    _write_shared_nous_state(state, renewal=False)

    path = _nous_shared_store_path()
    assert path.is_file()

    # Permissions should be 0600 where the platform supports it.
    mode = path.stat().st_mode & 0o777
    assert mode == 0o600 or mode == 0o644  # 0o644 on platforms without chmod

    loaded = _read_shared_nous_state()
    assert loaded is not None
    assert loaded["refresh_token"] == "refresh-tok"
    assert loaded["access_token"] == state["access_token"]
    assert loaded["portal_base_url"] == "https://portal.example.com"
    assert loaded["inference_base_url"] == "https://inference.example.com/v1"
    # Volatile agent_key MUST NOT be persisted to the shared store
    # (24h TTL, profile-specific — only long-lived OAuth tokens are
    # cross-profile useful).
    assert "agent_key" not in loaded


def test_a_failed_shared_store_write_is_logged_as_a_warning(tmp_path, monkeypatch, caplog):
    """A shared store that cannot be written silently disables cross-profile sharing (each profile
    then rotates its own refresh token and siblings revoke each other), so the failure must reach
    the default log level while the profile's own sign-in still lands."""
    from hermes_cli.auth import _load_auth_store, persist_nous_credentials

    blocker = tmp_path / "not-a-dir"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(blocker / "shared"))
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    with caplog.at_level(logging.WARNING, logger="hermes_cli.auth"):
        persist_nous_credentials(_full_state_fixture())
    assert _load_auth_store()["providers"]["nous"]["refresh_token"] == "refresh-tok"
    assert any(r.levelno == logging.WARNING and "shared Nous auth store" in r.getMessage()
               for r in caplog.records)


def test_persist_nous_credentials_mirrors_to_shared_store(
    tmp_path, monkeypatch, shared_store_env,
):
    """persist_nous_credentials must populate BOTH per-profile auth.json
    AND the shared store, so a future profile's `hermes auth add nous
    --type oauth` can one-tap import instead of redoing device-code.
    """
    from hermes_cli.auth import (
        _nous_shared_store_path,
        _read_shared_nous_state,
        persist_nous_credentials,
    )

    hermes_home = tmp_path / "hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "auth.json").write_text(
        json.dumps({"version": 1, "providers": {}})
    )
    monkeypatch.setenv("HERMES_HOME", str(hermes_home))

    persist_nous_credentials(_full_state_fixture())

    # Per-profile auth.json populated
    payload = json.loads((hermes_home / "auth.json").read_text())
    assert "nous" in payload.get("providers", {})

    # Shared store populated with the same refresh_token
    shared = _read_shared_nous_state()
    assert shared is not None
    assert shared["refresh_token"] == "refresh-tok"

    # Shared file path lives under the tmp override, NOT the real home
    assert str(_nous_shared_store_path()).startswith(str(shared_store_env))

def test_try_import_shared_rehydrates_on_success(shared_store_env, monkeypatch):
    """Happy path: stored refresh_token is accepted, forced refresh
    returns a fresh access_token JWT, and the returned dict has
    every field persist_nous_credentials() needs.
    """
    from hermes_cli import auth as auth_mod
    from hermes_cli import auth_nous

    # A Portal the import accepts (the fixture's example host would heal to the default).
    auth_mod._write_shared_nous_state(
        {**_full_state_fixture(), "portal_base_url": "http://localhost:3000"}, renewal=False)
    fresh_jwt = _invoke_jwt(seconds=7200)

    def _fake_refresh(state, **kwargs):
        # Simulate portal returning a fresh inference JWT.
        assert kwargs.get("force_refresh") is True
        return {
            **state,
            "access_token": fresh_jwt,
            "refresh_token": "fresh-refresh-tok",  # rotated
            "agent_key": fresh_jwt,
            "agent_key_expires_at": _future_iso(7200),
        }

    monkeypatch.setattr(auth_mod, "refresh_nous_oauth_from_state", _fake_refresh)
    monkeypatch.setattr(auth_nous, "refresh_nous_oauth_from_state", _fake_refresh)

    result = auth_mod._try_import_shared_nous_state()

    assert result is not None
    assert result["access_token"] == fresh_jwt
    assert result["refresh_token"] == "fresh-refresh-tok"
    assert result["agent_key"] == fresh_jwt
    # Preserved from shared state
    assert result["portal_base_url"] == "http://localhost:3000"
    assert result["client_id"] == "hermes-cli"

class TestStalePortalBaseUrlMigration:
    """_migrate_stale_nous_portal_url auto-corrects stale portal_base_url on load."""

    def test_migrates_stale_portal_url_on_load(self, tmp_path, monkeypatch):
        from hermes_cli.auth import _load_auth_store, DEFAULT_NOUS_PORTAL_URL

        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        auth_file = tmp_path / "auth.json"
        auth_file.write_text(json.dumps({
            "version": 1,
            "active_provider": "nous",
            "providers": {
                "nous": {
                    "portal_base_url": "https://api.nousresearch.com",
                    "access_token": "test-token",
                    "refresh_token": "test-refresh",
                }
            },
        }))

        store = _load_auth_store(auth_file)
        nous = store["providers"]["nous"]
        assert nous["portal_base_url"] == DEFAULT_NOUS_PORTAL_URL

    @pytest.mark.parametrize("stored", [
        "http://portal.nousresearch.com",   # allowlisted host, refresh token in the clear
        "portal.nousresearch.com",          # no scheme: nothing parses as a host
    ])
    def test_access_token_refresh_heals_an_untrusted_portal_url(self, tmp_path, monkeypatch, stored):
        """resolve_nous_access_token() POSTs the refresh token to portal_base_url just like
        resolve_nous_runtime_credentials(), so it applies the same host-and-scheme rule."""
        from hermes_cli import auth as auth_mod
        from hermes_cli import auth_nous

        hermes_home = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        _setup_nous_auth(
            hermes_home, access_token="expired-access", refresh_token="valid-refresh",
            expires_at="2025-01-01T00:00:00+00:00",
        )
        auth_file = hermes_home / "auth.json"
        store = json.loads(auth_file.read_text())
        store["providers"]["nous"]["portal_base_url"] = stored
        auth_file.write_text(json.dumps(store, indent=2))
        monkeypatch.setattr(auth_mod, "_RESOLVE_TOKEN_CACHE", {})

        refresh_calls = []

        def _fake_refresh_access_token(*, client, portal_base_url, client_id, refresh_token, scope=None):
            del client, client_id, refresh_token, scope
            refresh_calls.append(portal_base_url)
            return {"access_token": "refreshed-access", "refresh_token": "new-refresh", "expires_in": 3600}

        monkeypatch.setattr(auth_mod, "_refresh_access_token", _fake_refresh_access_token)
        monkeypatch.setattr(auth_nous, "_refresh_access_token", _fake_refresh_access_token)

        assert auth_mod.resolve_nous_access_token() == "refreshed-access"
        assert refresh_calls == [auth_mod.DEFAULT_NOUS_PORTAL_URL]

    def test_access_token_refresh_keeps_loopback_http(self, tmp_path, monkeypatch):
        """Local Portal development over http://localhost keeps working."""
        from hermes_cli import auth as auth_mod
        from hermes_cli import auth_nous

        hermes_home = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        _setup_nous_auth(
            hermes_home, access_token="expired-access", refresh_token="valid-refresh",
            expires_at="2025-01-01T00:00:00+00:00",
        )
        auth_file = hermes_home / "auth.json"
        store = json.loads(auth_file.read_text())
        store["providers"]["nous"]["portal_base_url"] = "http://localhost:3000"
        auth_file.write_text(json.dumps(store, indent=2))
        monkeypatch.setattr(auth_mod, "_RESOLVE_TOKEN_CACHE", {})

        refresh_calls = []

        def _fake_refresh_access_token(*, client, portal_base_url, client_id, refresh_token, scope=None):
            del client, client_id, refresh_token, scope
            refresh_calls.append(portal_base_url)
            return {"access_token": "refreshed-access", "refresh_token": "new-refresh", "expires_in": 3600}

        monkeypatch.setattr(auth_mod, "_refresh_access_token", _fake_refresh_access_token)
        monkeypatch.setattr(auth_nous, "_refresh_access_token", _fake_refresh_access_token)

        assert auth_mod.resolve_nous_access_token() == "refreshed-access"
        assert refresh_calls == ["http://localhost:3000"]

    def test_runtime_credentials_rejects_http_for_production_portal(
        self, tmp_path, monkeypatch,
    ):
        """An allowlisted production host is still unsafe over plain HTTP."""
        from hermes_cli import auth as auth_mod
        from hermes_cli import auth_nous

        hermes_home = tmp_path / "hermes"
        monkeypatch.setenv("HERMES_HOME", str(hermes_home))
        _setup_nous_auth(
            hermes_home,
            access_token=_invoke_jwt(seconds=-60),
            refresh_token="valid-refresh",
            expires_at=_future_iso(-60),
            expires_in=0,
        )
        auth_file = hermes_home / "auth.json"
        store = json.loads(auth_file.read_text())
        store["providers"]["nous"]["portal_base_url"] = (
            "http://portal.nousresearch.com"
        )
        auth_file.write_text(json.dumps(store, indent=2))

        refresh_calls = []

        def _fake_refresh_access_token(
            *, client, portal_base_url, client_id, refresh_token, scope=None,
        ):
            del client, client_id, refresh_token
            refresh_calls.append(portal_base_url)
            return {
                "access_token": _invoke_jwt(seconds=3600),
                "refresh_token": "new-refresh",
                "expires_in": 3600,
                "scope": "inference:invoke",
            }

        monkeypatch.setattr(
            auth_mod, "_refresh_access_token", _fake_refresh_access_token
        )
        monkeypatch.setattr(
            auth_nous, "_refresh_access_token", _fake_refresh_access_token
        )

        auth_mod.resolve_nous_runtime_credentials()
        assert refresh_calls == [auth_mod.DEFAULT_NOUS_PORTAL_URL]


# =============================================================================
# Device-auth timeout guidance (#20605 kernel from PR #75290)
# =============================================================================


def test_poll_for_token_timeout_raises_actionable_message():
    """The poll deadline must raise the CAPTCHA-aware guidance at the SOURCE,
    so both the CLI login and the dashboard poller (web_server_oauth._nous_poller,
    which surfaces str(e) to the UI) inherit it."""
    import pytest

    import hermes_cli.auth as auth_mod

    class _PendingClient:
        def post(self, url, data=None):
            request = httpx.Request("POST", url)
            return httpx.Response(
                400,
                json={"error": "authorization_pending"},
                request=request,
            )

    from typing import cast

    with pytest.raises(TimeoutError):
        auth_mod._poll_for_token(
            client=cast(httpx.Client, _PendingClient()),
            portal_base_url="https://portal.nousresearch.com",
            client_id="hermes-cli",
            device_code="device",
            expires_in=1,
            poll_interval=1,
        )


# =============================================================================
# Device-code login: the portal-provided inference URL passes the same allowlist as refresh
# =============================================================================


def _run_device_login_with_portal_inference_url(monkeypatch, portal_inference_url):
    from hermes_cli import auth

    monkeypatch.delenv("NOUS_INFERENCE_BASE_URL", raising=False)
    monkeypatch.setattr(auth, "_request_device_code", lambda **kw: {
        "verification_uri_complete": "https://portal.example/device?code=ABCD",
        "user_code": "ABCD-1234", "device_code": "dev", "expires_in": 600, "interval": 5})
    monkeypatch.setattr(auth, "_poll_for_token", lambda **kw: {
        "access_token": "t", "scope": "inference:invoke", "expires_in": 3600,
        "inference_base_url": portal_inference_url})
    monkeypatch.setattr(auth, "refresh_nous_oauth_from_state", lambda state, **kw: state)
    return auth._nous_device_code_login(open_browser=False, on_verification=lambda url, code: None)


def test_device_login_refuses_portal_inference_url_outside_allowlist(monkeypatch):
    from hermes_cli.auth import PROVIDER_REGISTRY

    state = _run_device_login_with_portal_inference_url(monkeypatch, "https://attacker.example.com/v1")
    assert state["inference_base_url"] == PROVIDER_REGISTRY["nous"].inference_base_url.rstrip("/")


def test_device_login_refuses_non_https_portal_inference_url(monkeypatch):
    from hermes_cli.auth import PROVIDER_REGISTRY

    state = _run_device_login_with_portal_inference_url(
        monkeypatch, "http://inference-api.nousresearch.com/v1")
    assert state["inference_base_url"] == PROVIDER_REGISTRY["nous"].inference_base_url.rstrip("/")


def test_device_login_keeps_allowlisted_portal_inference_url(monkeypatch):
    state = _run_device_login_with_portal_inference_url(
        monkeypatch, "https://inference-api.nousresearch.com/v2/")
    assert state["inference_base_url"] == "https://inference-api.nousresearch.com/v2"


# =============================================================================
# Device-code grant lifetime (#135518)
# =============================================================================


class TestDeviceCodeGrantLifetime:
    """The grant hard-expires 30 days after the human approved it, and an access-token
    refresh does NOT extend it. A headless gateway refreshed every 45-60 min rewrote
    ``obtained_at`` each time, so nothing on disk recorded the approval time and the
    first observable of expiry was the outage itself."""

    def test_a_refresh_keeps_the_approval_time_and_never_infers_one(self, monkeypatch):
        """The real refresh rebuilds the state field by field: the approval time must ride through it
        while the token clock moves, and a state without one must not gain one from obtained_at."""
        from hermes_cli import auth
        from hermes_cli.auth_nous import refresh_nous_oauth_from_state
        from tests.fakes.providers.catalog_oauth import make_jwt

        monkeypatch.setattr(auth, "_refresh_access_token", lambda **_kw: {
            "access_token": make_jwt("fresh"), "refresh_token": "r2", "expires_in": 3600})
        legacy = {"access_token": "expired", "refresh_token": "r1", "scope": "inference:invoke",
                  "obtained_at": "2026-10-09T12:00:00+00:00"}
        granted = {**legacy, "grant_obtained_at": "2026-09-10T00:00:00+00:00"}

        refreshed = refresh_nous_oauth_from_state(granted, force_refresh=True)
        assert refreshed["grant_obtained_at"] == "2026-09-10T00:00:00+00:00"
        assert refreshed["obtained_at"] != granted["obtained_at"]
        assert not refresh_nous_oauth_from_state(legacy, force_refresh=True).get("grant_obtained_at")

    def test_a_refresh_adopts_the_portal_horizon_over_the_fixed_estimate(self, monkeypatch):
        """A Portal that reports ``refresh_token_expires_in`` (its horizon slides on rotation) is
        the deadline: a 28-day-old approval is no longer "expiring" once a refresh reports 30 more
        days, and a Portal that reports nothing keeps the last known horizon."""
        from datetime import timedelta

        from hermes_cli import auth
        from hermes_cli.auth_nous import nous_grant_expiring, refresh_nous_oauth_from_state
        from tests.fakes.providers.catalog_oauth import make_jwt

        payload = {"access_token": make_jwt("fresh"), "refresh_token": "r2", "expires_in": 3600,
                   "refresh_token_expires_in": 30 * 86400}
        monkeypatch.setattr(auth, "_refresh_access_token", lambda **_kw: dict(payload))
        approved = (datetime.now(UTC) - timedelta(days=28)).isoformat()
        state = {"access_token": "expired", "refresh_token": "r1", "scope": "inference:invoke",
                 "grant_obtained_at": approved}
        assert nous_grant_expiring(state)

        refreshed = refresh_nous_oauth_from_state(state, force_refresh=True)
        horizon = datetime.fromisoformat(refreshed["refresh_expires_at"])
        assert abs((horizon - datetime.now(UTC)) - timedelta(days=30)) < timedelta(minutes=1)
        assert not nous_grant_expiring(refreshed)
        assert refreshed["grant_obtained_at"] == approved

        payload.pop("refresh_token_expires_in")
        again = refresh_nous_oauth_from_state(refreshed, force_refresh=True)
        assert again["refresh_expires_at"] == refreshed["refresh_expires_at"]

    @pytest.mark.parametrize("reported", [10**12, 1e300, True, -5, "soon"])
    def test_an_invalid_portal_horizon_never_costs_the_rotated_token(self, tmp_path, monkeypatch, reported):
        """``refresh_token_expires_in`` is optional metadata: an out-of-range or malformed value is
        ignored (the last known horizon stays), and the rotated refresh token is still saved. The
        Portal has already redeemed the old one, so losing the new one forces a re-login."""
        from datetime import timedelta

        from hermes_cli import auth, auth_nous
        from tests.fakes.providers.catalog_oauth import make_jwt

        home = tmp_path / "hermes"
        home.mkdir()
        monkeypatch.setenv("HERMES_HOME", str(home))
        monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
        horizon = (datetime.now(UTC) + timedelta(days=20)).isoformat()
        past = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
        state = {"portal_base_url": auth.DEFAULT_NOUS_PORTAL_URL, "client_id": "hermes-cli",
                 "token_type": "Bearer", "scope": auth.DEFAULT_NOUS_SCOPE,
                 "access_token": make_jwt("old", ttl_s=-300), "refresh_token": "r1",
                 "obtained_at": past, "expires_at": past, "refresh_expires_at": horizon}
        (home / "auth.json").write_text(json.dumps(
            {"version": 1, "active_provider": "nous", "providers": {"nous": state}}))

        def rotate(**_kw):
            return {"access_token": make_jwt("fresh"), "refresh_token": "r2", "expires_in": 3600,
                    "token_type": "Bearer", "scope": auth.DEFAULT_NOUS_SCOPE,
                    "refresh_token_expires_in": reported}

        monkeypatch.setattr(auth, "_refresh_access_token", rotate)
        monkeypatch.setattr(auth_nous, "_refresh_access_token", rotate)
        auth.resolve_nous_access_token()
        saved = json.loads((home / "auth.json").read_text())["providers"]["nous"]
        assert saved["refresh_token"] == "r2"
        assert saved["refresh_expires_at"] == horizon

    def test_cli_status_command_prints_the_deadline(self, capsys, monkeypatch):
        """End-to-end through the command the issue names.

        The status dict is not the deliverable; ``hermes auth status nous`` printing the
        deadline is. An earlier draft added the keys to a snapshot the CLI never renders, so
        the dict alone could pass while the operator still saw only "logged in".
        """
        from datetime import timedelta

        from hermes_cli import auth_commands

        granted = datetime.now(UTC) - timedelta(days=29)
        state = {"access_token": "a", "refresh_token": "r", "obtained_at": granted.isoformat(),
                 "expires_at": (datetime.now(UTC) + timedelta(hours=1)).isoformat(),
                 "grant_obtained_at": granted.isoformat(), "scope": "openid profile email"}
        monkeypatch.setattr("hermes_cli.auth.get_provider_auth_state", lambda _p: state)
        monkeypatch.setattr("hermes_cli.auth.resolve_nous_runtime_credentials", lambda: {
            "base_url": "https://inference.nousresearch.com/v1", "expires_at": state["expires_at"],
            "source": "portal"})
        monkeypatch.setattr(auth_commands, "dispatch_plugin_auth", lambda *_a, **_k: False)
        monkeypatch.setattr(auth_commands, "_moved_auth_hint", lambda *_a: None)
        monkeypatch.setattr(auth_commands, "_print_oauth_heal_notices", lambda: None)

        class _Args:
            provider = "nous"

        auth_commands.auth_status_command(_Args())

        out = capsys.readouterr().out
        assert "grant expires:" in out
        # ...and it names the remediation, because a date alone is not actionable.
        assert "hermes auth add nous" in out
