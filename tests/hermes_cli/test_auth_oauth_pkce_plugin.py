"""Tests for PKCE OAuth cancellation (error=access_denied), 10-minute default timeout,
manual callback URL paste fallback for remote/SSH hosts, OIDC nonce handling, and
generic plugin PKCE core seams (Desktop OAuth router, refreshable session detection,
and default-model fallback)."""

from __future__ import annotations

import errno
import socket
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

import pytest

import hermes_cli.auth
import providers
from hermes_cli import auth_oauth_pkce_plugin as pkce
from hermes_cli.auth_constants import AuthError
from providers import register_provider
from providers.base import ProviderProfile
from tests.providers.fake_pkce_idp import FakeIdP
from tests.waiting import wait_until


def test_loopback_timeout_closes_listener_and_frees_port(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: False)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    cfg = pkce.OAuthPKCEConfig(
        client_id="cid",
        authorize_url="https://accounts.google.com/o/oauth2/v2/auth",
        token_url="https://oauth2.googleapis.com/token",
        allowed_hosts=("accounts.google.com", "oauth2.googleapis.com"),
        redirect_port=port,
        redirect_path="/oauth2callback",
        timeout_seconds=0.1,
        allow_manual_callback_paste=False,
    )
    with pytest.raises(AuthError) as excinfo:
        pkce.login("google-timeout-test", cfg, open_browser=False)
    assert excinfo.value.code == "oauth_callback_timeout"

    # Listener socket must be fully closed so the port can immediately be bound again.
    with socket.socket() as check:
        check.bind(("127.0.0.1", port))


def test_access_denied_cancels_neutrally_preserves_existing_accounts_and_never_loops_browser(
    monkeypatch, tmp_path, request, capsys
):
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    provider_name = "test-cancel-provider"
    browser_opens: list[str] = []
    callback_html: list[str] = []
    token_calls: list[dict[str, str]] = []
    browser_hits: list[threading.Thread] = []

    def browser_clicks_cancel(url: str) -> bool:
        browser_opens.append(url)
        q = parse_qs(urlparse(url).query)
        cancel_url = f"{q['redirect_uri'][0]}?{urlencode({'error': 'access_denied', 'state': q['state'][0]})}"

        def _hit() -> None:
            with urlopen(cancel_url, timeout=5) as resp:
                assert resp.status == 200
                callback_html.append(resp.read().decode("utf-8"))

        hit = threading.Thread(target=_hit, daemon=True)
        browser_hits.append(hit)
        hit.start()
        return True

    monkeypatch.setattr(pkce.webbrowser, "open", browser_clicks_cancel)
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: True)

    cfg = pkce.OAuthPKCEConfig(
        client_id="test-cid",
        authorize_url="https://accounts.google.com/o/oauth2/v2/auth",
        token_url="https://oauth2.googleapis.com/token",
        redirect_path="/oauth2callback",
        label="Example PKCE plan",
        token_request=lambda grant: (token_calls.append(grant), {"access_token": "never"})[1],
        timeout_seconds=5.0,
    )
    handler = pkce.pkce_auth_handler(cfg)
    register_provider(ProviderProfile(
        name=provider_name,
        auth_type="oauth_external",
        base_url="https://example.invalid/v1",
        auth_handler=handler,
        refresh_credential=pkce.pkce_refresh_credential(cfg),
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(provider_name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(provider_name, None),
    ))

    # Pre-seed an existing signed-in account in the pool.
    existing_entry = load_pool(provider_name).add_entry(PooledCredential(
        provider=provider_name,
        id="keep01",
        label="existing@example.com",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source=pkce.POOL_SOURCE,
        access_token="ya29.existing-keep",
        refresh_token="1//existing-keep",
    ))

    # User starts a new sign-in and clicks Cancel (error=access_denied).
    assert handler("add", SimpleNamespace(provider=provider_name, no_browser=False)) is True

    # 1. Browser opened once only — never reopened in a loop.
    assert len(browser_opens) == 1
    # 2. /token was NEVER contacted.
    assert token_calls == []
    # 3. Neutral cancellation page rendered and neutral message printed.
    # The handler returns once the server has the callback; the browser
    # thread reads the page after that, so wait for it before checking.
    for hit in browser_hits:
        hit.join(timeout=10)
    assert callback_html and "canceled" in callback_html[0].lower()
    out = capsys.readouterr().out
    assert "canceled" in out.lower()
    # 4. Existing signed-in account was preserved untouched!
    remaining = load_pool(provider_name).entries()
    assert len(remaining) == 1
    assert remaining[0].id == existing_entry.id
    assert remaining[0].access_token == "ya29.existing-keep"


def test_forged_access_denied_with_wrong_state_rejected_as_state_mismatch():
    with pytest.raises(AuthError) as excinfo:
        pkce.parse_oauth_callback_url(
            "http://127.0.0.1:53682/oauth2callback?error=access_denied&state=wrong-state",
            expected_state="expected-state",
            provider="example-pkce",
        )
    assert excinfo.value.code == "oauth_state_mismatch"
    assert not isinstance(excinfo.value, pkce.OAuthLoginCancelled)


def test_parse_oauth_callback_url_handles_success_cancel_and_invalid_input():
    parsed = pkce.parse_oauth_callback_url(
        '  "http://127.0.0.1:53682/oauth2callback?code=4%2F0abc&state=st-123"  ',
        expected_state="st-123",
        provider="example-pkce",
    )
    assert parsed["code"] == "4/0abc"
    assert parsed["state"] == "st-123"

    with pytest.raises(pkce.OAuthLoginCancelled) as cancel_exc:
        pkce.parse_oauth_callback_url(
            "http://127.0.0.1:53682/oauth2callback?error=access_denied&state=st-123",
            expected_state="st-123",
            provider="example-pkce",
            label="Example PKCE plan",
        )
    assert cancel_exc.value.code == "oauth_access_denied"
    assert cancel_exc.value.retryable is True

    assert pkce.parse_oauth_callback_url("not a callback url", expected_state="st-123") is None  # bare code
    with pytest.raises(ValueError):
        pkce.parse_oauth_callback_url("http://127.0.0.1:53682/oauth2callback", expected_state="st-123")


def test_remote_ssh_manual_callback_url_paste_completes_pkce_exchange_and_prints_both_hints(
    monkeypatch, tmp_path, capsys
):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setenv("SSH_TTY", "/dev/pts/1")
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: False)

    idp = FakeIdP().start()
    try:
        import httpx

        url_ready = threading.Event()
        captured_redirect: list[str] = []
        orig_print = print

        def intercept_print(*args, **kwargs):
            text = " ".join(str(a) for a in args)
            if f"{idp.base}/authorize?" in text:
                for line in text.splitlines():
                    stripped = line.strip()
                    if stripped.startswith(f"{idp.base}/authorize?"):
                        resp = httpx.get(stripped, follow_redirects=False, timeout=5.0)
                        assert resp.status_code == 302
                        captured_redirect.append(resp.headers["location"])
                        url_ready.set()
            return orig_print(*args, **kwargs)

        monkeypatch.setattr("builtins.print", intercept_print)

        def manual_reader() -> str | None:
            assert url_ready.wait(timeout=5.0)
            return captured_redirect[0]

        cfg = pkce.OAuthPKCEConfig(
            client_id="remote-client",
            authorize_url=f"{idp.base}/authorize",
            token_url=f"{idp.base}/token",
            scopes=("openid", "email"),
            redirect_path="/oauth2callback",
            timeout_seconds=5.0,
            allow_manual_callback_paste=True,
        )
        tokens = pkce.login("example-remote", cfg, open_browser=False, manual_callback_reader=manual_reader)
        assert tokens["access_token"].startswith("at-")
        assert tokens["refresh_token"] in idp.refresh_tokens
        out = capsys.readouterr().out
        assert "ssh -N -L" in out
        assert "paste it here" in out.lower()
    finally:
        idp.stop()


def test_cli_auth_parser_wires_disconnect_sub_and_force_consent(monkeypatch, tmp_path):
    """`hermes auth disconnect`, `--sub`, and `--force-consent` parse and dispatch cleanly."""
    import argparse

    from hermes_cli.auth_commands import auth_command
    from hermes_cli.subcommands.auth import build_auth_parser

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    seen: list[tuple[str, Any, Any, bool]] = []

    def fake_dispatch(action: str, args: Any, provider: str) -> bool:
        seen.append((action, provider, getattr(args, "sub", None), getattr(args, "force_consent", False)))
        return True

    monkeypatch.setattr("hermes_cli.auth_commands.dispatch_plugin_auth", fake_dispatch)

    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    build_auth_parser(subparsers, cmd_auth=auth_command)

    for argv, expected in (
        (["auth", "add", "example-oauth", "--force-consent"], ("add", "example-oauth", None, True)),
        (["auth", "logout", "example-oauth", "--sub", "sub-1"], ("logout", "example-oauth", "sub-1", False)),
        (["auth", "disconnect", "example-oauth", "--sub", "sub-2"], ("disconnect", "example-oauth", "sub-2", False)),
    ):
        parsed = parser.parse_args(argv)
        parsed.func(parsed)
        assert seen[-1] == expected


def test_desktop_oauth_router_generic_pkce_start_poll_submit_active_provider_and_disconnect(
    monkeypatch, tmp_path, request
):
    """Generic PKCE ProviderProfile hooks drive /api/providers/oauth start, poll, submit,
    mark_provider_active_if_unset, and split sign_out vs disconnect cleanly."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.web_routers import oauth as oauth_router

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(oauth_router, "_require_token", lambda _req: None)
    provider_name = "test-desktop-pkce"
    state: dict[str, Any] = {"signed_in": False, "email": None, "disconnect_modes": []}

    def start_pkce() -> dict[str, Any]:
        cfg = pkce.OAuthPKCEConfig(
            client_id="desktop-cid",
            authorize_url="https://accounts.example.invalid/authorize",
            token_url="https://accounts.example.invalid/token",
            scopes=("openid", "email"),
            allowed_hosts=("accounts.example.invalid",),
            redirect_host="127.0.0.1",
            redirect_path="/oauth2callback",
            oidc_nonce=True,
            allow_manual_callback_paste=True,
            token_request=lambda grant: {
                "access_token": f"at-{grant['code']}",
                "refresh_token": f"rt-{grant['code']}",
                "expires_in": 3600,
            },
        )
        session = pkce.start_pkce_session(provider_name, cfg)

        def on_complete(tokens: dict[str, Any]) -> dict[str, Any]:
            state["signed_in"] = True
            state["email"] = "desktop@example.com"
            return {"email": "desktop@example.com", "account_email": "desktop@example.com"}

        return {"session": session, "on_complete": on_complete}

    def disconnect_account(*, mode: str = "disconnect", sub: str | None = None) -> dict[str, Any]:
        state["disconnect_modes"].append(mode)
        state["signed_in"] = False
        state["email"] = None
        return {
            "mode": mode,
            "revoked": mode == "disconnect",
            "removed_subs": ["sub-desktop"],
            "connections_url": "https://accounts.example.invalid/connections",
        }

    def account_status() -> dict[str, Any]:
        return {
            "logged_in": state["signed_in"],
            "email": state["email"],
            "account_email": state["email"],
        }

    register_provider(ProviderProfile(
        name=provider_name,
        display_name="Example PKCE",
        auth_type="oauth_external",
        base_url="https://api.example.invalid/v1",
        account_card={"name": "Example PKCE", "flow": "pkce"},
        account_status=account_status,
        start_pkce_login=start_pkce,
        disconnect_account=disconnect_account,
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(provider_name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(provider_name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(provider_name),
    ))

    app = FastAPI()
    app.include_router(oauth_router.router)
    client = TestClient(app)

    listing = client.get("/api/providers/oauth").json()["providers"]
    card = next(p for p in listing if p["id"] == provider_name)
    assert card["flow"] == "pkce"
    assert card["disconnectable"] is True
    assert card["status"]["logged_in"] is False

    # Loopback sign-in via /start + /poll sets active_provider when unset.
    started = client.post(f"/api/providers/oauth/{provider_name}/start").json()
    assert started["flow"] == "pkce"
    q = parse_qs(urlparse(started["auth_url"]).query)
    assert "nonce" in q and len(q["nonce"][0]) >= 20
    urlopen(f"{q['redirect_uri'][0]}?{urlencode({'code': 'code-loop', 'state': q['state'][0]})}", timeout=5).close()

    def _settled() -> dict[str, Any] | None:
        body = client.get(f"/api/providers/oauth/{provider_name}/poll/{started['session_id']}").json()
        return body if body["status"] != "pending" else None

    polled = wait_until(_settled, timeout=5.0, what="loopback PKCE session leaves pending")
    assert polled["status"] == "approved"
    assert polled["account_email"] == "desktop@example.com"
    assert hermes_cli.auth.get_active_provider() == provider_name

    # DELETE ?mode=sign_out calls disconnect_account(mode="sign_out").
    out = client.delete(f"/api/providers/oauth/{provider_name}?mode=sign_out")
    assert out.status_code == 200
    assert out.json()["revoked"] is False

    # Manual paste via /submit completes and DELETE ?mode=disconnect revokes.
    started2 = client.post(f"/api/providers/oauth/{provider_name}/start").json()
    q2 = parse_qs(urlparse(started2["auth_url"]).query)
    pasted = f"{q2['redirect_uri'][0]}?{urlencode({'code': 'code-paste', 'state': q2['state'][0]})}"
    sub_resp = client.post(
        f"/api/providers/oauth/{provider_name}/submit",
        json={"session_id": started2["session_id"], "code": pasted},
    )
    assert sub_resp.status_code == 200
    assert sub_resp.json()["ok"] is True
    assert sub_resp.json()["account_email"] == "desktop@example.com"

    disc = client.delete(f"/api/providers/oauth/{provider_name}?mode=disconnect")
    assert disc.status_code == 200
    assert disc.json()["revoked"] is True
    assert state["disconnect_modes"] == ["sign_out", "disconnect"]


def test_refreshable_oauth_session_counts_as_configured_and_default_model_fallback_is_narrow(
    monkeypatch, tmp_path, request
):
    """Expired access token with valid refresh token (needs_refresh=True) remains configured;
    get_default_model_for_provider falls back to fallback_models[0] ONLY for unlisted
    oauth_external profiles without changing api_key providers."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool
    from gateway import run_turn_prepare, session_authorities, session_policy, session_worker_construct
    from hermes_cli.auth import (
        PROVIDER_REGISTRY,
        _logged_in_oauth_active_provider,
        get_auth_status,
        mark_provider_active_if_unset,
    )
    from hermes_cli.main import _auth_store_logged_in, _has_any_provider_configured
    from hermes_cli.models import get_default_model_for_provider

    home = tmp_path / "fresh-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for k in ("OPENROUTER_API_KEY", "OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN",
              "OPENAI_BASE_URL", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)

    oauth_slug = "test-unlisted-oauth"
    apikey_slug = "test-unlisted-apikey"
    register_provider(ProviderProfile(
        name=oauth_slug,
        auth_type="oauth_external",
        base_url="https://api.example.invalid/v1",
        supports_model_listing=False,
        fallback_models=("oauth-default-model", "oauth-backup-model"),
        refresh_credential=lambda entry: {
            "access_token": "at-refreshed",
            "expires_at_ms": int((time.time() + 3600) * 1000),
        },
    ))
    register_provider(ProviderProfile(
        name=apikey_slug,
        auth_type="api_key",
        base_url="https://api.example.invalid/v1",
        supports_model_listing=True,
        fallback_models=("should-not-become-default",),
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(oauth_slug, None),
        providers._REGISTRY.pop(apikey_slug, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(oauth_slug, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(apikey_slug, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(oauth_slug),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(apikey_slug),
    ))

    load_pool(oauth_slug).add_entry(PooledCredential(
        provider=oauth_slug,
        id="exp01",
        label="u@example.com",
        auth_type=AUTH_TYPE_OAUTH,
        priority=0,
        source=pkce.POOL_SOURCE,
        access_token="at-expired",
        refresh_token="rt-valid-7d",
        expires_at_ms=int((time.time() - 3600) * 1000),
    ))
    mark_provider_active_if_unset(oauth_slug)

    st = get_auth_status(oauth_slug)
    assert st["logged_in"] is False
    assert st["needs_refresh"] is True
    assert _auth_store_logged_in(home / "auth.json", PROVIDER_REGISTRY, strict_profile_scope=False) is True
    assert _has_any_provider_configured(strict_profile_scope=True) is True
    assert _logged_in_oauth_active_provider() == oauth_slug

    # Narrow fallback: unlisted oauth_external gets fallback_models[0]; api_key stays "".
    assert get_default_model_for_provider(oauth_slug) == "oauth-default-model"
    assert get_default_model_for_provider(apikey_slug) == ""
    assert get_default_model_for_provider("fireworks") == ""

    # Launch-policy runtime populates empty model from get_default_model_for_provider.
    fake_policy = SimpleNamespace(effective=lambda auth: ({"model": {"provider": "auto"}}, ""))
    monkeypatch.setattr(session_authorities, "active_authority", lambda runner: object())
    monkeypatch.setattr(session_policy, "route_launch_key", lambda *a, **k: None)
    monkeypatch.setattr(
        session_worker_construct,
        "route_runtime",
        lambda *a, **k: ({"provider": oauth_slug, "api_key": "at-ok", "base_url": "https://api.example.invalid/v1"}, None),
    )
    model, kwargs = run_turn_prepare._resolve_policy_agent_runtime(SimpleNamespace(), fake_policy)
    assert kwargs["provider"] == oauth_slug
    assert model == "oauth-default-model"


def test_targeted_pkce_logout_preserves_other_accounts_and_rejects_unknown_sub(monkeypatch, tmp_path):
    """Targeted `hermes auth logout <provider> --sub <id>` removes only the matching row
    and fails cleanly without deleting unrelated accounts when --sub is unknown."""
    from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    provider_name = "test-targeted-logout"
    cfg = pkce.OAuthPKCEConfig(
        client_id="cid",
        authorize_url="https://accounts.example.invalid/authorize",
        token_url="https://accounts.example.invalid/token",
        allowed_hosts=("accounts.example.invalid",),
    )
    handler = pkce.pkce_auth_handler(cfg)
    pool = load_pool(provider_name)
    pool.add_entry(PooledCredential(
        provider=provider_name, id="alice", label="alice@example.com", auth_type=AUTH_TYPE_OAUTH,
        priority=0, source=pkce.POOL_SOURCE, access_token="at-a", refresh_token="rt-a",
    ))
    pool.add_entry(PooledCredential(
        provider=provider_name, id="bob", label="bob@example.com", auth_type=AUTH_TYPE_OAUTH,
        priority=1, source=pkce.POOL_SOURCE, access_token="at-b", refresh_token="rt-b",
    ))

    # Unknown --sub raises without mutating any stored rows.
    with pytest.raises(AuthError) as missing:
        handler("logout", SimpleNamespace(provider=provider_name, sub="carol"))
    assert missing.value.code == "oauth_logout_target_not_found"
    assert [e.id for e in load_pool(provider_name).entries()] == ["alice", "bob"]

    # Matching --sub removes only Alice and keeps Bob intact.
    assert handler("logout", SimpleNamespace(provider=provider_name, sub="alice")) is True
    assert [e.id for e in load_pool(provider_name).entries()] == ["bob"]


def test_manual_pkce_submit_stays_pending_during_exchange_and_honors_cancellation(monkeypatch, tmp_path, request):
    """During a slow manual /submit exchange, /poll remains pending (never approved before
    persistence), and cancelling before persistence prevents saving credentials or activation."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.web_routers import oauth as oauth_router

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(oauth_router, "_require_token", lambda _req: None)
    provider_name = "test-submit-cancel-race"
    exchange_started = threading.Event()
    release_exchange = threading.Event()
    persisted: list[dict[str, Any]] = []

    def start_pkce() -> dict[str, Any]:
        def slow_exchange(grant: dict[str, str]) -> dict[str, Any]:
            exchange_started.set()
            assert release_exchange.wait(timeout=5.0)
            return {"access_token": "at-late", "refresh_token": "rt-late", "expires_in": 3600}

        cfg = pkce.OAuthPKCEConfig(
            client_id="race-cid",
            authorize_url="https://accounts.example.invalid/authorize",
            token_url="https://accounts.example.invalid/token",
            allowed_hosts=("accounts.example.invalid",),
            redirect_host="127.0.0.1",
            redirect_path="/oauth2callback",
            allow_manual_callback_paste=True,
            token_request=slow_exchange,
        )
        session = pkce.start_pkce_session(provider_name, cfg)
        return {"session": session, "on_complete": lambda tok: (persisted.append(dict(tok)), {})[1]}

    register_provider(ProviderProfile(
        name=provider_name,
        display_name="Race PKCE",
        auth_type="oauth_external",
        base_url="https://api.example.invalid/v1",
        account_card={"name": "Race PKCE", "flow": "pkce"},
        start_pkce_login=start_pkce,
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(provider_name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(provider_name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(provider_name),
    ))

    app = FastAPI()
    app.include_router(oauth_router.router)
    client = TestClient(app)

    started = client.post(f"/api/providers/oauth/{provider_name}/start").json()
    q = parse_qs(urlparse(started["auth_url"]).query)
    pasted = f"{q['redirect_uri'][0]}?{urlencode({'code': 'code-slow', 'state': q['state'][0]})}"

    submit_out: dict[str, Any] = {}

    def run_submit() -> None:
        resp = client.post(
            f"/api/providers/oauth/{provider_name}/submit",
            json={"session_id": started["session_id"], "code": pasted},
        )
        submit_out["status_code"] = resp.status_code
        submit_out["body"] = resp.json()

    t = threading.Thread(target=run_submit, daemon=True)
    t.start()
    assert exchange_started.wait(timeout=5.0)
    # Wait until the loopback poller thread exits after submit_code() closes the listener.
    wait_until(
        lambda: not any(th.is_alive() and th.name.startswith("oauth-") for th in threading.enumerate()),
        timeout=5.0,
        what="loopback PKCE poller threads exit after submit_code() closes the listener",
    )

    # While exchange is in flight, poll MUST remain pending and nothing persisted.
    mid_poll = client.get(f"/api/providers/oauth/{provider_name}/poll/{started['session_id']}").json()
    assert mid_poll["status"] == "pending"
    assert persisted == []

    # Cancel before exchange finishes -> submit MUST NOT persist or activate provider.
    cancel_resp = client.delete(f"/api/providers/oauth/sessions/{started['session_id']}").json()
    assert cancel_resp["ok"] is True
    release_exchange.set()
    t.join(timeout=5.0)

    assert submit_out["body"]["ok"] is False
    assert persisted == []
    assert hermes_cli.auth.get_active_provider() is None


def test_builtin_logout_rejects_targeted_sub_before_clearing_credentials(monkeypatch, tmp_path):
    """`hermes auth logout <built-in> --sub X` must fail without reaching the clear-everything path."""
    import argparse

    from hermes_cli.auth_commands import auth_command
    from hermes_cli.subcommands.auth import build_auth_parser

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    cleared: list[Any] = []
    monkeypatch.setattr(hermes_cli.auth, "logout_command", lambda a: cleared.append(("logout", a)))
    monkeypatch.setattr(hermes_cli.auth, "clear_provider_auth", lambda *a, **k: cleared.append(("clear", a)))

    parser = argparse.ArgumentParser(prog="hermes")
    build_auth_parser(parser.add_subparsers(dest="command"), cmd_auth=auth_command)

    parsed = parser.parse_args(["auth", "logout", "openai-codex", "--sub", "acct-1"])
    with pytest.raises(SystemExit) as excinfo:
        parsed.func(parsed)
    assert "does not support targeted logout" in str(excinfo.value.code)
    assert "nothing was changed" in str(excinfo.value.code)
    assert cleared == []

    # Without --sub the built-in path still runs unchanged.
    parsed = parser.parse_args(["auth", "logout", "openai-codex"])
    parsed.func(parsed)
    assert [kind for kind, _ in cleared] == ["logout"]
    assert cleared[0][1].provider == "openai-codex"


def test_pkce_auth_handler_force_consent_adds_prompt_consent(monkeypatch, tmp_path):
    """The real pkce_auth_handler forwards --force-consent as prompt=consent on the authorize URL."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: True)
    monkeypatch.setattr(pkce, "_pool_provider", lambda args: "test-force-consent")
    opened: list[str] = []

    def browser_cancels(url: str) -> bool:
        opened.append(url)
        q = parse_qs(urlparse(url).query)
        cancel = f"{q['redirect_uri'][0]}?{urlencode({'error': 'access_denied', 'state': q['state'][0]})}"
        threading.Thread(target=lambda: urlopen(cancel, timeout=5).close(), daemon=True).start()
        return True

    monkeypatch.setattr(pkce.webbrowser, "open", browser_cancels)
    cfg = pkce.OAuthPKCEConfig(
        client_id="cid",
        authorize_url="https://accounts.example.invalid/authorize",
        token_url="https://accounts.example.invalid/token",
        extra_authorize_params={"access_type": "offline"},
        timeout_seconds=5.0,
    )
    handler = pkce.pkce_auth_handler(cfg)
    assert handler("add", SimpleNamespace(provider="x", no_browser=False, force_consent=True)) is True
    assert handler("add", SimpleNamespace(provider="x", no_browser=False)) is True

    forced, default = (parse_qs(urlparse(u).query) for u in opened)
    assert forced["prompt"] == ["consent"]
    assert forced["access_type"] == ["offline"]
    assert "prompt" not in default


class _FakeConsole:
    """Stand-in for Windows ``msvcrt``: replays queued keystrokes through kbhit/getwch."""

    def __init__(self) -> None:
        self.keys: list[str] = []

    def kbhit(self) -> bool:
        return bool(self.keys)

    def getwch(self) -> str:
        return self.keys.pop(0)


class _TtyStdin:
    def isatty(self) -> bool:
        return True

    def fileno(self) -> int:
        return 0


def test_console_key_paste_accumulates_backspaces_and_skips_scan_codes():
    """Portable console key accumulation handles backspaces, scan codes, and Enter."""
    console = _FakeConsole()
    paste = pkce._TerminalPaste()
    console.keys = list("junk\b\b\b\b") + ["\xe0", "H"] + list("http://127.0.0.1:9/cb?code=win-code&state=s\r")
    line = paste._feed_console_keys(console.kbhit, console.getwch)
    assert line == "http://127.0.0.1:9/cb?code=win-code&state=s"


def test_paste_hint_is_not_advertised_when_stdin_is_not_a_tty(monkeypatch, tmp_path, capsys):
    """When stdin is not a terminal, _stdin_supports_poll() is False and login() does not advertise paste."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(sys, "stdin", None)
    assert pkce._stdin_supports_poll() is False
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: False)
    cfg = pkce.OAuthPKCEConfig(
        client_id="no-tty-cid",
        authorize_url="https://accounts.example.invalid/authorize",
        token_url="https://accounts.example.invalid/token",
        timeout_seconds=0.1,
    )
    capsys.readouterr()
    with pytest.raises(AuthError) as excinfo:
        pkce.login("test-no-tty-paste", cfg, open_browser=False)
    assert excinfo.value.code == "oauth_callback_timeout"
    assert "paste it here" not in capsys.readouterr().out.lower()


@pytest.mark.platforms("windows")
def test_windows_stdin_supports_poll_with_real_msvcrt(monkeypatch):
    """On a real Windows host, a TTY stdin is pollable via msvcrt."""
    monkeypatch.setattr(sys, "stdin", _TtyStdin())
    assert pkce._stdin_supports_poll() is True


def _make_bind_error(err_no: int, message: str = "bind failed"):
    def _fail(*args, **kwargs):
        os_err = PermissionError(err_no, message) if err_no in (errno.EPERM, errno.EACCES) else OSError(err_no, message)
        raise AuthError(f"Could not bind callback server: {os_err}", provider="test", code="oauth_callback_bind_failed") from os_err

    return _fail


def _make_bindless_cfg(**overrides: Any) -> tuple[pkce.OAuthPKCEConfig, dict[str, Any]]:
    captured: dict[str, Any] = {}

    def _token_request(grant: dict[str, str]) -> dict[str, Any]:
        captured["grant"] = dict(grant)
        return {"access_token": "tok-bindless", "refresh_token": "ref-bindless", "expires_in": 3600}

    defaults: dict[str, Any] = {
        "client_id": "cid-bindless",
        "authorize_url": "https://accounts.example.invalid/authorize",
        "token_url": "https://oauth2.example.invalid/token",
        "scopes": ("openid", "email"),
        "redirect_port": 0,
        "redirect_path": "/oauth2callback",
        "allowed_hosts": ("accounts.example.invalid", "oauth2.example.invalid"),
        "redirect_host": "127.0.0.1",
        "oidc_nonce": True,
        "allow_manual_callback_paste": True,
        "timeout_seconds": 2.0,
        "token_request": _token_request,
    }
    defaults.update(overrides)
    return pkce.OAuthPKCEConfig(**defaults), captured


def test_bind_eperm_falls_back_to_paste_only_and_submits(monkeypatch):
    """Under SocketBindDeny=any (EPERM), start() falls back to paste-only and submit_code() completes."""
    cfg, captured = _make_bindless_cfg()
    monkeypatch.setattr("hermes_cli.auth_device_flow._bind_loopback_callback_server", _make_bind_error(errno.EPERM))

    session = pkce.PKCELoopbackSession.start("bindless-test", cfg)
    assert session.has_loopback_listener is False
    parsed_redir = urlparse(session.redirect_uri)
    assert parsed_redir.hostname == "127.0.0.1"
    assert parsed_redir.port is not None and 49152 <= parsed_redir.port <= 65535
    assert parsed_redir.path == "/oauth2callback"

    auth_q = parse_qs(urlparse(session.auth_url).query)
    assert auth_q["redirect_uri"] == [session.redirect_uri]

    wait_results: list[Any] = []
    waiter = threading.Thread(target=lambda: wait_results.append(session.wait_for_callback()), daemon=True)
    waiter.start()

    pasted = f"{session.redirect_uri}?{urlencode({'code': 'paste-code-1', 'state': auth_q['state'][0]})}"
    tokens = session.submit_code(pasted)
    waiter.join(timeout=2.0)

    assert not waiter.is_alive()
    assert wait_results == [None]
    assert tokens["access_token"] == "tok-bindless"
    assert captured["grant"]["code"] == "paste-code-1"
    assert captured["grant"]["redirect_uri"] == session.redirect_uri
    assert captured["grant"]["nonce"] == auth_q["nonce"][0]


def test_bind_eacces_falls_back_and_preserves_pinned_port(monkeypatch):
    """EACCES also falls back to paste-only while preserving an explicitly pinned redirect_port."""
    cfg, _ = _make_bindless_cfg(redirect_port=8765)
    monkeypatch.setattr("hermes_cli.auth_device_flow._bind_loopback_callback_server", _make_bind_error(errno.EACCES))

    session = pkce.PKCELoopbackSession.start("bindless-pinned", cfg)
    assert session.has_loopback_listener is False
    assert session.redirect_uri == "http://127.0.0.1:8765/oauth2callback"
    session.close()
    session.close()


def test_bind_eaddrinuse_and_paste_disabled_do_not_fall_back(monkeypatch):
    """EADDRINUSE or allow_manual_callback_paste=False must still fail closed on bind failure."""
    cfg_pinned, _ = _make_bindless_cfg(redirect_port=8765)
    monkeypatch.setattr(
        "hermes_cli.auth_device_flow._bind_loopback_callback_server",
        _make_bind_error(errno.EADDRINUSE, "Address already in use"),
    )
    with pytest.raises(AuthError) as eaddr:
        pkce.PKCELoopbackSession.start("bind-inuse", cfg_pinned)
    assert eaddr.value.code == "oauth_callback_bind_failed"

    cfg_no_paste, _ = _make_bindless_cfg(allow_manual_callback_paste=False)
    monkeypatch.setattr("hermes_cli.auth_device_flow._bind_loopback_callback_server", _make_bind_error(errno.EPERM))
    with pytest.raises(AuthError) as nopaste:
        pkce.PKCELoopbackSession.start("bind-nopaste", cfg_no_paste)
    assert nopaste.value.code == "oauth_callback_bind_failed"


def test_bindless_wait_for_callback_honors_cancel_and_timeout(monkeypatch):
    """A bindless session exits cleanly on cancel and raises oauth_callback_timeout at deadline."""
    cfg, _ = _make_bindless_cfg(timeout_seconds=0.12)
    monkeypatch.setattr("hermes_cli.auth_device_flow._bind_loopback_callback_server", _make_bind_error(errno.EPERM))

    cancelled_session = pkce.PKCELoopbackSession.start("bindless-cancel", cfg)
    assert cancelled_session.wait_for_callback(cancelled=lambda: True) is None

    timeout_session = pkce.PKCELoopbackSession.start("bindless-timeout", cfg)
    with pytest.raises(AuthError) as excinfo:
        timeout_session.wait_for_callback()
    assert excinfo.value.code == "oauth_callback_timeout"


def test_bindless_cli_login_completes_via_manual_reader_and_fails_fast_without_paste_input(monkeypatch, capsys):
    """CLI login() skips the SSH port-forward hint in paste-only mode and fails fast if no paste input exists."""
    cfg, captured = _make_bindless_cfg(timeout_seconds=2.0)
    monkeypatch.setattr("hermes_cli.auth_device_flow._bind_loopback_callback_server", _make_bind_error(errno.EPERM))
    monkeypatch.setattr("hermes_cli.auth_device_flow._can_open_graphical_browser", lambda: False)

    seen: dict[str, pkce.PKCELoopbackSession] = {}
    orig_start = pkce.PKCELoopbackSession.start

    def _capture_start(*args, **kwargs):
        sess = orig_start(*args, **kwargs)
        seen["sess"] = sess
        return sess

    def _manual_reader() -> str:
        wait_until(lambda: "sess" in seen, timeout=1.0)
        sess = seen["sess"]
        q = parse_qs(urlparse(sess.auth_url).query)
        return f"{sess.redirect_uri}?{urlencode({'code': 'cli-paste-1', 'state': q['state'][0]})}"

    monkeypatch.setattr(pkce.PKCELoopbackSession, "start", _capture_start)
    capsys.readouterr()
    tokens = pkce.login("bindless-cli", cfg, open_browser=False, manual_callback_reader=_manual_reader)
    out = capsys.readouterr().out
    assert tokens["access_token"] == "tok-bindless"
    assert captured["grant"]["code"] == "cli-paste-1"
    assert "ssh -l" not in out.lower()
    assert "loopback listener unavailable" in out.lower()

    monkeypatch.setattr(pkce, "_stdin_supports_poll", lambda: False)
    with pytest.raises(AuthError) as excinfo:
        pkce.login("bindless-cli-notty", cfg, open_browser=False)
    assert excinfo.value.code == "oauth_callback_bind_failed"
