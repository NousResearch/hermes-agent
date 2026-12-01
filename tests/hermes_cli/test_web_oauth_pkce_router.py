"""Dashboard PKCE sign-in (``/api/providers/oauth/{id}/start|submit|poll``): the owning profile
scopes every lookup, exchange and save, and session completion has a single owner so a losing
``/submit`` (a duplicate, or one racing the loopback callback) never overwrites the winner."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, urlencode, urlparse
from urllib.request import urlopen

import pytest

import hermes_cli.auth
import hermes_cli.auth_plugin_providers
from hermes_cli import web_server_profiles
import providers
from hermes_cli import auth_oauth_pkce_plugin as pkce
from hermes_cli.web_server_oauth import _oauth_sessions, _oauth_sessions_lock
from providers import register_provider
from providers.base import ProviderProfile
from tests.waiting import wait_until


class _SignalingEvent(threading.Event):
    """A completion event that reports when a non-owner starts waiting on it."""

    def __init__(self, entered: threading.Event):
        super().__init__()
        self._entered = entered

    def wait(self, timeout: float | None = None) -> bool:
        self._entered.set()
        return super().wait(timeout)


def _home() -> Path:
    from hermes_constants import get_hermes_home
    return Path(get_hermes_home()).resolve()


@pytest.fixture
def pkce_app(monkeypatch, tmp_path, request):
    """Register a loopback PKCE provider; return (client, provider, hooks) where ``hooks`` carries the
    token-exchange gate and records each exchange/save with the HERMES_HOME it ran in."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.web_routers import oauth as oauth_router

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes"))
    monkeypatch.setattr(oauth_router, "_require_token", lambda _req: None)
    provider_name = f"test-pkce-router-{request.node.name[:24].replace('_', '-')}"
    hooks: dict[str, Any] = {
        "exchanges": [], "saves": [], "gate": None, "exchange_started": threading.Event(),
    }

    def token_request(grant: dict[str, str]) -> dict[str, Any]:
        hooks["exchanges"].append((grant["code"], _home()))
        hooks["exchange_started"].set()
        gate: threading.Event | None = hooks["gate"]
        if gate is not None:
            assert gate.wait(timeout=10.0)
        return {"access_token": f"at-{grant['code']}", "refresh_token": "rt", "expires_in": 3600}

    def start_pkce() -> dict[str, Any]:
        cfg = pkce.OAuthPKCEConfig(
            client_id="router-cid",
            authorize_url="https://accounts.example.invalid/authorize",
            token_url="https://accounts.example.invalid/token",
            allowed_hosts=("accounts.example.invalid",),
            redirect_host="127.0.0.1",
            redirect_path="/oauth2callback",
            allow_manual_callback_paste=True,
            token_request=token_request,
        )

        def on_complete(tokens: dict[str, Any]) -> dict[str, Any]:
            hooks["saves"].append((tokens["access_token"], _home()))
            return {"account_email": "owner@example.com"}

        return {"session": pkce.start_pkce_session(provider_name, cfg), "on_complete": on_complete}

    register_provider(ProviderProfile(
        name=provider_name,
        display_name="Router PKCE",
        auth_type="oauth_external",
        base_url="https://api.example.invalid/v1",
        account_card={"name": "Router PKCE", "flow": "pkce"},
        start_pkce_login=start_pkce,
    ))
    request.addfinalizer(lambda: (
        providers._REGISTRY.pop(provider_name, None),
        hermes_cli.auth.PROVIDER_REGISTRY.pop(provider_name, None),
        hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(provider_name),
    ))
    app = FastAPI()
    app.include_router(oauth_router.router)
    return TestClient(app), provider_name, hooks


def _callback_url(started: dict[str, Any], code: str) -> str:
    q = parse_qs(urlparse(started["auth_url"]).query)
    return f"{q['redirect_uri'][0]}?{urlencode({'code': code, 'state': q['state'][0]})}"


def _poll(client, provider: str, sid: str, query: str = "") -> dict[str, Any]:
    return client.get(f"/api/providers/oauth/{provider}/poll/{sid}{query}").json()


def _in_thread(fn: Callable[[], Any]) -> tuple[threading.Thread, dict[str, Any], threading.Event]:
    out: dict[str, Any] = {}
    finished = threading.Event()

    def run() -> None:
        try:
            out["value"] = fn()
        finally:
            finished.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t, out, finished


def _instrument_completion_wait(sid: str) -> threading.Event:
    """Swap the session's completion event for one that signals when a loser starts waiting."""
    entered = threading.Event()
    with _oauth_sessions_lock:
        sess = _oauth_sessions[sid]
        if "_pkce_done" in sess:
            sess["_pkce_done"] = _SignalingEvent(entered)
    return entered


def test_profile_scoped_provider_submit_and_callback_run_in_owning_profile(pkce_app, monkeypatch, tmp_path):
    """A provider visible only in profile B: /submit?profile=B finds it and exchanges + saves in B,
    and the loopback callback exchanges in B too (not in the ambient home)."""
    client, provider, hooks = pkce_app
    profile_home = (tmp_path / "profiles" / "b").resolve()
    profile_home.mkdir(parents=True)
    monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", lambda _name: profile_home)
    real_lookup = providers.get_provider_profile

    def only_in_b(name: str):
        if name == provider and _home() != profile_home:
            return None
        return real_lookup(name)

    monkeypatch.setattr(providers, "get_provider_profile", only_in_b)

    # Manual paste: /submit?profile=b.
    started = client.post(f"/api/providers/oauth/{provider}/start?profile=b").json()
    resp = client.post(
        f"/api/providers/oauth/{provider}/submit?profile=b",
        json={"session_id": started["session_id"], "code": _callback_url(started, "code-paste")},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True, "status": "approved", "account_email": "owner@example.com"}
    assert hooks["exchanges"] == [("code-paste", profile_home)]
    assert hooks["saves"] == [("at-code-paste", profile_home)]

    # Loopback callback: the poller exchanges and saves in B.
    started = client.post(f"/api/providers/oauth/{provider}/start?profile=b").json()
    urlopen(_callback_url(started, "code-loop"), timeout=5).close()
    polled = wait_until(
        lambda: (p := _poll(client, provider, started["session_id"], "?profile=b"))["status"] != "pending" and p,
        what="loopback sign-in settled",
    )
    assert polled["status"] == "approved", polled
    assert hooks["exchanges"][-1] == ("code-loop", profile_home)
    assert hooks["saves"][-1] == ("at-code-loop", profile_home)


def test_concurrent_submits_report_the_winning_completion(pkce_app):
    """Two /submit calls for one session: the loser waits for and reports the winner's result and
    never flips the session to ``error``; tokens are saved exactly once."""
    client, provider, hooks = pkce_app
    hooks["gate"] = threading.Event()
    started = client.post(f"/api/providers/oauth/{provider}/start").json()
    sid = started["session_id"]
    body = {"session_id": sid, "code": _callback_url(started, "code-race")}

    def submit():
        r = client.post(f"/api/providers/oauth/{provider}/submit", json=body)
        return r.status_code, r.json()

    first, first_out, _ = _in_thread(submit)
    assert hooks["exchange_started"].wait(timeout=10.0)
    loser_waiting = _instrument_completion_wait(sid)
    second, second_out, second_done = _in_thread(submit)
    wait_until(lambda: loser_waiting.is_set() or second_done.is_set(), what="second submit settled or waiting")
    hooks["gate"].set()
    first.join(timeout=10.0)
    second.join(timeout=10.0)

    winner = (200, {"ok": True, "status": "approved", "account_email": "owner@example.com"})
    assert first_out["value"] == winner
    assert second_out["value"] == winner
    assert _poll(client, provider, sid)["status"] == "approved"
    assert [code for code, _home_dir in hooks["exchanges"]] == ["code-race"]
    assert [tok for tok, _home_dir in hooks["saves"]] == ["at-code-race"]


def test_submit_losing_to_loopback_callback_keeps_callback_tokens(pkce_app):
    """The loopback callback wins the exchange; a racing /submit must not mark the session ``error``
    (which made the winner discard its tokens). It reports the callback's approved result."""
    client, provider, hooks = pkce_app
    hooks["gate"] = threading.Event()
    started = client.post(f"/api/providers/oauth/{provider}/start").json()
    sid = started["session_id"]
    urlopen(_callback_url(started, "code-loop"), timeout=5).close()
    assert hooks["exchange_started"].wait(timeout=10.0)

    loser_waiting = _instrument_completion_wait(sid)
    submit, submit_out, submit_done = _in_thread(lambda: client.post(
        f"/api/providers/oauth/{provider}/submit",
        json={"session_id": sid, "code": _callback_url(started, "code-paste")},
    ).json())
    wait_until(lambda: loser_waiting.is_set() or submit_done.is_set(), what="submit settled or waiting")
    hooks["gate"].set()
    submit.join(timeout=10.0)

    polled = wait_until(
        lambda: (p := _poll(client, provider, sid))["status"] != "pending" and p, what="callback settled")
    assert polled["status"] == "approved", polled
    assert hooks["saves"] == [("at-code-loop", _home())]
    assert submit_out["value"] == {"ok": True, "status": "approved", "account_email": "owner@example.com"}
