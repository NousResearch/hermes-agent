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
        "exchange_error": None,
        "save_gate": None, "save_started": threading.Event(), "save_error": None,
    }

    def token_request(grant: dict[str, str]) -> dict[str, Any]:
        hooks["exchanges"].append((grant["code"], _home()))
        hooks["exchange_started"].set()
        gate: threading.Event | None = hooks["gate"]
        if gate is not None:
            assert gate.wait(timeout=10.0)
        if hooks["exchange_error"]:
            raise RuntimeError(hooks["exchange_error"])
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
            hooks["save_started"].set()
            save_gate: threading.Event | None = hooks["save_gate"]
            if save_gate is not None:
                assert save_gate.wait(timeout=10.0)
            if hooks["save_error"]:
                raise RuntimeError(hooks["save_error"])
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


def _submit(client, provider: str, started: dict[str, Any], code: str):
    r = client.post(f"/api/providers/oauth/{provider}/submit",
                    json={"session_id": started["session_id"], "code": _callback_url(started, code)})
    return r.status_code, r.json()


def test_on_complete_does_not_hold_sessions_lock_for_unrelated_sessions(pkce_app):
    """While session A's on_complete is blocked, /poll and DELETE on unrelated session B answer
    without waiting for it, and A keeps reporting ``pending`` until its save settles."""
    client, provider, hooks = pkce_app
    hooks["save_gate"] = threading.Event()
    a = client.post(f"/api/providers/oauth/{provider}/start").json()
    b = client.post(f"/api/providers/oauth/{provider}/start").json()
    submit_a, a_out, _ = _in_thread(lambda: _submit(client, provider, a, "code-a"))
    assert hooks["save_started"].wait(timeout=10.0)

    def unrelated_calls():
        return (_poll(client, provider, a["session_id"])["status"],
                _poll(client, provider, b["session_id"])["status"],
                client.delete(f"/api/providers/oauth/sessions/{b['session_id']}").json())

    _t, b_out, b_done = _in_thread(unrelated_calls)
    # Session A's save is still gated: these calls can only finish if the sessions lock is free.
    assert b_done.wait(timeout=10.0), "poll/cancel on B blocked behind A's on_complete"
    assert not hooks["save_gate"].is_set()
    assert b_out["value"] == ("pending", "pending", {"ok": True, "session_id": b["session_id"]})
    hooks["save_gate"].set()
    submit_a.join(timeout=10.0)
    assert a_out["value"] == (200, {"ok": True, "status": "approved", "account_email": "owner@example.com"})
    assert _poll(client, provider, a["session_id"])["status"] == "approved"


def test_cancel_before_save_skips_on_complete_and_activation(pkce_app, monkeypatch):
    """A cancel landing during the exchange (before on_complete) saves nothing, activates nothing,
    and /submit reports ``{ok: False, status: "cancelled"}``."""
    client, provider, hooks = pkce_app
    activated: list[str] = []
    monkeypatch.setattr(hermes_cli.auth, "mark_provider_active_if_unset", activated.append)
    hooks["gate"] = threading.Event()
    started = client.post(f"/api/providers/oauth/{provider}/start").json()
    submit, out, _ = _in_thread(lambda: _submit(client, provider, started, "code-cancel"))
    assert hooks["exchange_started"].wait(timeout=10.0)
    assert client.delete(f"/api/providers/oauth/sessions/{started['session_id']}").json()["ok"] is True
    hooks["gate"].set()
    submit.join(timeout=10.0)
    status_code, body = out["value"]
    assert status_code == 200
    assert body["ok"] is False and body["status"] == "cancelled" and body["message"]
    assert not hooks["save_started"].is_set()
    assert hooks["saves"] == [] and activated == []


def test_submit_contract_reports_error_and_repeat_approved(pkce_app):
    """/submit always answers ``{ok, status, ...}``: a failed save is ``ok False / error`` with the
    message; a repeat submit after approval reports the approved winner instead of a 409."""
    client, provider, hooks = pkce_app
    hooks["save_error"] = "disk full"
    failed = client.post(f"/api/providers/oauth/{provider}/start").json()
    assert _submit(client, provider, failed, "code-err") == (
        200, {"ok": False, "status": "error", "message": "disk full"})
    assert _poll(client, provider, failed["session_id"])["status"] == "error"

    hooks["save_error"] = None
    started = client.post(f"/api/providers/oauth/{provider}/start").json()
    approved = (200, {"ok": True, "status": "approved", "account_email": "owner@example.com"})
    assert _submit(client, provider, started, "code-ok") == approved
    assert _submit(client, provider, started, "code-again") == approved
    assert [code for code, _home_dir in hooks["exchanges"]] == ["code-err", "code-ok"]


_BASE_ROW_KEYS = {
    "id", "name", "flow", "cli_command", "docs_url", "disconnect_hint", "disconnect_command",
    "disconnectable", "status",
}


def test_account_card_presentation_metadata_passes_through_validated(pkce_app, request):
    """Optional ``account_card`` presentation keys reach GET /api/providers/oauth (non-http(s)
    URLs dropped); a provider that declares none gains no extra keys."""
    client, provider, _hooks = pkce_app
    rich = f"{provider}-card"
    register_provider(ProviderProfile(
        name=rich, display_name="Rich Card", auth_type="oauth_external",
        base_url="https://api.example.invalid/v1",
        account_card={
            "name": "Rich Card", "flow": "external", "split_sign_out": True,
            "subtitle": "Sub", "plan_notice": "Plan", "sign_in_label": "In", "sign_out_label": "Out",
            "sign_out_confirm": "Sure?", "disconnect_label": "Disconnect", "disconnect_confirm": "Really?",
            "connections_label": "Manage", "connections_url": "https://accounts.example.invalid/connections",
            "links": [
                {"label": "Plans", "url": "https://example.invalid/plans"},
                {"label": "Bad", "url": "javascript:alert(1)"},
                {"label": "Docs", "url": "http://example.invalid/docs"},
                {"url": "https://example.invalid/no-label"},
            ],
        },
    ))
    bad = f"{provider}-bad"
    register_provider(ProviderProfile(
        name=bad, display_name="Bad Card", auth_type="oauth_external",
        base_url="https://api.example.invalid/v1",
        account_card={"name": "Bad Card", "connections_url": "file:///etc/passwd",
                      "links": [{"label": "x", "url": "ftp://example.invalid"}], "split_sign_out": False,
                      "subtitle": "  "},
    ))
    for name in (rich, bad):
        request.addfinalizer(lambda name=name: (
            providers._REGISTRY.pop(name, None),
            hermes_cli.auth.PROVIDER_REGISTRY.pop(name, None),
            hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name),
        ))
    rows = {p["id"]: p for p in client.get("/api/providers/oauth").json()["providers"]}
    extras = {k: v for k, v in rows[rich].items() if k not in _BASE_ROW_KEYS}
    assert extras == {
        "split_sign_out": True, "subtitle": "Sub", "plan_notice": "Plan", "sign_in_label": "In",
        "sign_out_label": "Out", "sign_out_confirm": "Sure?", "disconnect_label": "Disconnect",
        "disconnect_confirm": "Really?", "connections_label": "Manage",
        "connections_url": "https://accounts.example.invalid/connections",
        "links": [{"label": "Plans", "url": "https://example.invalid/plans"},
                  {"label": "Docs", "url": "http://example.invalid/docs"}],
    }
    from hermes_cli.web_routers.oauth import _OAUTH_PROVIDER_CATALOG

    builtin_ids = {entry["id"] for entry in _OAUTH_PROVIDER_CATALOG}
    assert set(rows[bad]) == _BASE_ROW_KEYS
    assert set(rows[provider]) == _BASE_ROW_KEYS
    # A built-in card may declare how "I've signed in" completes (Qwen's `saved_model`); nothing else.
    assert all(set(row) - {"completion"} == _BASE_ROW_KEYS for pid, row in rows.items() if pid in builtin_ids)


def test_submit_losing_to_failing_loopback_callback_publishes_error(pkce_app):
    """When the loopback callback wins the exchange before a racing /submit arrives, and the
    callback's token request then fails, both /poll and the waiting /submit must receive the
    error instead of staying pending forever."""
    client, provider, hooks = pkce_app
    hooks["gate"] = threading.Event()
    hooks["exchange_error"] = "token endpoint 502"
    started = client.post(f"/api/providers/oauth/{provider}/start").json()
    sid = started["session_id"]
    urlopen(_callback_url(started, "code-loop-fail"), timeout=5).close()
    assert hooks["exchange_started"].wait(timeout=10.0)

    loser_waiting = _instrument_completion_wait(sid)
    submit, submit_out, submit_done = _in_thread(lambda: client.post(
        f"/api/providers/oauth/{provider}/submit",
        json={"session_id": sid, "code": _callback_url(started, "code-paste")},
    ))
    wait_until(lambda: loser_waiting.is_set() or submit_done.is_set(), what="racing submit waiting on callback")
    hooks["gate"].set()
    submit.join(timeout=10.0)

    assert submit_out["value"].status_code == 200
    body = submit_out["value"].json()
    assert body["ok"] is False
    assert body["status"] == "error"
    assert "token endpoint 502" in body["message"]
    polled = wait_until(lambda: (p := _poll(client, provider, sid))["status"] != "pending" and p, what="error settled")
    assert polled["status"] == "error"
    assert "token endpoint 502" in polled["error_message"]


@pytest.mark.parametrize("outcome, status", [
    ({"inherited_from_default": True, "removed_pool_entries": 1}, 400),
    ({"revoked": True, "removed_subs": [], "removed_pool_entries": 0}, 409),
])
def test_disconnect_account_refuses_results_that_removed_nothing(outcome, status):
    from fastapi import HTTPException

    from hermes_cli.web_routers import oauth_pkce

    def http_error(code: int, name: str) -> HTTPException:
        return HTTPException(code, f"{code} {name}")

    with pytest.raises(HTTPException) as exc:
        oauth_pkce.disconnect_account(lambda **_kw: dict(outcome), "p", "Example", "disconnect", None,
                                      http_error=http_error)
    assert exc.value.status_code == status
    ok = oauth_pkce.disconnect_account(lambda **_kw: {"revoked": True, "removed_subs": ["s"]}, "p", "Example",
                                       "disconnect", "s", http_error=http_error)
    assert ok["ok"] is True and ok["removed_subs"] == ["s"]


def test_api_key_account_card_metadata_status_and_route_guards(pkce_app, request, monkeypatch):
    """A Keys-tab profile with ``flow='api_key'`` passes validated metadata, reports env_var status,
    and refuses OAuth /start and DELETE."""
    client, provider, _hooks = pkce_app
    explicit_id = f"{provider}-key-explicit"
    derived_id = f"{provider}-key-derived"
    explicit_env = "FIXTURE_EXPLICIT_API_KEY"
    derived_env = "FIXTURE_DERIVED_API_KEY"

    register_provider(ProviderProfile(
        name=explicit_id,
        display_name="Explicit Key Provider",
        description="Fallback description",
        auth_type="api_key",
        env_vars=(explicit_env,),
        base_url="https://explicit.example.invalid/v1",
        account_card={
            "name": "Explicit Key Card",
            "flow": "api_key",
            "env_key": explicit_env,
            "description": "Direct key description",
            "subtitle": "Using your explicit key",
            "docs_url": "https://explicit.example.invalid/keys",
            "after": "Google-AI-Ultra",
        },
    ))
    register_provider(ProviderProfile(
        name=derived_id,
        display_name="Derived Key Provider",
        description="Derived card description",
        auth_type="api_key",
        env_vars=(derived_env,),
        base_url="https://derived.example.invalid/v1",
        account_card={
            "flow": "api_key",
            "env_key": "not valid env!",
            "after": "invalid slug with spaces!",
        },
    ))
    for name in (explicit_id, derived_id):
        request.addfinalizer(lambda name=name: (
            providers._REGISTRY.pop(name, None),
            hermes_cli.auth.PROVIDER_REGISTRY.pop(name, None),
            hermes_cli.auth_plugin_providers.PLUGIN_MIRRORED_PROVIDERS.discard(name),
        ))

    monkeypatch.setenv(explicit_env, "sk-fixture-12345")
    monkeypatch.delenv(derived_env, raising=False)

    rows = {p["id"]: p for p in client.get("/api/providers/oauth").json()["providers"]}
    exp = rows[explicit_id]
    assert exp["name"] == "Explicit Key Card"
    assert exp["flow"] == "api_key"
    assert exp["env_key"] == explicit_env
    assert exp["description"] == "Direct key description"
    assert exp["subtitle"] == "Using your explicit key"
    assert exp["after"] == "google-ai-ultra"
    assert exp["docs_url"] == "https://explicit.example.invalid/keys"
    assert exp["disconnectable"] is False
    assert exp["status"]["logged_in"] is True
    assert exp["status"]["source"] == "env_var"
    assert not exp["status"].get("inherited")

    drv = rows[derived_id]
    assert drv["flow"] == "api_key"
    assert drv["env_key"] == derived_env
    assert drv["description"] == "Derived card description"
    assert "after" not in drv
    assert drv["disconnectable"] is False
    assert drv["status"]["logged_in"] is False

    start_resp = client.post(f"/api/providers/oauth/{explicit_id}/start")
    assert start_resp.status_code == 400
    assert "API key" in start_resp.json()["detail"]
    delete_resp = client.delete(f"/api/providers/oauth/{explicit_id}")
    assert delete_resp.status_code == 400
