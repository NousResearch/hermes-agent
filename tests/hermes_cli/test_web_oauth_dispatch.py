"""Regression tests for the OAuth dispatcher in hermes_cli.web_server.

Bug history (2026-05-09): the `_OAUTH_PROVIDER_CATALOG` had two entries
flagged ``flow: "pkce"`` — anthropic and minimax-oauth — and the
dispatcher ``start_oauth_login`` hardcoded ``_start_anthropic_pkce()``
for any pkce-flagged provider. So clicking "Login" next to MiniMax in
the dashboard's Keys tab silently launched the Anthropic/Claude OAuth
flow. The Anthropic dashboard flow was later removed entirely because
Hermes must not mint subscription OAuth tokens from an unattended HTTP
endpoint; only the approved external CLI path remains.

The fix:
  1. Catalog entry for minimax-oauth changed from ``flow: "pkce"`` to
     ``flow: "device_code"`` (the actual UX is verification URI + user
     code + background poll, with PKCE as a security extension).
  2. New MiniMax branch added to ``_start_device_code_flow``.
  3. Anthropic's catalog entry changed to ``flow: "external"`` and its
     dashboard start/submit routes now reject the removed flow. Any future
     provider added without an explicit flow gets a clean error instead of
     silently launching Anthropic OAuth.

These tests pin the corrected behavior.
"""
import contextlib
import json
import time
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from hermes_cli.web_server import _SESSION_TOKEN, app
import hermes_cli.web_routers.oauth as _rt_oauth
import hermes_cli.web_server_oauth as _web_server_oauth
from hermes_cli.config_backend import ConfigBackendUnavailable

client = TestClient(app)
HEADERS = {"X-Hermes-Session-Token": _SESSION_TOKEN}


def _make_profile_home(tmp_path, monkeypatch, profile="coder"):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    profile_home = tmp_path / "profiles" / profile
    profile_home.mkdir(parents=True)
    (profile_home / "config.yaml").write_text("{}\n")  # identity marker: a bare dir is not a profile
    return profile_home


def _fake_nous_device_data():
    return {
        "device_code": "device-code",
        "user_code": "NOUS-1234",
        "verification_uri": "https://portal.nousresearch.com/device",
        "verification_uri_complete": (
            "https://portal.nousresearch.com/device?user_code=NOUS-1234"
        ),
        "expires_in": 600,
        "interval": 5,
    }


def _invoke_scope_refusal():
    request = httpx.Request("POST", "https://portal.nousresearch.com/oauth/device/code")
    response = httpx.Response(
        400,
        json={
            "error": "invalid_scope",
            "error_description": "unsupported scope inference:invoke",
        },
        request=request,
    )
    return httpx.HTTPStatusError("invalid scope", request=request, response=response)


def test_minimax_login_does_not_launch_anthropic_flow():
    """Click 'Login' on MiniMax → MUST NOT return claude.ai auth_url."""
    fake_user_code_resp = {
        "user_code": "ABCD-1234",
        "verification_uri": "https://api.minimax.io/oauth/verify",
        # `expired_in` < 1e12 so the heuristic treats it as seconds.
        "expired_in": 600,
        "interval": 2000,
        "state": "stub-state",
    }
    with patch(
        "hermes_cli.auth._minimax_request_user_code",
        return_value=fake_user_code_resp,
    ), patch(
        "hermes_cli.auth._minimax_pkce_pair",
        return_value=("verifier-stub", "challenge-stub", "stub-state"),
    ), patch(
        "hermes_cli.web_server_oauth._minimax_poller",
        return_value=None,
    ):
        resp = client.post(
            "/api/providers/oauth/minimax-oauth/start",
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    body = resp.json()

    # The bug used to return Anthropic's auth_url — make sure the response
    # references neither the auth_url field nor anything Claude-related.
    assert "auth_url" not in body
    assert "claude.ai" not in str(body).lower()

    # And the response IS the device-code shape pointing at MiniMax.
    assert body["flow"] == "device_code"
    assert "minimax" in body["verification_url"].lower()
    assert body["user_code"] == "ABCD-1234"
    assert body["expires_in"] == 600




def test_minimax_start_route_honors_poller_mock_on_owning_module(tmp_path, monkeypatch):
    """A monkeypatch on ``web_server_oauth._minimax_poller`` must intercept the
    background thread the /start route spawns.

    Regression: the router imported the poller functions at module level, so a
    test's patch on the owning module was a no-op — the REAL poller ran on the
    leaked daemon thread, hit the live MiniMax endpoint from CI, and its
    getaddrinfo call segfaulted a later test's collection (CI flake, run
    34323790818). The router must resolve pollers late, at spawn time.
    """
    import threading

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    fake_user_code_resp = {
        "user_code": "ABCD-1234",
        "verification_uri": "https://api.minimax.io/oauth/verify",
        "expired_in": 600,
        "interval": 2000,
        "state": "stub-state",
    }
    mock_ran = threading.Event()
    real_network_hit = threading.Event()

    def fake_poller(session_id):
        mock_ran.set()

    def fail_poll_token(**kwargs):
        real_network_hit.set()
        raise AssertionError("real _minimax_poller body must not run under the mock")

    with patch(
        "hermes_cli.auth._minimax_request_user_code",
        return_value=fake_user_code_resp,
    ), patch(
        "hermes_cli.auth._minimax_pkce_pair",
        return_value=("verifier-stub", "challenge-stub", "stub-state"),
    ), patch(
        "hermes_cli.auth._minimax_poll_token",
        fail_poll_token,
    ), patch(
        "hermes_cli.web_server_oauth._minimax_poller",
        fake_poller,
    ):
        resp = client.post("/api/providers/oauth/minimax-oauth/start", headers=HEADERS)
        assert resp.status_code == 200, resp.text
        assert mock_ran.wait(timeout=5), "patched poller never ran — router bypassed the seam"
        assert not real_network_hit.is_set()
    _web_server_oauth._oauth_sessions.pop(resp.json()["session_id"], None)


def _write_anthropic_pool(home, rows):
    (home / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {"anthropic": rows}}), encoding="utf-8")


def _anthropic_card():
    resp = client.get("/api/providers/oauth", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    return {p["id"]: p for p in resp.json()["providers"]}["anthropic"]


def test_anthropic_card_connected_by_pool_only_login(tmp_path, monkeypatch):
    """`hermes auth add anthropic` writes only the pool: the card must read Connected (#130480),
    even between refreshes when the stored access token has lapsed but a refresh token remains.
    A Claude Code adoption row ahead of it belongs to the claude-code card, not this one."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    _write_anthropic_pool(tmp_path, [{
        "id": "29621e", "label": "claude_code", "auth_type": "oauth", "priority": 0, "source": "claude_code",
        "access_token": "sk-ant-oat01-cc", "refresh_token": "r", "expires_at_ms": int(time.time() * 1000) + 3_600_000,
    }, {
        "id": "f80eb6", "label": "anthropic-oauth-1", "auth_type": "oauth", "priority": 1,
        "source": "manual:hermes_pkce", "access_token": "sk-ant-oat01-pool-token",
        "refresh_token": "sk-ant-ort01-refresh", "expires_at_ms": int(time.time() * 1000) - 60_000,
    }])

    card = _anthropic_card()

    assert card["status"]["logged_in"] is True
    assert card["status"]["source"] == "credential_pool"
    assert card["status"]["source_label"] == "Credential pool (anthropic-oauth-1)"
    assert card["disconnectable"] is True


def test_anthropic_card_disconnect_removes_only_its_own_sign_in(tmp_path, monkeypatch):
    """The card names one pooled sign-in, so its delete must not take the rest of the Anthropic pool
    with it: a separately added API key and a Claude Code row survive the disconnect."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    far = int(time.time() * 1000) + 3_600_000
    _write_anthropic_pool(tmp_path, [
        {"id": "o1", "label": "anthropic-oauth-1", "auth_type": "oauth", "priority": 0, "source": "manual:hermes_pkce",
         "access_token": "sk-ant-oat01-x", "refresh_token": "r", "expires_at_ms": far},
        {"id": "k1", "label": "work-api-key", "auth_type": "api_key", "priority": 1, "source": "manual",
         "access_token": "sk-ant-api03-work"},
        {"id": "c1", "label": "claude_code", "auth_type": "oauth", "priority": 2, "source": "claude_code",
         "access_token": "sk-ant-oat01-cc", "refresh_token": "r", "expires_at_ms": far},
    ])
    assert _anthropic_card()["status"]["source_label"] == "Credential pool (anthropic-oauth-1)"

    resp = client.delete("/api/providers/oauth/anthropic", headers=HEADERS)

    assert resp.status_code == 200, resp.text
    left = json.loads((tmp_path / "auth.json").read_text(encoding="utf-8"))["credential_pool"]["anthropic"]
    assert sorted(row["id"] for row in left) == ["c1", "k1"]
    assert _anthropic_card()["status"]["logged_in"] is False


def test_profile_disconnect_never_rewrites_the_default_profiles_login(tmp_path, monkeypatch):
    """A named profile reads the default profile's logins through the root fallback. Its Disconnect
    must not delete them (root owns them) and must never write a profile copy of root's rows: that
    copy left root's login in place and shadowed every later root change. The card says so instead;
    the profile's own PKCE sign-in still disconnects, touching only the profile."""
    profile_home = _make_profile_home(tmp_path, monkeypatch)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    far = int(time.time() * 1000) + 3_600_000
    (tmp_path / "auth.json").write_text(json.dumps({"version": 1, "credential_pool": {
        "anthropic": [
            {"id": "o1", "label": "anthropic-oauth-1", "auth_type": "oauth", "priority": 0,
             "source": "manual:hermes_pkce", "access_token": "sk-ant-oat01-root", "refresh_token": "r",
             "expires_at_ms": far},
            {"id": "k1", "label": "root-key", "auth_type": "api_key", "priority": 1, "source": "manual",
             "access_token": "sk-ant-api03-root"}],
        "xai-oauth": [
            {"id": "x1", "label": "xai-1", "auth_type": "oauth", "priority": 0, "source": "manual:device_code",
             "access_token": "xai-root", "refresh_token": "r", "expires_at_ms": far}]},
        "providers": {"xai-oauth": {"tokens": {"access_token": "xai-root", "refresh_token": "r"}}}}), encoding="utf-8")

    def root_pool(provider):
        return [row["id"] for row in json.loads((tmp_path / "auth.json").read_text())["credential_pool"][provider]]

    def profile_pool(provider):
        path = profile_home / "auth.json"
        return json.loads(path.read_text()).get("credential_pool", {}).get(provider) if path.exists() else None

    cards = {p["id"]: p for p in client.get("/api/providers/oauth?profile=coder", headers=HEADERS).json()["providers"]}
    for provider_id in ("anthropic", "xai-oauth"):
        assert cards[provider_id]["status"]["logged_in"] is True
        assert cards[provider_id]["disconnectable"] is False
        assert "default profile" in cards[provider_id]["disconnect_hint"]
        resp = client.delete(f"/api/providers/oauth/{provider_id}?profile=coder", headers=HEADERS)
        assert resp.status_code == 400 and "default profile" in resp.text
        assert profile_pool(provider_id) is None
    assert root_pool("anthropic") == ["o1", "k1"] and root_pool("xai-oauth") == ["x1"]

    (profile_home / ".anthropic_oauth.json").write_text(json.dumps(
        {"accessToken": "sk-ant-oat01-own", "refreshToken": "r", "expiresAt": far}), encoding="utf-8")
    resp = client.delete("/api/providers/oauth/anthropic?profile=coder", headers=HEADERS)

    assert resp.status_code == 200, resp.text
    assert not (profile_home / ".anthropic_oauth.json").exists()
    assert profile_pool("anthropic") is None
    assert root_pool("anthropic") == ["o1", "k1"]


def test_oauth_provider_status_uses_profile_query(tmp_path, monkeypatch):
    from hermes_constants import get_hermes_home

    profile_home = _make_profile_home(tmp_path, monkeypatch)
    observed_homes = []

    def fake_status():
        observed_homes.append(get_hermes_home())
        return {"logged_in": False, "source": None, "expired": True, "email": "test@gmail.com"}

    fake_catalog = ({
        "id": "fake-oauth",
        "name": "Fake OAuth",
        "flow": "pkce",
        "cli_command": "hermes auth add fake-oauth",
        "docs_url": "https://example.com",
        "status_fn": fake_status,
    },)
    monkeypatch.setattr(_web_server_oauth, "_OAUTH_PROVIDER_CATALOG", fake_catalog)

    resp = client.get("/api/providers/oauth?profile=coder", headers=HEADERS)

    assert resp.status_code == 200, resp.text
    assert observed_homes == [profile_home]
    card = next(p for p in resp.json()["providers"] if p["id"] == "fake-oauth")
    assert card["status"]["expired"] is True and card["status"]["email"] == "test@gmail.com"


def test_oauth_start_stores_profile_for_background_completion(tmp_path, monkeypatch):

    _make_profile_home(tmp_path, monkeypatch)
    fake_user_code_resp = {
        "user_code": "ABCD-1234",
        "verification_uri": "https://api.minimax.io/oauth/verify",
        "expired_in": 600,
        "interval": 2000,
        "state": "stub-state",
    }
    with patch(
        "hermes_cli.auth._minimax_request_user_code",
        return_value=fake_user_code_resp,
    ), patch(
        "hermes_cli.auth._minimax_pkce_pair",
        return_value=("verifier-stub", "challenge-stub", "stub-state"),
    ), patch(
        "hermes_cli.web_server_oauth._minimax_poller",
        return_value=None,
    ):
        resp = client.post(
            "/api/providers/oauth/minimax-oauth/start?profile=coder",
            headers=HEADERS,
        )

    assert resp.status_code == 200, resp.text
    session_id = resp.json()["session_id"]
    try:
        assert _web_server_oauth._oauth_sessions[session_id]["profile"] == "coder"
    finally:
        _web_server_oauth._oauth_sessions.pop(session_id, None)


def test_oauth_session_cannot_be_polled_or_cancelled_from_another_profile(
    tmp_path, monkeypatch
):
    """A named-profile OAuth session must reject default-profile retargeting."""

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "profiles" / "worker").mkdir(parents=True)
    (tmp_path / "profiles" / "worker" / "config.yaml").write_text("{}\n")  # identity marker
    session_id, _session = _rt_oauth._new_oauth_session(
        "xai-oauth", "device_code", profile="worker"
    )
    try:
        poll_resp = client.get(
            f"/api/providers/oauth/xai-oauth/poll/{session_id}",
            headers=HEADERS,
        )
        assert poll_resp.status_code == 400, poll_resp.text
        assert "profile" in poll_resp.text.lower()

        cancel_resp = client.delete(
            f"/api/providers/oauth/sessions/{session_id}",
            headers=HEADERS,
        )
        assert cancel_resp.status_code == 400, cancel_resp.text
        assert "profile" in cancel_resp.text.lower()
        assert session_id in _web_server_oauth._oauth_sessions

        correct_poll = client.get(
            f"/api/providers/oauth/xai-oauth/poll/{session_id}?profile=worker",
            headers=HEADERS,
        )
        assert correct_poll.status_code == 200, correct_poll.text

        correct_cancel = client.delete(
            f"/api/providers/oauth/sessions/{session_id}?profile=worker",
            headers=HEADERS,
        )
        assert correct_cancel.status_code == 200, correct_cancel.text
    finally:
        _web_server_oauth._oauth_sessions.pop(session_id, None)






@pytest.mark.parametrize(("active_provider", "config_yaml", "managed"), [
    (None, "{}", False),
    ("nous", "{}", False),
    ("openrouter", "model: {provider: openrouter, default: anthropic/claude-test}", False),
    (None, "model: {default: anthropic/claude-test}", False),
    (None, "model: {name: anthropic/claude-test}", False),
    (None, "provider: openrouter", False),
    (None, "model: {api_base: 'https://example.invalid/v1'}", False),
    (None, "{}", True),
])
def test_codex_dashboard_worker_persists_runtime_provider(tmp_path, monkeypatch, active_provider, config_yaml, managed):
    import hermes_cli.web_routers.oauth as ws
    from hermes_cli.auth import get_active_provider, mark_provider_active_if_unset
    from hermes_cli.config import ensure_hermes_home, get_config_path, load_config
    from hermes_cli.runtime_provider import resolve_runtime_provider

    access_token = "h.eyJleHAiOjk5OTk5OTk5OTl9.s"

    class _Resp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/deviceauth/usercode"):
                return _Resp(200, {
                    "device_auth_id": "device-auth-id",
                    "interval": 3,
                    "user_code": "CODEX-1234",
                })
            if url.endswith("/deviceauth/token"):
                return _Resp(200, {
                    "authorization_code": "authorization-code",
                    "code_verifier": "code-verifier",
                })
            return _Resp(200, {
                "access_token": access_token,
                "refresh_token": "codex-refresh",
            })

    def catalog(url, *, headers, timeout):
        assert headers["Authorization"] == f"Bearer {access_token}"
        return _Resp(200, {"models": [
            {"slug": "gpt-6-sol", "visibility": "hide"},
            {"slug": "gpt-5.6-sol"},
        ]})

    monkeypatch.setattr(httpx, "get", catalog)
    profile_home = _make_profile_home(tmp_path, monkeypatch, profile="coder")
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(ws.time, "sleep", lambda _: None)

    for profile in (None, "coder"):
        with ws._profile_scope(profile):
            if managed:
                ensure_hermes_home()
            get_config_path().write_text(config_yaml + "\n")
            if active_provider:
                mark_provider_active_if_unset(active_provider)

    if managed:
        monkeypatch.setenv("HERMES_MANAGED", "1")
    preserve = managed or active_provider is not None or config_yaml != "{}"
    # A -> B -> A exercises the real profile scope and detects leaked config/auth caches.
    for profile in (None, "coder", None):
        sid, _ = _rt_oauth._new_oauth_session("openai-codex", "device_code", profile=profile)
        try:
            ws._codex_full_login_worker(sid)
            assert ws._oauth_sessions[sid]["status"] == "approved"
            with ws._profile_scope(profile):
                assert get_active_provider() == (active_provider or "openai-codex")
                if preserve:
                    assert get_config_path().read_text() == config_yaml + "\n"
                else:
                    config = load_config()
                    assert config["model"]["provider"] == "openai-codex"
                    assert config["model"]["default"] == "gpt-5.6-sol"
                runtime = resolve_runtime_provider(requested="openai-codex" if preserve else None)
                assert runtime["provider"] == "openai-codex"
                assert runtime["api_key"] == access_token
                assert runtime["api_mode"] == "codex_responses"
            if profile is None and not (profile_home / "auth.json").exists():
                assert (profile_home / "config.yaml").read_text() == config_yaml + "\n"
        finally:
            ws._oauth_sessions.pop(sid, None)


@pytest.mark.parametrize("failure", [
    ValueError("config.yaml cannot be parsed"),
    ConfigBackendUnavailable("plane down"),
    None,
], ids=["unreadable-config", "backend-unavailable", "catalog-unavailable"])
def test_codex_worker_login_survives_model_setup_failure(tmp_path, monkeypatch, failure):
    """Tokens are saved before the model is initialized, so a config failure
    (including the SystemExit-based ConfigBackendUnavailable) must not turn a
    completed login into an error or leave the session pending."""
    import hermes_cli.auth as auth_mod
    import hermes_cli.web_routers.oauth as ws

    _make_profile_home(tmp_path, monkeypatch, profile="coder")
    monkeypatch.setattr(httpx, "get", lambda *_a, **_kw: httpx.Response(503))
    monkeypatch.setattr(ws, "_codex_request_user_code", lambda _httpx: {
        "device_auth_id": "device-auth-id", "interval": 3, "user_code": "CODEX-1234"})
    monkeypatch.setattr(ws, "_codex_poll_authorization", lambda _httpx, _sess, _sid: {"code": "c"})
    monkeypatch.setattr(ws, "_codex_exchange_tokens", lambda _httpx, _resp: {
        "access_token": "h.eyJleHAiOjk5OTk5OTk5OTl9.s", "refresh_token": "codex-refresh"})
    saved = []
    monkeypatch.setattr(auth_mod, "_save_codex_tokens", lambda tokens, *a, **k: saved.append(tokens))

    def _boom(*_args, **_kwargs):
        raise failure

    if failure is not None:
        monkeypatch.setattr(auth_mod, "_update_config_for_provider", _boom)

    sid, _ = _rt_oauth._new_oauth_session("openai-codex", "device_code", profile="coder")
    try:
        ws._codex_full_login_worker(sid)
        assert saved, "tokens must be saved before model initialization"
        assert ws._oauth_sessions[sid]["status"] == "approved"
        assert not ws._oauth_sessions[sid].get("error_message")
        if failure is None:
            from hermes_cli.config import read_raw_config_readonly
            with ws._profile_scope("coder"):
                model = read_raw_config_readonly()["model"]
                assert model["provider"] == "openai-codex"
                assert not model.get("default")
    finally:
        ws._oauth_sessions.pop(sid, None)


def test_codex_dashboard_worker_stops_polling_after_cancel(tmp_path, monkeypatch):
    """A real DELETE mid-poll must stop the worker before it exchanges/saves tokens.

    Regression for IA-01: cancelling only popped the session dict; the
    background worker kept polling/exchanging/saving regardless, and once
    the session was gone `_oauth_session_profile()` fell back to the
    caller's current profile scope instead of the one the login started
    in. The fix marks the dict `cancelled` before popping, and the worker
    checks that flag before every remaining step.

    Exercises the actual `DELETE /api/providers/oauth/sessions/{id}`
    endpoint (rather than mutating the session dict directly) so the
    endpoint/worker race and the real removal from `_oauth_sessions` are
    both under test.
    """
    from hermes_cli import auth as auth_mod
    from hermes_cli import web_server as ws

    class _Resp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/deviceauth/usercode"):
                return _Resp(200, {
                    "device_auth_id": "device-auth-id",
                    "interval": 3,
                    "user_code": "CODEX-1234",
                })
            raise AssertionError(
                f"worker must stop before calling {url} once cancelled"
            )

    saved = []
    _make_profile_home(tmp_path, monkeypatch, profile="coder")
    monkeypatch.setattr(httpx, "Client", _Client)
    monkeypatch.setattr(auth_mod, "_save_codex_tokens", lambda tokens, **_kw: saved.append(tokens))

    sid, _ = _rt_oauth._new_oauth_session("openai-codex", "device_code", profile="coder")

    def fake_sleep(_interval):
        # Simulate a real concurrent DELETE /api/providers/oauth/sessions/{sid}
        # firing while the worker is asleep between polls.
        resp = client.delete(
            f"/api/providers/oauth/sessions/{sid}?profile=coder",
            headers=HEADERS,
        )
        assert resp.status_code == 200, resp.text

    monkeypatch.setattr(ws.time, "sleep", fake_sleep)

    try:
        _rt_oauth._codex_full_login_worker(sid)

        assert saved == []
        assert sid not in _web_server_oauth._oauth_sessions
    finally:
        _web_server_oauth._oauth_sessions.pop(sid, None)


def test_codex_worker_final_save_is_atomic_with_cancel_delete(tmp_path, monkeypatch):
    """The final cancellation check and the token save must be one atomic
    section under `_oauth_sessions_lock`.

    Regression: checking `cancelled` and calling `_save_codex_tokens()` used
    to be two separate steps with no lock held across them, so a DELETE
    landing in that gap flipped the flag too late for the worker to see it
    and the tokens were saved anyway. This drives a real DELETE from another
    thread exactly while the worker holds the lock for its check+save, and
    asserts DELETE stays blocked for the whole critical section instead of
    slipping in between the check and the save.
    """
    import threading

    from hermes_cli import auth as auth_mod
    from hermes_cli import web_server as ws

    class _Resp:
        def __init__(self, status_code, payload):
            self.status_code = status_code
            self._payload = payload

        def json(self):
            return self._payload

    class _Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def post(self, url, **kwargs):
            if url.endswith("/deviceauth/usercode"):
                return _Resp(200, {
                    "device_auth_id": "device-auth-id",
                    "interval": 0,
                    "user_code": "CODEX-1234",
                })
            return _Resp(200, {
                "authorization_code": "auth-code",
                "code_verifier": "verifier",
            })

    class _TokenClient(_Client):
        def post(self, url, **kwargs):
            return _Resp(200, {"access_token": "at", "refresh_token": "rt"})

    clients = iter([_Client, _Client, _TokenClient])
    _make_profile_home(tmp_path, monkeypatch, profile="coder")
    monkeypatch.setattr(httpx, "Client", lambda *a, **k: next(clients)(*a, **k))

    saved = []
    delete_threads = []
    delete_started = threading.Event()
    delete_finished = threading.Event()

    def fake_save(tokens, **_kw):
        # We are inside the worker's critical section right now (holding
        # _oauth_sessions_lock). Fire a real DELETE from another thread and
        # prove it cannot complete until this section releases the lock.
        # Do NOT join the DELETE thread here: it is blocked on the very
        # lock this section holds, so joining here would deadlock.
        delete_thread = threading.Thread(target=_fire_delete, daemon=True)
        delete_threads.append(delete_thread)
        delete_thread.start()
        delete_started.wait(timeout=2)
        still_blocked = not delete_finished.wait(timeout=0.2)
        saved.append((tokens, still_blocked))

    def _fire_delete():
        delete_started.set()
        client.delete(
            f"/api/providers/oauth/sessions/{sid}?profile=coder",
            headers=HEADERS,
        )
        delete_finished.set()

    monkeypatch.setattr(auth_mod, "_save_codex_tokens", fake_save)
    monkeypatch.setattr(ws.time, "sleep", lambda *_a, **_k: None)

    # Lock order: every saver enters the profile scope (_SKILLS_PROFILE_LOCK) before
    # _oauth_sessions_lock; one saver taking them the other way round deadlocks with the rest.
    real_scope = _rt_oauth._profile_scope
    session_lock_held_at_scope = []

    @contextlib.contextmanager
    def recording_scope(profile):
        session_lock_held_at_scope.append(_web_server_oauth._oauth_sessions_lock.locked())
        with real_scope(profile) as scoped:
            yield scoped

    monkeypatch.setattr(_rt_oauth, "_profile_scope", recording_scope)

    sid, _ = _rt_oauth._new_oauth_session("openai-codex", "device_code", profile="coder")

    _rt_oauth._codex_full_login_worker(sid)
    assert session_lock_held_at_scope == [False], "profile scope entered while holding the session lock"

    # The lock is released now (worker returned), so the DELETE thread can
    # finally complete.
    delete_threads[0].join(timeout=2)

    assert len(saved) == 1
    tokens, delete_was_still_blocked_during_save = saved[0]
    assert tokens == {"access_token": "at", "refresh_token": "rt"}
    assert delete_was_still_blocked_during_save, (
        "DELETE must block until the worker's check+save critical section "
        "finishes, not slip in between the check and the save"
    )
    # DELETE arrived after the point of no return (save already committed),
    # so this is the legitimate too-late-to-cancel outcome: token saved,
    # session subsequently removed by the now-unblocked DELETE.
    assert sid not in _web_server_oauth._oauth_sessions




def test_anthropic_dashboard_oauth_is_removed_and_external():
    """Anthropic subscription OAuth is not minted by the dashboard anymore."""

    resp = client.get("/api/providers/oauth", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    providers = {p["id"]: p for p in resp.json()["providers"]}
    assert providers["anthropic"]["flow"] == "external"

    before_sessions = set(_web_server_oauth._oauth_sessions)
    start_resp = client.post(
        "/api/providers/oauth/anthropic/start",
        headers=HEADERS,
    )
    assert start_resp.status_code == 400, start_resp.text
    assert "claude.ai" not in start_resp.text

    submit_resp = client.post(
        "/api/providers/oauth/anthropic/submit",
        headers=HEADERS,
        json={"session_id": "unused", "code": "unused"},
    )
    assert submit_resp.status_code == 400, submit_resp.text
    assert set(_web_server_oauth._oauth_sessions) == before_sessions


def test_accounts_offers_every_oauth_provider_from_catalog():
    """PARITY CONTRACT: every accounts-tab provider in the unified catalog (the
    `hermes model` universe) must be offered by /api/providers/oauth. This keeps
    the desktop Accounts tab in lockstep with the CLI picker — no provider the
    CLI can sign into may be missing from the GUI.
    """
    from hermes_cli.provider_catalog import provider_catalog

    resp = client.get("/api/providers/oauth", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    offered = {p["id"] for p in resp.json()["providers"]}
    for d in provider_catalog():
        if d.tab == "accounts":
            assert d.slug in offered, (
                f"{d.slug} is an accounts-tab provider in `hermes model` but is "
                f"missing from the desktop Accounts tab (/api/providers/oauth)"
            )






def test_external_oauth_disconnect_rejected_before_auth_mutation(monkeypatch):
    """DELETE must not pretend to remove credentials owned by another CLI."""
    from hermes_cli import auth as auth_mod

    def fail_clear_provider_auth(provider_id=None):
        raise AssertionError("external providers must not reach clear_provider_auth")

    monkeypatch.setattr(auth_mod, "clear_provider_auth", fail_clear_provider_auth)

    resp = client.delete("/api/providers/oauth/qwen-oauth", headers=HEADERS)
    assert resp.status_code == 400, resp.text


def test_env_sourced_oauth_status_is_not_disconnectable(monkeypatch):
    """An env/.env-backed Anthropic API key is removed from Keys, not OAuth Accounts."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-anthropic-key")

    resp = client.get("/api/providers/oauth", headers=HEADERS)
    assert resp.status_code == 200, resp.text
    providers = {p["id"]: p for p in resp.json()["providers"]}

    assert providers["anthropic"]["status"]["source"] == "env_var"
    assert providers["anthropic"]["disconnectable"] is False

    delete_resp = client.delete("/api/providers/oauth/anthropic", headers=HEADERS)
    assert delete_resp.status_code == 400, delete_resp.text


def test_xai_dashboard_poller_seeds_single_entry_and_clears_suppression(tmp_path, monkeypatch):
    """The dashboard device-code poller must leave exactly ONE pool entry — the
    singleton-seeded ``device_code`` source — and must NOT create a parallel
    ``manual:dashboard_*`` entry.

    Dedupe: a parallel dashboard entry would share the singleton's single-use
    refresh token, and two entries racing the same rotation ->
    ``refresh_token_reused`` (on main, the dashboard login inserted exactly
    such a duplicate alongside the singleton seed). The poller writes the
    singleton only; the seed is the single source of truth.

    Suppression: an interactive dashboard login must also clear any
    ``device_code`` suppression left by a prior ``hermes auth remove
    xai-oauth``.
    """
    from hermes_cli import auth as auth_mod
    from agent.credential_pool import load_pool

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_XAI_BASE_URL", raising=False)
    monkeypatch.delenv("XAI_BASE_URL", raising=False)

    # Existing chat provider must not be overwritten by dashboard OAuth.
    auth_path = tmp_path / "auth.json"
    auth_path.write_text(
        json.dumps(
            {
                "version": 1,
                "active_provider": "openrouter",
                "providers": {},
            }
        ),
        encoding="utf-8",
    )

    # Prior `hermes auth remove xai-oauth` left the source suppressed.
    auth_mod.suppress_credential_source("xai-oauth", "device_code")
    assert auth_mod.is_source_suppressed("xai-oauth", "device_code") is True

    monkeypatch.setattr(
        auth_mod,
        "_xai_oauth_discovery",
        lambda *a, **k: {"token_endpoint": "https://auth.x.ai/token"},
    )
    monkeypatch.setattr(
        auth_mod,
        "_xai_oauth_poll_device_token",
        lambda client, **kwargs: {
            "access_token": "xai-dashboard-access",
            "refresh_token": "rt-dashboard",
            "id_token": "",
            "expires_in": 3600,
            "token_type": "Bearer",
        },
    )

    session_id = "xai-dashboard-dedupe-test"
    _web_server_oauth._oauth_sessions[session_id] = {
        "session_id": session_id,
        "provider": "xai-oauth",
        "flow": "device_code",
        "created_at": time.time(),
        "status": "pending",
        "error_message": None,
        "device_code": "device-code",
        "interval": 5,
        "expires_at": time.time() + 600,
    }
    try:
        _web_server_oauth._xai_device_poller(session_id)
        assert _web_server_oauth._oauth_sessions[session_id]["status"] == "approved"
    finally:
        _web_server_oauth._oauth_sessions.pop(session_id, None)

    # The interactive dashboard login cleared the suppression marker.
    assert auth_mod.is_source_suppressed("xai-oauth", "device_code") is False

    after = json.loads(auth_path.read_text(encoding="utf-8"))
    assert after["active_provider"] == "openrouter"
    assert after["providers"]["xai-oauth"]["tokens"]["access_token"] == "xai-dashboard-access"

    # The credential pool has exactly one entry, seeded from the
    # singleton as ``device_code`` — no parallel ``manual:dashboard_*``
    # duplicate sharing the single-use refresh token.
    entries = load_pool("xai-oauth").entries()
    assert len(entries) == 1
    assert entries[0].source == "device_code"
    assert entries[0].refresh_token == "rt-dashboard"
    assert not any(
        getattr(e, "source", "").startswith("manual:dashboard") for e in entries
    )






def test_status_falls_through_to_generic_dispatcher_for_catalog_only_provider():
    """Accounts-tab providers with no hardcoded branch reflect REAL status.

    Providers appended to the Accounts tab from the unified provider_catalog()
    carry status_fn=None and may have no explicit branch in
    _resolve_provider_status. Before the fallthrough they rendered permanently
    logged-out; now they dispatch to hermes_cli.auth.get_auth_status (the
    canonical slug dispatcher) so membership AND status both auto-extend.
    """

    fake_status = {
        "logged_in": True,
        "provider": "some-future-oauth",
        "name": "Future OAuth Provider",
        "access_token": "sk-future-secret-token-xyz",
        "expires_at": "2026-12-01T00:00:00Z",
        "has_refresh_token": True,
    }
    with patch("hermes_cli.auth.get_auth_status", return_value=fake_status):
        out = _rt_oauth._resolve_provider_status("some-future-oauth", None)

    assert out["logged_in"] is True
    assert out["source"] == "some-future-oauth"
    assert out["source_label"] == "Future OAuth Provider"
    # Token is previewed, never returned whole.
    assert out["token_preview"] and "sk-future-secret-token-xyz" not in out["token_preview"]
    assert out["expires_at"] == "2026-12-01T00:00:00Z"
    assert out["has_refresh_token"] is True


def test_qwen_status_card_carries_the_getter_expiry_token_and_auth_file():
    """The Qwen card reads the keys get_qwen_auth_status actually returns."""
    from datetime import datetime

    expires_at_ms = 1_790_541_000_123
    qwen_status = {
        "logged_in": True, "auth_file": "/home/u/.qwen/oauth_creds.json", "source": "qwen-cli",
        "api_key": "qwen-access-token-secret-xyz", "expires_at_ms": expires_at_ms,
    }
    with patch("hermes_cli.auth.get_qwen_auth_status", return_value=qwen_status):
        out = _rt_oauth._resolve_provider_status("qwen-oauth", None)

    assert out["logged_in"] is True
    # Same wire shape as the other cards: an ISO string with an offset, same instant.
    assert isinstance(out["expires_at"], str)
    expires_at = datetime.fromisoformat(out["expires_at"])
    assert expires_at.tzinfo is not None
    assert round(expires_at.timestamp() * 1000) == expires_at_ms
    assert out["source_label"] == "/home/u/.qwen/oauth_creds.json"
    assert out["token_preview"] and "qwen-access-token-secret-xyz" not in out["token_preview"]






@pytest.mark.parametrize("provider", ["xai-oauth", "minimax-oauth"])
@pytest.mark.parametrize("event", ["cancel", "expire"])
def test_dashboard_poller_saves_only_into_the_profile_the_login_started_in(tmp_path, monkeypatch, provider, event):
    """A login started with ``?profile=coder`` saves into coder or nowhere. The pollers looked the
    profile up by session id AFTER the provider answered; a cancel (DELETE) or the 15-minute sweep
    had removed the registry entry by then, so the tokens landed in the dashboard's launch profile
    (the Codex path was fixed the same way as IA-01). A cancelled login saves nothing."""
    from hermes_cli import auth as auth_mod
    from hermes_constants import get_hermes_home

    coder_home = _make_profile_home(tmp_path, monkeypatch, profile="coder")
    saved_into = []
    sid, sess = _rt_oauth._new_oauth_session(provider, "device_code", profile="coder")

    def provider_answers(*_a, **_k):
        if event == "cancel":
            resp = client.delete(f"/api/providers/oauth/sessions/{sid}?profile=coder", headers=HEADERS)
            assert resp.status_code == 200, resp.text
        else:
            _web_server_oauth._oauth_sessions.pop(sid, None)
        return {"access_token": "at", "refresh_token": "rt", "id_token": "", "expires_in": 3600,
                "expired_in": 3600, "token_type": "Bearer"}

    record = lambda *_a, **_k: saved_into.append(str(get_hermes_home()))
    if provider == "xai-oauth":
        sess.update(device_code="dc", expires_at=time.time() + 600, interval=1)
        monkeypatch.setattr(auth_mod, "_xai_oauth_discovery", lambda *a, **k: {"token_endpoint": "https://x.test/t"})
        monkeypatch.setattr(auth_mod, "_xai_oauth_poll_device_token", provider_answers)
        monkeypatch.setattr(auth_mod, "_save_xai_oauth_tokens", record)
        monkeypatch.setattr(auth_mod, "mark_provider_active_if_unset", lambda *a, **k: None)
        monkeypatch.setattr(auth_mod, "unsuppress_credential_source", lambda *a, **k: None)
        poller = _web_server_oauth._xai_device_poller
    else:
        sess.update(portal_base_url="https://m.test", client_id="cid", user_code="uc", code_verifier="cv",
                    expired_in_raw=600, interval_ms=1000)
        monkeypatch.setattr(auth_mod, "_minimax_poll_token", provider_answers)
        monkeypatch.setattr(auth_mod, "_minimax_save_auth_state", record)
        poller = _web_server_oauth._minimax_poller
    try:
        poller(sid)
    finally:
        _web_server_oauth._oauth_sessions.pop(sid, None)

    assert saved_into == ([] if event == "cancel" else [str(coder_home)])


def _oauth_cards(profile=None):
    response = client.get("/api/providers/oauth", params={"profile": profile} if profile else {}, headers=HEADERS)
    assert response.status_code == 200
    return {card["id"]: card for card in response.json()["providers"]}


@pytest.mark.parametrize("profile", [None, "coder"])
def test_unreadable_login_is_reported_as_a_failed_check_not_a_sign_out(tmp_path, monkeypatch, profile):
    """#172611: the saved login may be fine, so only a status that was read says signed out. The
    store really can't be read here: every card, and its command, goes through that failure."""
    home = _make_profile_home(tmp_path, monkeypatch, "coder") if profile else tmp_path
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    readable = _oauth_cards(profile)
    assert readable["openai-codex"]["status"]["logged_in"] is False
    assert not any("check_failed" in card["status"] for card in readable.values())

    (home / "auth.json").mkdir()  # exists, but reading it is an OSError on every OS, root included
    cards = _oauth_cards(profile)
    assert cards.keys() == readable.keys()
    status = cards["openai-codex"]["status"]
    assert status["check_failed"] is True and status["error"]
    assert status["logged_in"] is False  # what an app that predates check_failed reads
    assert cards["openai-codex"]["cli_command"] == "hermes auth add openai-codex"

    (home / "auth.json").rmdir()
    assert _oauth_cards(profile) == readable


def test_sign_in_command_names_the_profile_whose_login_it_renews(tmp_path, monkeypatch):
    """#177252: the expired agent is named only when the dead login is its own. One it inherits is
    renewed on the default profile, or the agent would get a second grant shadowing root's."""
    coder_home = _make_profile_home(tmp_path, monkeypatch, "coder")
    dead = json.dumps({"version": 1, "credential_pool": {"anthropic": [
        {"id": "a", "auth_type": "oauth", "source": "manual:hermes_pkce", "last_status": "dead"}]}})

    (tmp_path / "auth.json").write_text(dead)
    assert _oauth_cards("coder")["anthropic"]["cli_command"] == "hermes auth add anthropic"
    (tmp_path / "active_profile").write_text("coder")  # a bare ``hermes`` would now sign in coder
    assert _oauth_cards("coder")["anthropic"]["cli_command"] == "hermes -p default auth add anthropic"

    (tmp_path / "auth.json").unlink()
    (coder_home / "auth.json").write_text(dead)
    assert _oauth_cards("coder")["anthropic"]["cli_command"] == "hermes -p coder auth add anthropic"
    assert _oauth_cards("coder")["qwen-oauth"]["cli_command"].count("-p coder") == 1
