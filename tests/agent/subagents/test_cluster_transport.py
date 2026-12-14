"""Saved gateway routes are pinned independently of rotating credentials."""
from __future__ import annotations

from pathlib import Path
import time

from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
import httpx
import pytest

from agent.runtime_scope import bind_state, scope_for_profile
from agent.secret_scope import reset_multiplex_context, set_multiplex_context
from agent.subagents.cluster import transport
from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_reach as reach
from hermes_cli import gateway_connections_ssh as ssh
from hermes_cli import web_server, webapp_sign_in
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.middleware import gated_auth_middleware
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from plugins.dashboard_auth.session_token import SessionTokenProvider

_JOB = "worker/jobs/" + "0123456789abcdef" * 2
_REMOTE: dict = {"kind": "remote", "label": "Work laptop", "url": "https://work.example/hermes",
                 "token": "session-canary", "headers": {"CF-Access-Client-Secret": "access-canary"}}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    assert store.store_path().parent == tmp_path.resolve()


@pytest.fixture
def saved():
    return store.save_connection(_REMOTE)[0]["id"]


def test_listing_and_pin_do_not_resolve_or_include_credentials(saved, monkeypatch):
    monkeypatch.setattr(reach, "resolve_target", lambda *a, **kw: pytest.fail("unexpected dial"))
    monkeypatch.setattr(store, "dial_snapshot", lambda *a: pytest.fail("unexpected secret read"))
    store.save_connection({"kind": "ssh", "label": "Farm", "host": "user@farm.example"})
    for label, url in [("Cleartext", "http://work.example"), ("Embedded", "https://a:b@work.example")]:
        store.save_connection(dict(_REMOTE, label=label, url=url))
    store.save_connection({"kind": "ssh", "label": "Named", "host": "node", "remoteProfile": "alpha"})
    assert transport.connections() == [{"id": saved, "name": "Work laptop"}, {"id": "farm", "name": "Farm"}]
    pin = transport.fingerprint(saved)
    store.save_connection(dict(_REMOTE, id=saved, label="Renamed", token="rotated", headers={"X-Access": "new"}))
    assert transport.fingerprint(saved) == pin
    store.remove_connection(saved)
    replacement = store.save_connection(dict(_REMOTE, label="Replacement"))[0]
    assert transport.fingerprint(replacement["id"]) != pin
    for cid in (saved, "local", "cleartext", "embedded", "named"):
        with pytest.raises(ValueError, match="^offline$"):
            transport.fingerprint(cid)


def test_named_profile_cannot_borrow_machine_registry(saved, tmp_path, monkeypatch):
    pin = transport.fingerprint(saved)
    token = set_hermes_home_override(tmp_path / "profiles" / "other")
    try:
        monkeypatch.setattr(store, "read_registry", lambda *a: pytest.fail("read machine secrets"))
        assert transport.connections() == []
        with pytest.raises(ValueError, match="^offline$"):
            transport.fingerprint(saved)
        with httpx.Client(trust_env=False) as client, pytest.raises(ValueError, match="^offline$"):
            transport.send(client, saved, pin, "POST", "exchange", b"{}", {})
    finally:
        reset_hermes_home_override(token)


def test_bound_owner_not_launch_environment_controls_machine_access(saved, tmp_path):
    pin = transport.fingerprint(saved)
    other = scope_for_profile(tmp_path / "profiles" / "other")
    with bind_state(other, secrets={}, terminal=False, home_override=False, stamp_home=False):
        assert transport.connections() == []
    token = set_multiplex_context(True)
    try:
        assert transport.connections() == []
        # The bound launch profile intentionally has unstamped secrets.
        with bind_state(scope_for_profile(tmp_path), secrets={}, terminal=False, stamp_home=False):
            assert transport.fingerprint(saved) == pin
    finally:
        reset_multiplex_context(token)


def test_repointed_pin_and_non_protocol_routes_fail_before_reach(saved, monkeypatch):
    monkeypatch.setattr(reach, "resolve_target", lambda *a, **kw: pytest.fail("resolved an untrusted route"))
    stale = transport.fingerprint(saved)
    store.save_connection(dict(_REMOTE, id=saved, url="https://other.example"))
    pin = transport.fingerprint(saved)
    assert pin != stale
    with httpx.Client(trust_env=False) as client:
        with pytest.raises(ValueError, match="^offline$"):
            transport.send(client, saved, stale, "POST", "exchange", b"{}", {})
        for method, path in [("GET", "exchange"), ("GET", "worker/capacity"), ("GET", _JOB + "/call"),
                             ("DELETE", _JOB), ("POST", "worker/jobs/abc"), ("POST", _JOB + "/stop/.."),
                             ("POST", _JOB + "?profile=other"), ("POST", "//other.example"), ("POST", "link")]:
            with pytest.raises(ValueError, match="^offline$"):
                transport.send(client, saved, pin, method, path, b"", {})


def test_worker_preserves_signed_bytes_and_only_uses_the_saved_credentials(saved):
    paths = [("GET", _JOB), ("POST", "worker/capacity"), ("POST", _JOB)]
    paths.extend(("POST", f"{_JOB}/{op}") for op in ("call", "heartbeat", "finish", "stop"))
    seen = []

    def worker(request):
        seen.append((request.method, str(request.url), request.content))
        assert request.headers[reach.SESSION_TOKEN_HEADER] == "session-canary"
        assert request.headers["CF-Access-Client-Secret"] == "access-canary"
        assert request.headers["X-Hermes-Signature"] == "signed"
        assert request.headers["host"] == "work.example"
        assert "authorization" not in request.headers and "cookie" not in request.headers
        return httpx.Response(409, headers={"X-Hermes-Signature": "reply"}, json={"status": "refused"})

    pin = transport.fingerprint(saved)
    headers = {"X-Hermes-Signature": "signed", "X-Hermes-Origin": "east", "X-Hermes-Time": "123",
               "Content-Type": "application/json"}
    with httpx.Client(transport=httpx.MockTransport(worker), trust_env=False, cookies={"unrelated": "secret"},
                      auth=("user", "password"), params={"profile": "other"}) as client:
        for method, path in paths:
            body = b' { "seq": 1 } ' if method == "POST" else b""
            reply = transport.send(client, saved, pin, method, path, body, headers)
            assert seen[-1] == (method, f"https://work.example/hermes/api/delegation/devices/{path}?profile=default", body)
            assert reply.status_code == 409 and reply.json() == {"status": "refused"}
            assert reply.headers["X-Hermes-Signature"] == "reply"
            assert reach.SESSION_TOKEN_HEADER not in reply.request.headers
            assert "CF-Access-Client-Secret" not in reply.request.headers
    assert len(seen) == len(paths)
    assert reach.SESSION_TOKEN_HEADER not in headers


def test_removed_while_resolving_never_sends_the_exchange(saved, monkeypatch):
    pin = transport.fingerprint(saved)
    resolve = reach.resolve_target

    def remove_during_dial(*args, **kwargs):
        target = resolve(*args, **kwargs)
        store.remove_connection(saved)
        return target

    monkeypatch.setattr(reach, "resolve_target", remove_during_dial)
    wire = httpx.MockTransport(lambda r: pytest.fail("sent a request after removal"))
    with httpx.Client(transport=wire, trust_env=False) as client, pytest.raises(ValueError, match="^offline$"):
        transport.send(client, saved, pin, "POST", "exchange", b"{}", {})


def test_no_redirects_or_raw_network_failures(saved):
    sent = []

    def redirect(request):
        sent.append(request.url.host)
        if len(sent) == 1:
            return httpx.Response(307, headers={"Location": "https://redirect.example/"})
        raise httpx.ReadTimeout("private network details", request=request)

    pin = transport.fingerprint(saved)
    with httpx.Client(transport=httpx.MockTransport(redirect), trust_env=False, follow_redirects=True) as client:
        with pytest.raises(ValueError, match="^offline$"):
            transport.send(client, saved, pin, "POST", "exchange", b"{}", {})
        with pytest.raises(httpx.HTTPError, match="^offline$"):
            transport.send(client, saved, pin, "POST", _JOB, b"{}", {})
    assert sent == ["work.example", "work.example"]


def test_missing_auth_or_different_resolved_target_never_dials(saved, monkeypatch):
    pin = transport.fingerprint(saved)
    wire = httpx.MockTransport(lambda r: pytest.fail("sent an unauthenticated or unpinned request"))
    with httpx.Client(transport=wire, trust_env=False) as client:
        for base, auth in [(_REMOTE["url"], {"X-Access": "extra"}),
                           ("https://new.example", {reach.SESSION_TOKEN_HEADER: "secret"})]:
            monkeypatch.setattr(reach, "resolve_target", lambda *a, **kw: (base, auth))
            with pytest.raises(ValueError, match="^offline$"):
                transport.send(client, saved, pin, "POST", "exchange", b"{}", {})


class _NativeLogin(SessionTokenProvider):
    name = "native-login"


@pytest.mark.parametrize("mode", ["token", "oauth", "ssh"])
def test_saved_credentials_pass_the_real_require_token_guard(mode, tmp_path, monkeypatch):
    app = FastAPI()
    app.state.auth_required = mode != "ssh"
    app.state.ui_surface = "webapp" if app.state.auth_required else "serve"
    app.state.webapp_home = tmp_path
    app.middleware("http")(gated_auth_middleware)

    @app.post("/api/delegation/devices/exchange")
    async def exchange(request: Request, profile: str):
        web_server._require_token(request)
        return {"profile": profile}

    if mode == "ssh":
        row = {"kind": "ssh", "label": "Machine", "host": "node"}
        tunnel = ssh.SshTarget("http://127.0.0.1:4321", "tunnel-token", 4321, 8765, 1, True, "")
        monkeypatch.setattr(ssh, "ensure_tunnel", lambda entry: tunnel)
        monkeypatch.setattr(web_server, "_SESSION_TOKEN", tunnel.token)
    else:
        row = dict(_REMOTE, url="https://work.example", authMode=mode)
    cid = store.save_connection(row)[0]["id"]
    clear_providers()
    try:
        if mode == "oauth":
            provider = _NativeLogin(token="access-token")
            register_provider(provider)
            session = provider.verify_session(access_token="access-token")
            assert session is not None
            webapp_sign_in.gave_native_app(Request({"type": "http", "app": app}), session)
            store.write_tokens(cid, {"accessToken": session.access_token, "expiresAt": time.time() + 600})
        elif mode == "token":
            register_provider(SessionTokenProvider(token=_REMOTE["token"]))

        def forward(request):
            result = server.request(request.method, str(request.url), content=request.content,
                                    headers=request.headers.raw, follow_redirects=False)
            return httpx.Response(result.status_code, content=result.content)

        with TestClient(app) as server, httpx.Client(transport=httpx.MockTransport(forward), trust_env=False) as client:
            assert server.post("/api/delegation/devices/exchange?profile=default").status_code == 401
            response = transport.send(client, cid, transport.fingerprint(cid), "POST", "exchange", b"{}", {})
            assert response.status_code == 200 and response.json() == {"profile": "default"}
    finally:
        clear_providers()
