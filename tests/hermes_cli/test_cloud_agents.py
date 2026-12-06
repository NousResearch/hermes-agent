"""``/api/cloud/agents*``: the Webapp and Desktop's provider account list, connect to, start and
create the signed-in account's Hermes Cloud machines through this install's own Nous sign-in.

A real HTTP server stands in for Nous Portal; the routes, the token resolution and the HTTP client
are the production ones.
"""

import base64
import json
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

AGENTS = {"org": {"id": "o1", "slug": "a", "name": "A"}, "agents": [
    {"id": "ag1", "name": "work", "status": "RUNNING", "dashboardUrl": "https://work.example.test",
     "dashboardGatewayState": "active", "isSleeping": True, "health": "HEALTHY", "secretField": "never relayed"},
    {"id": "ag2", "name": "new", "status": "PROVISIONING"}]}
DETAIL = {"agent": {"id": "ag3", "name": "fresh", "status": "STARTING", "dashboardUrl": None,
                    "dashboardGatewayState": "unknown", "isSleeping": None, "health": "UNKNOWN",
                    "lastError": None, "statusChangedAt": "2026-12-05T00:00:00Z"}}


def _jwt(claims) -> str:
    def b64(d):
        return base64.urlsafe_b64encode(json.dumps(d).encode()).rstrip(b"=").decode()
    return ".".join([b64({"alg": "none"}), b64({"exp": int(time.time()) + 3600, **claims}), "sig"])


class _Portal(ThreadingHTTPServer):
    answers: dict
    multi_team = False


@pytest.fixture
def portal():
    """``server.answers[(method, path)] = (status, body, headers)``; ``seen`` records each request."""
    seen: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._answer("GET")

        def do_POST(self):
            self._answer("POST")

        def _answer(self, method):
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            seen.append({"method": method, "path": self.path, "headers": dict(self.headers), "body": raw})
            path = self.path.split("?")[0]
            server = self.server
            assert isinstance(server, _Portal)
            if (method, path) in server.answers:
                self._send(*server.answers[(method, path)])
            elif "org=" not in self.path and server.multi_team:
                self._send(409, {"error": "org_selection_required",
                                 "orgs": [{"id": "o1", "slug": "a", "name": "A"}, {"id": "o2", "name": "B"}]})
            else:
                self._send(200, AGENTS)

        def _send(self, status, body, headers=None):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = _Portal(("127.0.0.1", 0), Handler)
    server.answers = {}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, seen, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def client(tmp_path, monkeypatch, portal):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.web_routers import cloud

    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", portal[2])
    expires = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    token = _jwt({"sub": "user-1", "email": "me@example.test"})
    (home / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {"nous": {
        "portal_base_url": portal[2], "client_id": "hermes-cli", "token_type": "Bearer",
        "access_token": token, "refresh_token": "rt", "expires_at": expires, "obtained_at": expires,
        "agent_key": token, "agent_key_expires_at": expires}}}))
    app = FastAPI()
    app.include_router(cloud.router)
    return TestClient(app), token


def test_lists_the_accounts_agents_with_the_installs_own_sign_in(client, portal):
    http, token = client
    response = http.get("/api/cloud/agents")
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["org"]["slug"] == "a"
    assert body["account"] == {"userId": "user-1", "label": "me@example.test"}
    assert body["agents"] == [
        {"id": "ag1", "name": "work", "status": "RUNNING", "dashboardUrl": "https://work.example.test",
         "dashboardGatewayState": "active", "isSleeping": True, "health": "HEALTHY"},
        {"id": "ag2", "name": "new", "status": "PROVISIONING", "dashboardUrl": None,
         "dashboardGatewayState": "unknown", "isSleeping": None, "health": "UNKNOWN"}]
    assert portal[1][-1]["path"] == "/api/agents"
    assert portal[1][-1]["headers"]["Authorization"] == f"Bearer {token}"


def test_a_multi_team_account_gets_the_team_picker_then_the_chosen_teams_agents(client, portal):
    http, _token = client
    portal[0].multi_team = True
    picker = http.get("/api/cloud/agents").json()
    assert picker == {"needsOrgSelection": True, "orgs": [
        {"id": "o1", "slug": "a", "name": "A", "isPersonal": False, "role": "MEMBER"},
        {"id": "o2", "slug": None, "name": "B", "isPersonal": False, "role": "MEMBER"}]}
    assert [a["id"] for a in http.get("/api/cloud/agents?org=a").json()["agents"]] == ["ag1", "ag2"]
    assert portal[1][-1]["path"] == "/api/agents?org=a"


def test_signed_out_install_is_told_to_sign_in_not_a_server_error(client, portal, tmp_path):
    http, _token = client
    (tmp_path / "hermes" / "auth.json").unlink()
    for method, path in (("GET", "/api/cloud/agents"), ("POST", "/api/cloud/agents/ag1/token"),
                         ("GET", "/api/cloud/agents/eligibility"), ("POST", "/api/cloud/agents/ag1/start")):
        response = http.request(method, path)
        # Not 401: that status means "your dashboard session was refused" to every dashboard client.
        assert response.status_code == 409, (path, response.text)
        assert response.json()["detail"]["code"] == "portal_signin_required"
    assert "Sign in to Nous Portal" in response.json()["detail"]["message"]
    assert portal[1] == []


def test_token_exchange_sends_the_rfc8693_form_and_is_never_cached_or_logged(client, portal, caplog):
    http, token = client
    portal[0].answers[("POST", "/api/oauth/token")] = (200, {
        "access_token": "minted-agent-token", "expires_in": 300, "scope": "agent:connect",
        "issued_token_type": "urn:ietf:params:oauth:token-type:access_token"}, None)
    with caplog.at_level(logging.DEBUG):
        response = http.post("/api/cloud/agents/ag1/token")
    assert response.status_code == 200, response.text
    assert response.json() == {"access_token": "minted-agent-token", "expires_in": 300,
                               "scope": "agent:connect", "token_type": "Bearer"}
    assert response.headers["cache-control"] == "no-store"
    sent = portal[1][-1]
    assert sent["headers"]["Content-Type"] == "application/x-www-form-urlencoded"
    assert parse_qs(sent["body"]) == {
        "grant_type": ["urn:ietf:params:oauth:grant-type:token-exchange"], "client_id": ["hermes-cli"],
        "subject_token": [token], "subject_token_type": ["urn:ietf:params:oauth:token-type:access_token"],
        "audience": ["agent:ag1"]}
    assert token not in caplog.text and "minted-agent-token" not in caplog.text


def test_a_portal_without_the_hermes_cli_exchange_answers_exchange_unsupported(client, portal):
    http, token = client
    portal[0].answers[("POST", "/api/oauth/token")] = (400, {"error": "unauthorized_client"}, None)
    response = http.post("/api/cloud/agents/ag1/token")
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "exchange_unsupported"
    assert response.headers["cache-control"] == "no-store"
    assert token not in response.text


def test_a_malformed_agent_id_is_refused_before_any_portal_call(client, portal):
    http, _token = client
    for method, path in (("POST", "/api/cloud/agents/a.b/token"), ("GET", "/api/cloud/agents/ag%201"),
                         ("POST", "/api/cloud/agents/%2E%2E/start"), ("GET", f"/api/cloud/agents/{'x' * 129}")):
        response = http.request(method, path)
        assert response.status_code == 400, (path, response.text)
        assert response.json()["detail"]["code"] == "invalid_agent_id"
    assert portal[1] == []


def test_create_forwards_only_the_idempotency_key_and_echoes_the_location(client, portal):
    http, _token = client
    portal[0].answers[("POST", "/api/agents")] = (202, DETAIL, {"Location": "/api/agents/ag3"})
    refused = http.post("/api/cloud/agents", json={"name": "fresh"})
    assert refused.status_code == 400
    assert refused.json()["detail"]["code"] == "idempotency_key_required"
    assert portal[1] == []

    response = http.post("/api/cloud/agents", json={"name": "fresh", "size": "small"},
                         headers={"Idempotency-Key": "key-1", "X-Forwarded-For": "evil", "Cookie": "c=1"})
    assert response.status_code == 202, response.text
    assert response.json() == {"agent": DETAIL["agent"], "location": "/api/agents/ag3"}
    sent = next(r for r in portal[1] if r["method"] == "POST")
    assert sent["headers"]["Idempotency-Key"] == "key-1"
    assert "X-Forwarded-For" not in sent["headers"] and "Cookie" not in sent["headers"]
    assert json.loads(sent["body"]) == {"name": "fresh", "size": "small"}
    assert http.post("/api/cloud/agents", json={"name": "x", "region": "mars"},
                     headers={"Idempotency-Key": "key-2"}).status_code == 422

    # The Desktop/Webapp renderer can't set headers: the key in the body is forwarded the same way.
    assert http.post("/api/cloud/agents", json={"name": "fresh", "idempotencyKey": "key-3"}).status_code == 202
    sent = [r for r in portal[1] if r["method"] == "POST"][-1]
    assert sent["headers"]["Idempotency-Key"] == "key-3" and json.loads(sent["body"]) == {"name": "fresh"}


def test_portal_refusals_keep_their_status_code_and_balance(client, portal):
    http, _token = client
    portal[0].answers[("POST", "/api/agents")] = (402, {
        "error": "insufficient_balance", "error_description": "Top up first.", "minBalanceUsd": 5}, None)
    portal[0].answers[("POST", "/api/agents/ag1/start")] = (403, {"error": "insufficient_scope"}, None)
    created = http.post("/api/cloud/agents", json={"name": "fresh"}, headers={"Idempotency-Key": "k"})
    assert created.status_code == 402
    assert created.json()["detail"] == {"code": "insufficient_balance", "message": "Top up first.",
                                        "minBalanceUsd": 5}
    started = http.post("/api/cloud/agents/ag1/start")
    assert started.status_code == 403
    assert started.json()["detail"]["code"] == "insufficient_scope"


def test_eligibility_get_and_start_relay_the_portal_answer(client, portal):
    http, _token = client
    eligibility = {"canCreate": True, "blockedReason": None, "minBalanceUsd": None, "waitlisted": False,
                   "capacityReached": False, "options": None}
    portal[0].answers[("GET", "/api/agents/eligibility")] = (200, {"eligibility": eligibility}, None)
    portal[0].answers[("GET", "/api/agents/ag3")] = (200, DETAIL, None)
    portal[0].answers[("POST", "/api/agents/ag3/start")] = (202, DETAIL, None)
    assert http.get("/api/cloud/agents/eligibility").json() == {"eligibility": eligibility}
    assert http.get("/api/cloud/agents/ag3").json() == DETAIL
    started = http.post("/api/cloud/agents/ag3/start")
    assert (started.status_code, started.json()) == (202, DETAIL)
