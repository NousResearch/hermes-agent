"""Hermes Cloud machines v2: the gateway holds the Nous accounts, lists their machines, auto-saves
them into the shared gateway-connections store, and mints machine passes for relayed Cloud rows.

A real HTTP server stands in for Nous Portal; the routes, the account store, the connections store
and the relay's target resolution are the production ones, against a temp ``HERMES_HOME``.
"""

import asyncio
import dataclasses
import json
import stat
import threading
import time
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from tests.hermes_cli.test_cloud_agents import _jwt

INSTALL = _jwt({"sub": "user-1", "email": "me@example.test"})
ADDED = _jwt({"sub": "user-2", "email": "two@example.test"})
TEAM_A = {"id": "o1", "slug": "a", "name": "A"}
TEAM_B = {"id": "o2", "slug": "b", "name": "B"}


def _machine(mid, url, **extra):
    return {"id": mid, "name": extra.pop("name", mid), "status": "RUNNING", "dashboardUrl": url,
            "dashboardGatewayState": "active", "isSleeping": False, "health": "HEALTHY", **extra}


class _Portal(ThreadingHTTPServer):
    listings: dict   # bearer -> (status, body)
    device_answers: list  # token-endpoint answers for the device grant, in order
    seen: list


@pytest.fixture
def portal():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self._answer("GET")

        def do_POST(self):
            self._answer("POST")

        def _answer(self, method):
            server = self.server
            assert isinstance(server, _Portal)
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0)).decode()
            form = {k: v[0] for k, v in parse_qs(raw).items()}
            server.seen.append({"method": method, "path": self.path, "form": form,
                                "auth": self.headers.get("Authorization", "")})
            self._send(*self._route(server, method, self.path.split("?")[0], form))

        def _route(self, server, method, path, form):
            if path == "/api/oauth/device/code":
                return 200, {"device_code": f"dc-{len(server.seen)}", "user_code": "ABCD-EFGH",
                             "verification_uri": "https://portal.test/device",
                             "verification_uri_complete": "https://portal.test/device?code=ABCD-EFGH",
                             "expires_in": 600, "interval": 1}
            if path == "/api/oauth/token" and form.get("grant_type", "").endswith("device_code"):
                return server.device_answers.pop(0)
            if path == "/api/oauth/token" and form.get("grant_type") == "refresh_token":
                return 200, {"access_token": INSTALL, "refresh_token": f"rt-{len(server.seen)}", "expires_in": 1,
                             "scope": "inference:invoke"}
            if path == "/api/oauth/token":
                return 200, {"access_token": f"pass-{form['audience']}-{len(server.seen)}", "expires_in": 600}
            bearer = self.headers.get("Authorization", "").removeprefix("Bearer ")
            return server.listings.get(bearer, (401, {"error": "invalid_token"}))

        def _send(self, status, body):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = _Portal(("127.0.0.1", 0), Handler)
    server.listings, server.device_answers, server.seen = {}, [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture
def gateway(tmp_path, monkeypatch, portal):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.cloud_agents import accounts, machines, passes, signin
    from hermes_cli.web_routers import cloud

    # Process-lifetime caches of the gateway: each test is a fresh gateway.
    for cache in (machines._listings, machines._relisting, machines.no_exchange, machines.no_scope,
                  machines._followers, accounts._install_orgs, passes._passes, signin._flows):
        cache.clear()
    home = tmp_path / "hermes"
    home.mkdir()
    for name in ("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "HERMES_DASHBOARD_PUBLIC_URL", "HERMES_HOSTING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", portal[1])
    expires = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    (home / "auth.json").write_text(json.dumps({"version": 1, "active_provider": "nous", "providers": {"nous": {
        "portal_base_url": portal[1], "client_id": "hermes-cli", "token_type": "Bearer",
        "access_token": INSTALL, "refresh_token": "rt", "expires_at": expires, "obtained_at": expires,
        "agent_key": INSTALL, "agent_key_expires_at": expires}}}))
    app = FastAPI()
    app.include_router(cloud.router)
    return TestClient(app), home


def _rows(home):
    doc = json.loads((home / "gateway-connections.json").read_text())
    return {c["id"]: c for c in doc["connections"] if c["kind"] != "local"}


def _sign_in(http, server, token, refresh="rt2"):
    flow = http.post("/api/cloud/accounts/sign-in").json()
    assert flow["userCode"] == "ABCD-EFGH" and flow["verificationUriComplete"].endswith("ABCD-EFGH")
    server.device_answers.append((200, {"access_token": token, "refresh_token": refresh, "expires_in": 900}))
    return http.get(f"/api/cloud/accounts/sign-in/{flow['flowId']}").json()


def test_device_sign_in_adds_a_root_account_keyed_by_person_and_team_without_touching_the_model_login(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", "https://nine.example.test")]})
    auth_before = (home / "auth.json").read_bytes()
    flow = http.post("/api/cloud/accounts/sign-in").json()
    server.device_answers.append((400, {"error": "authorization_pending"}))
    assert http.get(f"/api/cloud/accounts/sign-in/{flow['flowId']}").json() == {"status": "pending"}
    # Inside the portal's interval: answered pending without another token request.
    polls = len(server.seen)
    assert http.get(f"/api/cloud/accounts/sign-in/{flow['flowId']}").json() == {"status": "pending"}
    assert len(server.seen) == polls

    done = _sign_in(http, server, ADDED)
    assert done["status"] == "done" and done["account"]["id"] == "user-2:o2"
    assert done["account"]["source"] == "added"
    again = _sign_in(http, server, ADDED, refresh="rt3")
    assert again["account"]["id"] == "user-2:o2"

    store = home / "cloud_accounts.json"
    saved = json.loads(store.read_text())["accounts"]
    assert list(saved) == ["user-2:o2"] and saved["user-2:o2"]["refreshToken"] == "rt3"
    assert stat.S_IMODE(store.stat().st_mode) == 0o600
    assert (home / "auth.json").read_bytes() == auth_before
    assert [r["cloudMachineId"] for r in _rows(home).values()] == ["m9"]


def test_snapshot_lists_the_install_and_added_accounts_with_their_machines(gateway, portal):
    (http, _home), (server, url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", isSleeping=True),
        _machine("m2", "https://two.example.test", status="STOPPED")]})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", "https://nine.example.test")]})
    _sign_in(http, server, ADDED)
    snap = http.get("/api/cloud/machines").json()
    assert snap["portalBaseUrl"] == url and snap["self"] == {"machineId": None}
    by_id = {a["account"]["id"]: a for a in snap["accounts"]}
    assert [a["account"]["source"] for a in snap["accounts"]] == ["install", "added"]
    assert set(by_id) == {"user-1:o1", "user-2:o2"}
    install = by_id["user-1:o1"]
    assert install["state"] == "ready" and install["account"]["org"]["name"] == "A"
    machines = {m["id"]: m for m in install["machines"]}
    assert machines["m1"]["isSleeping"] is True and machines["m1"]["asleep"] is True
    assert machines["m2"]["asleep"] is True and machines["m1"]["connectionId"]
    assert [m["id"] for m in by_id["user-2:o2"]["machines"]] == ["m9"]


def test_sync_adds_adopts_moves_reports_missing_and_ignores_a_failed_listing(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test", "authMode": "oauth"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Mine"), _machine("m2", "https://two.example.test"),
        _machine("m3", None), _machine("m4", "https://four.example.test", status="STARTING")]})
    http.post("/api/cloud/machines/refresh", json={})
    rows = {r.get("cloudMachineId"): r for r in _rows(home).values()}
    assert set(rows) == {"m1", "m2"}
    assert rows["m1"]["label"] == "Mine (A)" and rows["m1"]["autoDiscovered"] is True
    assert rows["m2"]["label"] == "Mine" and "autoDiscovered" not in rows["m2"]  # adopted
    assert rows["m2"]["cloudAccountId"] == "user-1:o1"

    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one-b.example.test")]})
    snap = http.post("/api/cloud/machines/refresh", json={"accountId": "user-1:o1"}).json()
    moved = {r.get("cloudMachineId"): r for r in _rows(home).values()}
    assert moved["m1"]["id"] == rows["m1"]["id"] and moved["m1"]["url"] == "https://one-b.example.test"
    assert "m2" in moved  # missing from a successful listing: reported, never deleted
    missing = {m["id"]: m for m in snap["accounts"][0]["machines"]}["m2"]
    assert missing["missing"] is True and missing["connectionId"] == rows["m2"]["id"]

    before = (home / "gateway-connections.json").read_bytes()
    server.listings[INSTALL] = (500, {})
    failed = http.post("/api/cloud/machines/refresh", json={}).json()["accounts"][0]
    assert failed["state"] == "error" and next(m["id"] for m in failed["machines"]) == "m1"
    assert (home / "gateway-connections.json").read_bytes() == before


def test_removing_an_added_account_drops_only_its_auto_rows_and_the_install_account_stays(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    store.save_connection({"kind": "remote", "label": "Hand", "url": "https://hand.example.test", "authMode": "oauth"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [
        _machine("m9", "https://nine.example.test"), _machine("m8", "https://hand.example.test")]})
    _sign_in(http, server, ADDED)
    assert {r.get("cloudMachineId") for r in _rows(home).values()} == {"m9", "m8"}
    http.get("/api/cloud/machines")
    refused = http.delete("/api/cloud/accounts/user-1:o1")
    assert refused.status_code == 409 and refused.json()["detail"]["code"] == "install_account"

    snap = http.delete("/api/cloud/accounts/user-2:o2").json()
    assert [a["account"]["id"] for a in snap["accounts"]] == ["user-1:o1"]
    left = list(_rows(home).values())
    assert [r["label"] for r in left] == ["Hand"] and "cloudMachineId" not in left[0]
    assert json.loads((home / "cloud_accounts.json").read_text())["accounts"] == {}


def test_this_machine_is_flagged_self_never_saved_and_its_auto_row_removed(gateway, portal, monkeypatch):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"), _machine("m2", "https://two.example.test")]})
    http.post("/api/cloud/machines/refresh", json={})
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1", "m2"}

    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    monkeypatch.setenv("HERMES_DASHBOARD_PUBLIC_URL", "https://two.example.test/")
    snap = http.post("/api/cloud/machines/refresh", json={}).json()
    assert snap["self"] == {"machineId": "m1"}
    flags = {m["id"]: (m["self"], m["connectionId"]) for m in snap["accounts"][0]["machines"]}
    assert flags == {"m1": (True, None), "m2": (True, None)}
    assert _rows(home) == {}


def test_a_created_machine_read_as_ready_is_saved_before_the_app_calls_it_ready(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    http.post("/api/cloud/machines/refresh", json={})
    assert _rows(home) == {}

    ready = _machine("m9", "https://nine.example.test")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [ready], "agent": ready})
    assert http.get("/api/cloud/agents/m9").json()["agent"]["status"] == "RUNNING"
    assert [r["cloudMachineId"] for r in _rows(home).values()] == ["m9"]


def test_relay_dials_an_auto_cloud_row_with_a_pass_from_its_accounts_listing(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    http.post("/api/cloud/machines/refresh", json={})
    row = next(iter(_rows(home).values()))
    target = asyncio.run(relay.resolve_target(row["id"]))
    exchange = [s for s in server.seen if s["form"].get("audience")]
    assert target.base_url == "https://one.example.test"
    assert [e["form"]["audience"] for e in exchange] == ["agent:m1"] and exchange[0]["form"]["subject_token"] == INSTALL
    assert target.headers["Authorization"] == f"Bearer {target.bearer}" and target.bearer.startswith("pass-agent:m1")
    assert asyncio.run(relay.resolve_target(row["id"])).bearer == target.bearer  # cached
    assert asyncio.run(relay.resolve_target(row["id"], rejected=target)).bearer != target.bearer

    asleep = _machine("m2", "https://two.example.test", isSleeping=True)
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test"), asleep]})
    http.post("/api/cloud/machines/refresh", json={})
    sleeper = next(r for r in _rows(home).values() if r["cloudMachineId"] == "m2")
    minted = len([s for s in server.seen if s["form"].get("audience")])
    # A sleeping machine is never dialled (any request would wake it), so not even a pass is minted.
    with pytest.raises(relay.Unreachable, match="sleeping"):
        asyncio.run(relay.resolve_target(sleeper["id"]))
    assert len([s for s in server.seen if s["form"].get("audience")]) == minted

    forged = {"id": "forged", "kind": "cloud", "label": "Forged", "url": "https://evil.example.test",
              "authMode": "oauth", "cloudAccountId": "user-1:o1", "cloudMachineId": "m7"}
    store.mutate_registry(lambda reg: ({**reg, "connections": [*reg["connections"], forged]}, None))
    minted = len([s for s in server.seen if s["form"].get("audience")])
    with pytest.raises(relay.Unreachable, match="not in"):
        asyncio.run(relay.resolve_target("forged"))
    assert len([s for s in server.seen if s["form"].get("audience")]) == minted


def _expire_install_login(home):
    from hermes_cli import auth

    auth._RESOLVE_TOKEN_CACHE.clear()  # the 5 s same-process memo would answer without reading the store
    doc = json.loads((home / "auth.json").read_text())
    doc["providers"]["nous"]["expires_at"] = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    (home / "auth.json").write_text(json.dumps(doc))


def _refresh_scopes(server):
    return [s["form"].get("scope") for s in server.seen if s["form"].get("grant_type") == "refresh_token"]


def test_install_login_asks_for_the_cloud_scope_except_on_a_cloud_machine_and_added_accounts_always_do(
        gateway, portal, monkeypatch):
    from hermes_cli.auth import resolve_nous_access_token
    from hermes_cli.auth_nous import nous_install_scope

    (http, home), (server, _url) = gateway, portal
    assert nous_install_scope() == "inference:invoke cloud_agents:manage"
    # An existing login gains the scope by asking on its next refresh; a Portal that answers without
    # it is stored as granted-without, and the next refresh simply asks again (no error, no re-login).
    for _ in range(2):
        _expire_install_login(home)
        assert resolve_nous_access_token() == INSTALL
        assert json.loads((home / "auth.json").read_text())["providers"]["nous"]["scope"] == "inference:invoke"
    assert _refresh_scopes(server) == ["inference:invoke cloud_agents:manage"] * 2

    for marker, value in (("HERMES_HOSTING", "nous_cloud"), ("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")):
        with monkeypatch.context() as on_cloud:
            on_cloud.setenv(marker, value)
            assert nous_install_scope() == "inference:invoke"
            _expire_install_login(home)
            assert resolve_nous_access_token() == INSTALL
            assert _refresh_scopes(server)[-1] is None  # refreshes exactly as before: no scope asked
            http.post("/api/cloud/accounts/sign-in")
            device = [s for s in server.seen if s["path"] == "/api/oauth/device/code"][-1]
            assert device["form"]["scope"] == "inference:invoke cloud_agents:manage"


def test_an_install_login_without_the_cloud_scope_shows_scope_required_until_signed_in_again(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    old = _jwt({"sub": "user-1", "org_id": "o1", "email": "me@example.test"})
    doc = json.loads((home / "auth.json").read_text())
    doc["providers"]["nous"].update(access_token=old, agent_key=old)
    (home / "auth.json").write_text(json.dumps(doc))
    server.listings[old] = (403, {"error": "insufficient_scope", "message": "cloud_agents:manage required"})
    first = http.get("/api/cloud/machines").json()["accounts"][0]
    assert first["state"] == "error" and first["errorCode"] == "cloud_scope_required"
    assert first["account"]["canConnect"] is False and first["account"]["canCreate"] is False
    lists = sum(s["path"].startswith("/api/agents") for s in server.seen)
    assert http.get("/api/cloud/machines").json()["accounts"][0]["errorCode"] == "cloud_scope_required"
    assert sum(s["path"].startswith("/api/agents") for s in server.seen) == lists  # no re-list loop

    # The Machines-page sign-in to the same person and team consents to the scope; its bearer then
    # carries the install account (shown once), and the model login in auth.json is untouched.
    fresh = _jwt({"sub": "user-1", "org_id": "o1", "email": "me@example.test", "v": 2})
    server.listings[fresh] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    assert _sign_in(http, server, fresh)["account"]["id"] == "user-1:o1"
    [entry] = http.post("/api/cloud/machines/refresh", json={}).json()["accounts"]
    assert entry["account"]["source"] == "install" and entry["state"] == "ready" and entry["errorCode"] is None
    assert entry["account"]["canConnect"] is True and entry["account"]["canCreate"] is True
    assert server.seen[-1]["auth"] == f"Bearer {fresh}"
    assert json.loads((home / "auth.json").read_text())["providers"]["nous"]["access_token"] == old


# ---- several signed-in people on one gateway; sign-out / cancel racing work in flight ----

ROW_URL = "https://nine.example.test"


@pytest.fixture
def shared(gateway):
    """The same gateway behind dashboard auth: ``X-Test-User`` names the signed-in person."""
    from hermes_cli.dashboard_auth.base import Session
    from hermes_cli.web_routers import cloud

    _http, home = gateway
    app = FastAPI()
    app.state.auth_required = True

    @app.middleware("http")
    async def signed_in(request: Request, call_next):
        user = request.headers.get("X-Test-User")
        if user:
            request.state.session = Session(user_id=user, email=f"{user}@example.test", display_name=user,
                                            org_id="", provider="nous", expires_at=0, access_token="at",
                                            refresh_token="rt")
        return await call_next(request)

    app.include_router(cloud.router)
    return TestClient(app), home


def _as(http, user):
    http.headers["X-Test-User"] = user
    return http


def _resolve_as(user, connection_id):
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import owner

    owner.bind(owner.principal_of({"user_id": user, "provider": "nous"}))
    try:
        return reach.resolve_target(connection_id)
    finally:
        owner.bind(None)


def test_an_added_account_serves_only_the_person_who_added_it(shared, portal):
    (http, home), (server, _url) = shared, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    assert _sign_in(_as(http, "alice"), server, ADDED)["account"]["id"] == "user-2:o2"
    stored = json.loads((home / "cloud_accounts.json").read_text())["accounts"]["user-2:o2"]
    assert stored["owner"] == "nous||alice"

    alice = [a["account"]["id"] for a in _as(http, "alice").get("/api/cloud/machines").json()["accounts"]]
    assert "user-2:o2" in alice
    bob = _as(http, "bob")
    assert [a["account"]["id"] for a in bob.get("/api/cloud/machines").json()["accounts"]] == ["user-1:o1"]
    for method, path in (("GET", "/api/cloud/agents?account=user-2:o2"),
                         ("GET", "/api/cloud/agents/eligibility?account=user-2:o2"),
                         ("POST", "/api/cloud/agents/m9/token?account=user-2:o2"),
                         ("POST", "/api/cloud/agents/m9/start?account=user-2:o2"),
                         ("DELETE", "/api/cloud/accounts/user-2:o2")):
        answer = bob.request(method, path, json={} if method == "POST" else None)
        assert answer.status_code == 404 and answer.json()["detail"]["code"] == "unknown_account", (method, path)
    assert "user-2:o2" in json.loads((home / "cloud_accounts.json").read_text())["accounts"]

    # The relay dials the account's rows for alice only.
    from hermes_cli import gateway_connections as store

    row = next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m9")
    with pytest.raises(store.NoSuchConnection):  # exactly what a row that does not exist answers
        _resolve_as("bob", row["id"])
    base_url, headers = _resolve_as("alice", row["id"])
    assert base_url == ROW_URL and headers["Authorization"].startswith("Bearer pass-agent:m9")

    assert _as(http, "alice").post("/api/cloud/agents/m9/token?account=user-2:o2", json={}).status_code == 200
    assert _as(http, "alice").delete("/api/cloud/accounts/user-2:o2").status_code == 200


def test_a_gateway_without_dashboard_auth_serves_every_added_account(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    _sign_in(http, server, ADDED)
    assert "owner" not in json.loads((home / "cloud_accounts.json").read_text())["accounts"]["user-2:o2"]
    ids = [a["account"]["id"] for a in http.get("/api/cloud/machines").json()["accounts"]]
    assert ids == ["user-1:o1", "user-2:o2"]
    assert http.post("/api/cloud/agents/m9/token?account=user-2:o2", json={}).status_code == 200


def test_a_listing_in_flight_when_its_account_signs_out_saves_nothing(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts, agents, machines, portal as nous
    from hermes_cli.cloud_agents.self_id import own_identity

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    _sign_in(http, server, ADDED)
    account = next(a for a in accounts.added_accounts() if a.id == "user-2:o2")
    real = nous.discover

    def answered_after_sign_out(session, org=None):
        body = real(session, org)
        agents.remove_account(account.id)  # the user signs out while the portal is answering
        return body

    monkeypatch.setattr(nous, "discover", answered_after_sign_out)
    machines.relist(account, None, own_identity())
    assert not [r for r in _rows(home).values() if r.get("cloudAccountId") == "user-2:o2"]
    assert machines.listing("user-2:o2").listed_at is None
    monkeypatch.setattr(nous, "discover", real)
    assert [a["account"]["id"] for a in http.get("/api/cloud/machines").json()["accounts"]] == ["user-1:o1"]


def test_a_sign_in_cancelled_while_its_approval_is_redeemed_stores_no_account(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import signin

    (http, home), (server, _url) = gateway, portal
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    flow = http.post("/api/cloud/accounts/sign-in").json()

    def approved_then_cancelled(pending):
        signin.cancel(pending.id)  # the user closes the dialog while the token request is in flight
        return httpx.Response(200, json={"access_token": ADDED, "refresh_token": "rt2", "expires_in": 900})

    monkeypatch.setattr(signin, "_ask", approved_then_cancelled)
    assert http.get(f"/api/cloud/accounts/sign-in/{flow['flowId']}").status_code == 404
    store = home / "cloud_accounts.json"
    assert not store.exists() or json.loads(store.read_text())["accounts"] == {}
    assert not (home / "gateway-connections.json").exists()


def test_the_relay_re_lists_an_old_listing_before_trusting_that_a_machine_is_awake(gateway, portal):
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import machines
    from hermes_cli.cloud_agents.passes import PassRefused

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    http.post("/api/cloud/machines/refresh", json={})
    row = next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m1")
    # The machine fell asleep after a listing that is now older than the snapshot's own re-list age.
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", isSleeping=True)]})
    entry = machines.listing("user-1:o1")
    machines._store("user-1:o1", dataclasses.replace(entry, listed_at=time.time() - machines.STALE_AFTER_S - 1))
    with pytest.raises(PassRefused, match="sleeping"):
        reach.resolve_target(row["id"])


def test_a_created_machine_is_followed_until_ready_and_saved_without_the_app(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts, machines
    from hermes_cli.cloud_agents.self_id import own_identity

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m7", "https://seven.example.test", status="STARTING")]})
    http.post("/api/cloud/machines/refresh", json={})
    assert not [r for r in _rows(home).values() if r.get("cloudMachineId") == "m7"]
    install = accounts.session_for(None)[0]
    lists = {"n": 0}
    real = machines.relist

    def relist(account, session, is_self):
        lists["n"] += 1
        if lists["n"] == 2:  # the machine finishes provisioning between two re-lists
            server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m7", "https://seven.example.test")]})
        return real(account, session, is_self)

    monkeypatch.setattr(machines, "relist", relist)
    machines.follow(install, "m7", own_identity(), interval_s=0.0, for_s=30.0).join(10)
    assert "user-1:o1" not in machines._followers
    assert [r["url"] for r in _rows(home).values() if r.get("cloudMachineId") == "m7"] == ["https://seven.example.test"]


def _install_login(home, token):
    """The profile's own Nous login becomes *token* (None = ``hermes auth logout nous``)."""
    auth = json.loads((home / "auth.json").read_text())
    nous = auth["providers"].pop("nous", None) or auth.pop("_signed_out")
    if token is None:
        auth["_signed_out"] = nous
    else:
        auth["providers"]["nous"] = {**nous, "access_token": token, "agent_key": token}
    (home / "auth.json").write_text(json.dumps(auth))
    from hermes_cli import auth as hermes_auth

    with hermes_auth._RESOLVE_TOKEN_CACHE_LOCK:
        hermes_auth._RESOLVE_TOKEN_CACHE.clear()


def test_an_install_account_that_changes_or_signs_out_lets_go_of_its_rows_for_the_next_one(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    store.save_connection({"kind": "remote", "label": "Hand", "url": "https://hand.example.test", "authMode": "oauth"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"), _machine("m2", "https://hand.example.test")]})
    http.post("/api/cloud/machines/refresh", json={})
    assert {r.get("cloudAccountId") for r in _rows(home).values()} == {"user-1:o1"}

    # The install login is now another person: its listing re-adopts the hand-saved row at once.
    other = _jwt({"sub": "user-3", "email": "three@example.test"})
    server.listings[other] = (200, {"org": TEAM_B, "agents": [_machine("m2", "https://hand.example.test")]})
    _install_login(home, other)
    snap = http.post("/api/cloud/machines/refresh", json={}).json()
    assert [a["account"]["id"] for a in snap["accounts"]] == ["user-3:o2"]
    rows = [(r["label"], r.get("cloudAccountId"), r.get("cloudMachineId")) for r in _rows(home).values()]
    assert rows == [("Hand", "user-3:o2", "m2")]

    _install_login(home, None)
    assert http.get("/api/cloud/machines").json()["accounts"] == []
    left = list(_rows(home).values())
    assert [r["label"] for r in left] == ["Hand"] and "cloudAccountId" not in left[0]


def test_a_refresh_never_overwrites_a_newer_sign_in_to_the_same_account(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts

    _gateway, (_server, url) = gateway, portal
    base = {"id": "user-2:o2", "userId": "user-2", "label": None, "org": TEAM_B, "portal": url}
    accounts.save_added({**base, "accessToken": "old", "refreshToken": "rt-old", "expiresAt": 0})
    entered, release = threading.Event(), threading.Event()

    def slow_refresh(record):
        entered.set()
        release.wait(5)
        return {**record, "accessToken": "from-old", "refreshToken": "rt-from-old", "expiresAt": time.time() + 900}

    monkeypatch.setattr(accounts, "_refresh", slow_refresh)
    refreshing = threading.Thread(target=accounts.added_session, args=("user-2:o2",))
    refreshing.start()
    assert entered.wait(5)
    newer = {**base, "accessToken": "new", "refreshToken": "rt-new", "expiresAt": time.time() + 900}
    signing_in = threading.Thread(target=accounts.save_added, args=(newer,))
    signing_in.start()
    signing_in.join(0.3)  # a sign-in landing while the portal answers the refresh
    release.set()
    refreshing.join(5)
    signing_in.join(5)
    assert accounts._read()["user-2:o2"]["accessToken"] == "new"

    # Another process signs in again while this one refreshes: the refresh is dropped.
    accounts._change(lambda stored: stored["user-2:o2"].update(expiresAt=0))

    def replaced_meanwhile(record):
        accounts._change(lambda stored: stored.__setitem__("user-2:o2", {
            **record, "accessToken": "newer", "refreshToken": "rt-newer", "expiresAt": time.time() + 900}))
        return {**record, "accessToken": "from-new", "refreshToken": "rt-x", "expiresAt": time.time() + 900}

    monkeypatch.setattr(accounts, "_refresh", replaced_meanwhile)
    assert accounts.added_session("user-2:o2").token == "newer"
    assert accounts._read()["user-2:o2"]["accessToken"] == "newer"


# ---- every artifact of an added account is its owner's; background work is bounded ----


@pytest.fixture
def shared_webapp(shared):
    """The shared gateway's Webapp surface: the cloud routes plus the connections list it serves."""
    from hermes_cli.web_routers import gateway_connections

    http, home = shared
    http.app.include_router(gateway_connections.router)
    return http, home


def test_another_persons_added_account_rows_are_absent_from_their_list_and_relay(shared_webapp, portal):
    from hermes_cli import webapp_relay_target as relay
    from hermes_cli.cloud_agents import owner

    (http, home), (server, _url) = shared_webapp, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    _sign_in(_as(http, "alice"), server, ADDED)
    _as(http, "alice").post("/api/cloud/machines/refresh", json={})
    row = next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m9")
    assert row["cloudOwner"] == "nous||alice"
    assert "cloudOwner" not in next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m1")

    def listed(user):
        return {c["id"] for c in _as(http, user).get("/api/gateway-connections").json()["connections"]}

    assert row["id"] in listed("alice")
    assert row["id"] not in listed("bob") and len(listed("bob")) == len(listed("alice")) - 1
    unknown = _as(http, "bob").delete("/api/gateway-connections/no-such-row")
    hidden = _as(http, "bob").delete(f"/api/gateway-connections/{row['id']}")
    assert hidden.status_code == unknown.status_code == 404
    assert hidden.json()["detail"].replace(row["id"], "X") == unknown.json()["detail"].replace("no-such-row", "X")
    assert row["id"] in _rows(home)

    for user, expected in (("bob", None), ("alice", ROW_URL)):
        owner.bind(owner.principal_of({"user_id": user, "provider": "nous"}))
        try:
            found = relay._resolve(row["id"], "")
        finally:
            owner.bind(None)
        assert (found.base_url if found else None) == expected, user


def _device_codes(server):
    return sum(s["path"] == "/api/oauth/device/code" for s in server.seen)


def test_sign_ins_are_dropped_once_settled_or_expired_and_capped_per_person(shared, portal, monkeypatch):
    from hermes_cli.cloud_agents import signin

    (http, _home), (server, _url) = shared, portal
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": []})
    alice = _as(http, "alice")
    flow = alice.post("/api/cloud/accounts/sign-in").json()["flowId"]
    server.device_answers.append((400, {"error": "access_denied"}))
    assert alice.get(f"/api/cloud/accounts/sign-in/{flow}").json() == {"status": "denied"}
    # A retried poll (the reply was lost) gets the same answer; the settled flow no longer counts.
    assert alice.get(f"/api/cloud/accounts/sign-in/{flow}").json() == {"status": "denied"}

    flows = [alice.post("/api/cloud/accounts/sign-in").json()["flowId"] for _ in range(signin.MAX_PENDING)]
    asked = _device_codes(server)
    refused = alice.post("/api/cloud/accounts/sign-in")
    assert refused.status_code == 429 and refused.json()["detail"]["code"] == "too_many_sign_ins"
    assert _device_codes(server) == asked  # refused before any portal request
    bob = _as(http, "bob")
    assert bob.get(f"/api/cloud/accounts/sign-in/{flows[0]}").status_code == 404
    bob.delete(f"/api/cloud/accounts/sign-in/{flows[0]}")
    assert bob.post("/api/cloud/accounts/sign-in").status_code == 200  # alice's cap is hers alone

    real = time.monotonic  # an hour on, every pending flow is past its deadline: the next start sweeps them
    monkeypatch.setattr(time, "monotonic", lambda: real() + 3600)
    assert _as(http, "alice").post("/api/cloud/accounts/sign-in").status_code == 200
    assert len(signin._flows) == 1


def test_creates_on_one_account_share_one_follower_that_lets_go_of_failed_machines(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts, machines
    from hermes_cli.cloud_agents.self_id import own_identity

    (http, _home), (server, _url) = gateway, portal
    starting = [_machine(m, f"https://{m}.example.test", status="STARTING") for m in ("m7", "m8")]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": starting})
    http.post("/api/cloud/machines/refresh", json={})
    install = accounts.session_for(None)[0]
    calls = {"n": 0}
    real = machines.relist

    def relist(account, session, is_self):
        calls["n"] += 1
        if calls["n"] == 2:  # both starts fail
            server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
                {**starting[0], "status": "ERROR"}, {**starting[1], "status": "FAILED"}]})
        return real(account, session, is_self)

    monkeypatch.setattr(machines, "relist", relist)
    first = machines.follow(install, "m7", own_identity(), interval_s=0.05, for_s=5.0)
    assert machines.follow(install, "m8", own_identity(), interval_s=0.05, for_s=5.0) is None
    first.join(3)
    assert not first.is_alive() and install.id not in machines._followers
    assert calls["n"] == 2  # one listing per interval for both machines, none after they failed


# ---- row ownership lives in the gateway-connections store; async results never land stale ----

BOB_ADDED = _jwt({"sub": "user-4", "email": "four@example.test"})


@pytest.fixture
def webapp(shared_webapp):
    """The shared gateway's Webapp with the reach routes too (OAuth sign-in and SSH per row)."""
    from hermes_cli.web_routers import gateway_connections_reach

    http, home = shared_webapp
    http.app.include_router(gateway_connections_reach.router)
    http.app.state.bound_port = 9119
    http.app.state.bound_host = "127.0.0.1"
    return http, home


def _alices_row(http, home, server):
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    _sign_in(_as(http, "alice"), server, ADDED)
    return next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m9")


def _listed(http, user):
    return {c["id"]: c for c in _as(http, user).get("/api/gateway-connections").json()["connections"]}


def test_a_client_cannot_stamp_or_strip_the_fields_only_the_machine_sync_writes(webapp, portal):
    (http, home), (server, _url) = webapp, portal
    row = _alices_row(http, home, server)
    forged = {"cloudOwner": "nous||alice", "cloudAccountId": "user-2:o2", "cloudMachineId": "m9",
              "autoDiscovered": True}
    made = _as(http, "bob").post("/api/gateway-connections", json={
        "kind": "remote", "label": "Bob's", "url": "https://b.example.test", "authMode": "oauth", **forged})
    assert made.status_code == 200, made.text
    bobs = _rows(home)[made.json()["connection"]["id"]]
    assert not set(forged) & set(bobs)
    assert bobs["id"] in _listed(http, "bob") and bobs["id"] in _listed(http, "alice")

    # The owner's own edit can neither drop nor re-point them: the stored row's are kept.
    edit = {**{k: row[k] for k in ("id", "kind", "label", "url", "authMode")}, "cloudOwner": "nous||bob",
            "cloudAccountId": "x", "autoDiscovered": False}
    assert _as(http, "alice").post("/api/gateway-connections", json=edit).status_code == 200
    assert {k: _rows(home)[row["id"]].get(k) for k in forged} == {k: row[k] for k in forged}


def test_a_name_edit_keeps_a_private_cloud_row_private(webapp, portal):
    (http, home), (server, _url) = webapp, portal
    row = _alices_row(http, home, server)
    renamed = _as(http, "alice").post("/api/gateway-connections", json={
        "id": row["id"], "kind": "cloud", "label": "Renamed", "url": row["url"]})
    assert renamed.status_code == 200, renamed.text
    stored = _rows(home)[row["id"]]
    assert stored["label"] == "Renamed"
    assert {k: stored.get(k) for k in ("cloudOwner", "cloudAccountId", "cloudMachineId", "autoDiscovered")} == {
        "cloudOwner": "nous||alice", "cloudAccountId": "user-2:o2", "cloudMachineId": "m9", "autoDiscovered": True}
    assert row["id"] in _listed(http, "alice") and row["id"] not in _listed(http, "bob")


def test_the_reach_routes_answer_another_persons_row_as_unknown_without_dialling_it(webapp, portal, monkeypatch):
    (http, home), (server, _url) = webapp, portal
    row = _alices_row(http, home, server)
    dialled = []
    real = httpx.HTTPTransport.handle_request

    def record(transport, request):
        dialled.append(str(request.url))
        return real(transport, request)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", record)
    bob = _as(http, "bob")
    for method, suffix in (("GET", "oauth"), ("POST", "oauth/start"), ("DELETE", "oauth"), ("GET", "ssh"),
                           ("POST", "ssh"), ("POST", "test")):
        hidden = bob.request(method, f"/api/gateway-connections/{row['id']}/{suffix}", json={} if method == "POST" else None)
        unknown = bob.request(method, f"/api/gateway-connections/no-such-row/{suffix}", json={} if method == "POST" else None)
        assert hidden.status_code == unknown.status_code == 404, (method, suffix, hidden.text)
        assert hidden.json()["detail"].replace(row["id"], "X") == unknown.json()["detail"].replace("no-such-row", "X")
    assert not [u for u in dialled if "nine.example.test" in u]
    assert _as(http, "alice").get(f"/api/gateway-connections/{row['id']}/oauth").status_code == 200


def test_two_people_whose_accounts_list_one_machine_can_each_rename_their_own_row(webapp, portal):
    (http, home), (server, _url) = webapp, portal
    row = _alices_row(http, home, server)
    server.listings[BOB_ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    _sign_in(_as(http, "bob"), server, BOB_ADDED)
    bobs = next(r for r in _rows(home).values() if r.get("cloudOwner") == "nous||bob")
    assert bobs["url"] == row["url"] and bobs["id"] != row["id"]

    for user, mine in (("alice", row), ("bob", bobs)):
        answer = _as(http, user).post("/api/gateway-connections", json={
            "id": mine["id"], "kind": "cloud", "label": f"{user}'s box", "url": mine["url"]})
        assert answer.status_code == 200, (user, answer.text)
        assert [c["label"] for c in answer.json()["registry"]["connections"] if c["kind"] == "cloud"] == [f"{user}'s box"]
    # One person's rows still refuse a second row of their own at that URL.
    again = _as(http, "bob").post("/api/gateway-connections", json={
        "kind": "remote", "label": "Copy", "url": ROW_URL, "authMode": "oauth"})
    assert again.status_code == 400 and "already exists" in again.json()["detail"]


def test_without_dashboard_auth_every_row_is_everyones_and_edits_keep_the_sync_fields(gateway, portal):
    from hermes_cli.web_routers import gateway_connections

    (http, home), (server, _url) = gateway, portal
    http.app.include_router(gateway_connections.router)
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": [_machine("m9", ROW_URL)]})
    _sign_in(http, server, ADDED)
    http.post("/api/cloud/machines/refresh", json={})
    rows = _rows(home)
    assert {r["cloudMachineId"] for r in rows.values()} == {"m1", "m9"}
    assert set(rows) <= set(_listed(http, "anyone"))
    row = next(r for r in rows.values() if r["cloudMachineId"] == "m9")
    assert http.post("/api/gateway-connections", json={
        "id": row["id"], "kind": "cloud", "label": "Nine", "url": row["url"]}).status_code == 200
    assert _rows(home)[row["id"]]["cloudAccountId"] == "user-2:o2"
    dup = http.post("/api/gateway-connections", json={"kind": "remote", "label": "Dup", "url": ROW_URL,
                                                       "authMode": "oauth"})
    assert dup.status_code == 400
    assert http.delete(f"/api/gateway-connections/{row['id']}").status_code == 200


# ---- stale async results ----


def test_an_install_listing_started_before_the_login_changed_saves_nothing(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts, machines, portal as nous
    from hermes_cli.cloud_agents.self_id import own_identity

    (http, home), (server, _url) = gateway, portal
    other = _jwt({"sub": "user-3", "email": "three@example.test"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.listings[other] = (200, {"org": TEAM_B, "agents": [_machine("m2", "https://two.example.test")]})
    install, session = accounts.session_for(None)
    real = nous.discover

    def switched_while_listing(listed_session, org=None):
        body = real(listed_session, org)
        if listed_session.token == INSTALL:  # the profile signs in as B, whose listing lands first
            _install_login(home, other)
            http.post("/api/cloud/machines/refresh", json={})
        return body

    monkeypatch.setattr(nous, "discover", switched_while_listing)
    machines.relist(install, session, own_identity())
    rows = [(r.get("cloudAccountId"), r.get("cloudMachineId")) for r in _rows(home).values()]
    assert rows == [("user-3:o2", "m2")]
    assert json.loads((home / "cloud_accounts.json").read_text())["installs"] == {str(home): "user-3:o2"}
    assert machines.listing(install.id).listed_at is None


def test_a_cancel_never_waits_on_an_account_refresh_and_the_cancelled_sign_in_stores_nothing(gateway, portal,
                                                                                         monkeypatch):
    from hermes_cli.cloud_agents import accounts, signin

    (http, home), (server, _url) = gateway, portal
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": []})
    flow = http.post("/api/cloud/accounts/sign-in").json()["flowId"]
    server.device_answers.append((200, {"access_token": ADDED, "refresh_token": "rt2", "expires_in": 900}))
    refreshing, waiting = threading.Lock(), threading.Event()

    class _HeldByRefresh:
        """The account's lock while a refresh (a Portal request) holds it: says when the save waits."""

        def __enter__(self):
            waiting.set()
            refreshing.acquire()

        def __exit__(self, *_exc):
            refreshing.release()

    real_lock_for = accounts._lock_for
    monkeypatch.setattr(accounts, "_lock_for", lambda account_id: _HeldByRefresh() if account_id == "user-2:o2"
                        else real_lock_for(account_id))
    refreshing.acquire()
    try:
        polled = {}
        poll = threading.Thread(target=lambda: polled.update(r=http.get(f"/api/cloud/accounts/sign-in/{flow}")))
        poll.start()
        assert waiting.wait(5)  # the approval is saving and waits for the account's lock
        cancelled = threading.Thread(target=lambda: signin.cancel(flow))
        cancelled.start()
        cancelled.join(2.0)
        assert not cancelled.is_alive(), "cancel blocked behind the account refresh"
    finally:
        refreshing.release()
    poll.join(5)
    assert polled["r"].status_code == 404
    store = home / "cloud_accounts.json"
    assert not store.exists() or json.loads(store.read_text())["accounts"] == {}


def test_a_retried_poll_after_a_lost_reply_gets_the_same_answer(gateway, portal):
    (http, _home), (server, _url) = gateway, portal
    server.listings[ADDED] = (200, {"org": TEAM_B, "agents": []})
    flow = http.post("/api/cloud/accounts/sign-in").json()["flowId"]
    server.device_answers.append((200, {"access_token": ADDED, "refresh_token": "rt2", "expires_in": 900}))
    first = http.get(f"/api/cloud/accounts/sign-in/{flow}").json()
    assert first["status"] == "done"
    assert http.get(f"/api/cloud/accounts/sign-in/{flow}").json() == first
