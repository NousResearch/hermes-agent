"""Hermes Cloud machines v2: the gateway holds the Nous accounts, lists their machines, auto-saves
them into the shared gateway-connections store, and mints machine passes for relayed Cloud rows.

A real HTTP server stands in for Nous Portal; the routes, the account store, the connections store
and the relay's target resolution are the production ones, against a temp ``HERMES_HOME``.
"""

import asyncio
import json
import stat
import threading
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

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
    for cache in (machines._listings, machines._relisting, machines.no_exchange, accounts._install_orgs,
                  passes._passes, signin._flows):
        cache.clear()
    home = tmp_path / "hermes"
    home.mkdir()
    for name in ("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "HERMES_DASHBOARD_PUBLIC_URL"):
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
