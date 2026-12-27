"""Per-machine Hermes Cloud disconnect suppression and reconnect contracts (HADESK-117).

Reuses the local mock Nous Portal and gateway fixtures from ``test_cloud_machines``.
"""

import json
import threading
from datetime import UTC, datetime, timedelta

import pytest

from tests.hermes_cli.test_cloud_machines import (
    INSTALL,
    TEAM_A,
    _install_login,
    _machine,
    _Portal,
    _refresh,
    _rows,
)


@pytest.fixture(name="portal")
def _portal_fixture():
    from http.server import BaseHTTPRequestHandler
    from urllib.parse import parse_qs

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
            if self.path.split("?")[0] == "/api/oauth/token":
                status, body = 200, {"access_token": f"pass-{form.get('audience', '')}-{len(server.seen)}", "expires_in": 600}
            else:
                bearer = self.headers.get("Authorization", "").removeprefix("Bearer ")
                status, body = server.listings.get(bearer, (401, {"error": "invalid_token"}))
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = _Portal(("127.0.0.1", 0), Handler)
    server.listings, server.seen, server.delay = {}, [], 0.0
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


@pytest.fixture(name="gateway")
def _gateway_fixture(tmp_path, monkeypatch, portal):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.cloud_agents import state
    from hermes_cli.web_routers import cloud

    state.reset()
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


def test_disconnecting_one_cloud_machine_suppresses_auto_discovery_and_keeps_others(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli.web_routers import gateway_connections as connections_router

    (http, home), (server, _url) = gateway, portal
    http.app.include_router(connections_router.router)
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="One"),
        _machine("m2", "https://two.example.test", name="Two"),
    ]})
    _refresh(http)
    by_machine = {r["cloudMachineId"]: r for r in _rows(home).values()}
    assert set(by_machine) == {"m1", "m2"}

    exchanges = lambda: [s for s in server.seen if s["form"].get("audience") == "agent:m1"]
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200
    assert len(exchanges()) == 1  # cached before disconnect

    removed = http.delete(f"/api/gateway-connections/{by_machine['m1']['id']}")
    assert removed.status_code == 200, removed.text
    assert set(_rows(home)) == {by_machine["m2"]["id"]}
    # Re-minting after disconnect must hit Portal again (cached pass was evicted on delete).
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200
    assert len(exchanges()) == 2

    snap = _refresh(http).json()
    assert snap["canDisconnect"] is True
    assert set(_rows(home)) == {by_machine["m2"]["id"]}
    listed = {m["id"]: m for m in snap["accounts"][0]["machines"]}
    assert listed["m1"]["connectionId"] is None and listed["m1"]["disconnected"] is True
    assert listed["m2"]["connectionId"] == by_machine["m2"]["id"] and listed["m2"]["disconnected"] is False
    assert store.read_registry().get("disconnectedCloudMachines") == [{"accountId": "user-1:o1", "machineId": "m1"}]


def test_reconnecting_a_disconnected_cloud_machine_clears_suppression_without_waking_it(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Night owl", isSleeping=True),
        _machine("m2", "https://two.example.test", name="Studio"),
    ]})
    _refresh(http)
    m1_id = next(r["id"] for r in _rows(home).values() if r["cloudMachineId"] == "m1")
    store.remove_connection(m1_id)
    assert [r["cloudMachineId"] for r in _rows(home).values()] == ["m2"]

    server.seen.clear()
    reconnected = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert reconnected.status_code == 200, reconnected.text
    listed = {m["id"]: m for m in reconnected.json()["accounts"][0]["machines"]}
    assert listed["m1"]["connectionId"] is not None and listed["m1"]["disconnected"] is False
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1", "m2"}
    assert not any(s["path"].endswith("/start") for s in server.seen)
    assert "disconnectedCloudMachines" not in store.read_registry()

    _refresh(http)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1", "m2"}


def test_signing_out_clears_disconnected_cloud_machine_suppression_for_that_account(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row_id = next(iter(_rows(home)))
    store.remove_connection(row_id)
    assert store.read_registry().get("disconnectedCloudMachines") == [{"accountId": "user-1:o1", "machineId": "m1"}]

    _install_login(home, None)
    assert http.get("/api/cloud/machines").json()["accounts"] == []
    assert "disconnectedCloudMachines" not in store.read_registry()

    _install_login(home, INSTALL)
    _refresh(http)
    assert [r["cloudMachineId"] for r in _rows(home).values()] == ["m1"]


def test_disconnecting_an_adopted_hand_saved_cloud_machine_suppresses_auto_discovery(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    saved, _ = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://one.example.test",
                                      "authMode": "oauth"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    assert _rows(home)[saved["id"]]["cloudMachineId"] == "m1"

    store.remove_connection(saved["id"])
    snap = _refresh(http).json()
    assert _rows(home) == {}
    assert snap["accounts"][0]["machines"][0]["disconnected"] is True


def test_connect_route_relists_when_cache_is_cold_and_refuses_unknown_account(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import state

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row_id = next(iter(_rows(home)))
    store.remove_connection(row_id)

    state.store.clear_listings()
    reconnected = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert reconnected.status_code == 200, reconnected.text
    assert reconnected.json()["accounts"][0]["machines"][0]["connectionId"] is not None
    assert [r["cloudMachineId"] for r in _rows(home).values()] == ["m1"]

    refused = http.post("/api/cloud/agents/m1/connect?account=other:org")
    assert refused.status_code == 404 and refused.json()["detail"]["code"] == "unknown_account"


def test_reconnect_does_not_overwrite_newer_listing_urls_for_machine_or_siblings(gateway, portal, monkeypatch):
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import sync

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://old-1.example.test", name="One"),
        _machine("m2", "https://old-2.example.test", name="Two"),
    ]})
    _refresh(http)
    m1_id = next(r["id"] for r in _rows(home).values() if r["cloudMachineId"] == "m1")
    store.remove_connection(m1_id)

    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://new-1.example.test", name="One"),
        _machine("m2", "https://new-2.example.test", name="Two"),
    ]})

    real_reconcile = sync.reconcile
    raced = False

    def racing_reconcile(listing, is_self, held, **kwargs):
        nonlocal raced
        if not raced:
            raced = True
            # Simulate a background refresh landing after reconnect read the cached entry
            # and before reconnect's reconcile acquires the registry lock.
            _refresh(http)
        return real_reconcile(listing, is_self, held, **kwargs)

    monkeypatch.setattr(sync, "reconcile", racing_reconcile)
    reconnected = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert reconnected.status_code == 200, reconnected.text
    assert raced is True

    by_machine = {r["cloudMachineId"]: r for r in _rows(home).values()}
    assert by_machine["m1"]["url"] == "https://new-1.example.test"
    assert by_machine["m2"]["url"] == "https://new-2.example.test"


def test_reconnect_preserves_suppression_when_machine_is_not_connectable_or_relist_fails(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import machines

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="One"),
    ]})
    _refresh(http)
    m1_id = next(iter(_rows(home)))
    store.remove_connection(m1_id)

    # Machine is now STARTING without a dashboard URL: reconnect must fail without dropping suppression.
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", None, name="One", status="STARTING"),
    ]})
    _refresh(http)
    refused = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert refused.status_code == 409
    assert refused.json()["detail"]["code"] == "not_connectable"
    assert store.read_registry().get("disconnectedCloudMachines") == [{"accountId": "user-1:o1", "machineId": "m1"}]
    assert http.get("/api/cloud/machines").json()["accounts"][0]["machines"][0]["disconnected"] is True

    # Cold cache + failing Portal relist must also keep suppression intact.
    from hermes_cli.cloud_agents import state

    state.store.clear_listings()
    server.listings[INSTALL] = (502, {"error": "upstream_down"})
    failed = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert failed.status_code >= 500
    assert store.read_registry().get("disconnectedCloudMachines") == [{"accountId": "user-1:o1", "machineId": "m1"}]


def test_reconnect_retries_cached_listing_error_and_returns_busy_when_overtaken(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import machines

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="One"),
    ]})
    _refresh(http)
    m1_id = next(iter(_rows(home)))
    store.remove_connection(m1_id)

    # A transient refresh failure leaves both the old machine and entry.error cached.
    server.listings[INSTALL] = (502, {"error": "upstream_down"})
    _refresh(http)
    assert machines.listing("user-1:o1").error is not None

    # Once the Portal recovers, explicit reconnect must retry the listing and succeed.
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="One"),
    ]})
    recovered = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert recovered.status_code == 200, recovered.text
    assert [r["cloudMachineId"] for r in _rows(home).values()] == ["m1"]

    # When a concurrent refresh advances landed_seq ahead of the cached entry.seq without publishing yet,
    # reconnect must return 409 busy rather than 200 with the machine still disconnected.
    from hermes_cli.cloud_agents import state

    m1_id = next(iter(_rows(home)))
    store.remove_connection(m1_id)
    state.store.claim_seq("user-1:o1", machines.listing("user-1:o1").seq + 10)
    busy = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert busy.status_code == 409
    assert busy.json()["detail"]["code"] == "busy"
    assert store.read_registry().get("disconnectedCloudMachines") == [{"accountId": "user-1:o1", "machineId": "m1"}]

    # Missing machine returns 404 agent_not_found without dropping suppression.
    state.store.clear_listings()
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    _refresh(http)
    missing = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "agent_not_found"
    assert store.read_registry().get("disconnectedCloudMachines") == [{"accountId": "user-1:o1", "machineId": "m1"}]
