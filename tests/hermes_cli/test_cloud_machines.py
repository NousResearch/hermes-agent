"""Hermes Cloud machines: the gateway lists the machines of this install's own Nous login, auto-saves
them into the shared gateway-connections store, and mints machine passes for relayed Cloud rows.

A real HTTP server stands in for Nous Portal; the routes, the install login, the connections store
and the relay's target resolution are the production ones, against a temp ``HERMES_HOME``.
"""

import asyncio
import dataclasses
import json
import threading
import time
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs

import pytest

from tests.hermes_cli.test_cloud_agents import _jwt

INSTALL = _jwt({"sub": "user-1", "email": "me@example.test"})
TEAM_A = {"id": "o1", "slug": "a", "name": "A"}
TEAM_B = {"id": "o2", "slug": "b", "name": "B"}


def _machine(mid, url, **extra):
    return {"id": mid, "name": extra.pop("name", mid), "status": "RUNNING", "dashboardUrl": url,
            "dashboardGatewayState": "active", "isSleeping": False, "health": "HEALTHY", **extra}


class _Portal(ThreadingHTTPServer):
    listings: dict   # bearer -> (status, body)
    seen: list
    delay: float     # seconds each listing (and machine-pass exchange) takes
    exchange_refusal: tuple | None  # (status, body, headers) the machine-pass exchange answers instead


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
            if path == "/relay/provision":
                return 503, {"error": "relay unavailable"}  # discovery must work independently
            if path == "/api/oauth/token" and form.get("grant_type") == "refresh_token":
                return 200, {"access_token": INSTALL, "refresh_token": f"rt-{len(server.seen)}", "expires_in": 1,
                             "scope": "inference:invoke"}
            if path == "/api/oauth/token" and server.exchange_refusal is not None:
                return server.exchange_refusal
            if path == "/api/oauth/token":
                time.sleep(server.delay)  # health: allow HX013 -- a slow exchange IS the case: mints overlap it
                return 200, {"access_token": f"pass-{form['audience']}-{len(server.seen)}", "expires_in": 600}
            bearer = self.headers.get("Authorization", "").removeprefix("Bearer ")
            time.sleep(server.delay)  # health: allow HX013 -- a listing that takes time IS the case: refreshes overlap it
            return server.listings.get(bearer, (401, {"error": "invalid_token"}))

        def _send(self, status, body, headers=None):
            data = json.dumps(body).encode()
            self.send_response(status)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = _Portal(("127.0.0.1", 0), Handler)
    server.listings, server.seen, server.delay, server.exchange_refusal = {}, [], 0.0, None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def install_auth(portal_url):
    expires = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    return {"version": 1, "active_provider": "nous", "providers": {"nous": {
        "portal_base_url": portal_url, "client_id": "hermes-cli", "token_type": "Bearer",
        "access_token": INSTALL, "refresh_token": "rt", "expires_at": expires, "obtained_at": expires,
        "agent_key": INSTALL, "agent_key_expires_at": expires}}}


@pytest.fixture
def gateway(tmp_path, monkeypatch, portal):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.cloud_agents import state
    from hermes_cli.web_routers import cloud, gateway_connections

    # Process-lifetime store of the gateway: each test is a fresh gateway.
    state.reset()
    home = tmp_path / "hermes"
    home.mkdir()
    for name in ("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "HERMES_DASHBOARD_PUBLIC_URL", "HERMES_HOSTING"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_SHARED_AUTH_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("HERMES_PORTAL_BASE_URL", portal[1])
    (home / "auth.json").write_text(json.dumps(install_auth(portal[1])))
    app = FastAPI()
    app.include_router(cloud.router)
    app.include_router(gateway_connections.router)
    return TestClient(app), home


def _refresh(http, query="", body=None):
    return http.post(f"/api/cloud/machines/refresh{query}", json=body or {})


def _listings(server):
    return [s for s in server.seen if s["method"] == "GET" and s["path"].startswith("/api/agents")]


def _rows(home):
    doc = json.loads((home / "gateway-connections.json").read_text())
    return {c["id"]: c for c in doc["connections"] if c["kind"] != "local"}


def test_snapshot_lists_the_install_accounts_machines(gateway, portal):
    (http, _home), (server, url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", isSleeping=True),
        _machine("m2", "https://two.example.test", status="STOPPED")]})
    snap = http.get("/api/cloud/machines").json()
    assert snap["portalBaseUrl"] == url and snap["self"] == {"machineId": None}
    [install] = snap["accounts"]
    assert install["account"]["id"] == "user-1:o1" and install["account"]["source"] == "install"
    assert install["state"] == "ready" and install["account"]["org"]["name"] == "A"
    machines = {m["id"]: m for m in install["machines"]}
    assert machines["m1"]["isSleeping"] is True and machines["m1"]["asleep"] is True
    assert machines["m2"]["asleep"] is True and machines["m1"]["connectionId"]


def test_sync_adds_adopts_moves_reports_missing_and_ignores_a_failed_listing(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test", "authMode": "oauth"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Mine"), _machine("m2", "https://two.example.test"),
        _machine("m3", None), _machine("m4", "https://four.example.test", status="STARTING")]})
    _refresh(http)
    rows = {r.get("cloudMachineId"): r for r in _rows(home).values()}
    assert set(rows) == {"m1", "m2"}
    assert rows["m1"]["label"] == "Mine (A)" and rows["m1"]["autoDiscovered"] is True
    assert rows["m2"]["label"] == "Mine" and "autoDiscovered" not in rows["m2"]  # adopted
    assert rows["m2"]["cloudAccountId"] == "user-1:o1"

    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one-b.example.test")]})
    snap = _refresh(http, body={"accountId": "user-1:o1"}).json()
    moved = {r.get("cloudMachineId"): r for r in _rows(home).values()}
    assert moved["m1"]["id"] == rows["m1"]["id"] and moved["m1"]["url"] == "https://one-b.example.test"
    assert "m2" in moved  # a hand-saved row missing from a successful listing: reported, never deleted
    missing = {m["id"]: m for m in snap["accounts"][0]["machines"]}["m2"]
    assert missing["missing"] is True and missing["connectionId"] == rows["m2"]["id"]

    before = (home / "gateway-connections.json").read_bytes()
    server.listings[INSTALL] = (500, {})
    failed = _refresh(http).json()["accounts"][0]
    assert failed["state"] == "error" and next(m["id"] for m in failed["machines"]) == "m1"
    assert (home / "gateway-connections.json").read_bytes() == before


def test_an_auto_row_goes_once_its_machine_leaves_the_listing(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"), _machine("m2", "https://two.example.test")]})
    _refresh(http)
    gone = next(r["id"] for r in _rows(home).values() if r["cloudMachineId"] == "m2")
    store.set_primary(gone)

    server.listings[INSTALL] = (500, {})
    _refresh(http)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1", "m2"}  # a failed listing deletes nothing

    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    snap = _refresh(http).json()
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}
    assert [m["id"] for m in snap["accounts"][0]["machines"]] == ["m1"]
    registry = store.read_registry()
    assert registry["primary"] == "local" and not registry.get("disconnectedCloudMachines")


def test_incomplete_listing_keeps_saved_machine(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    server.listings[INSTALL] = (200, {"org": TEAM_A})
    _refresh(http)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    _refresh(http)
    assert not _rows(home)


def test_a_listing_entry_without_a_usable_id_keeps_every_saved_machine(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    one, two = _machine("m1", "https://one.example.test"), _machine("m2", "https://two.example.test")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [one, two]})
    _refresh(http)
    for broken in ("m2", {**two, "id": " "}):  # skipping either entry would delete m2's row
        server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [one, broken]})
        assert _refresh(http).json()["accounts"][0]["state"] == "error"
        assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1", "m2"}


def test_replacement_at_departed_machine_url_is_saved_in_one_refresh(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    for mid in ("old", "new"):
        server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine(mid, "https://one.example.test")]})
        _refresh(http)
        assert {r["cloudMachineId"] for r in _rows(home).values()} == {mid}


@pytest.mark.parametrize("new_url", ["https://one.example.test", "https://two.example.test"])
def test_a_same_name_replacement_never_answers_to_the_departed_rows_id(gateway, portal, new_url):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("old", "https://one.example.test", name="box")]})
    _refresh(http)
    [departed] = _rows(home)
    store.write_tokens(departed, {"accessToken": "signed-in-to-old"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("new", new_url, name="box")]})
    _refresh(http)
    [(replacement, row)] = _rows(home).items()
    assert row["cloudMachineId"] == "new"
    assert store.read_tokens(replacement) is None  # the departed machine's sign-in went with its row
    with pytest.raises(store.NoSuchConnection):  # a client still showing the departed row
        store.remove_connection(departed)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"new"}


def test_reading_saved_connections_lists_cloud_machines_on_a_first_read(gateway, portal):
    """The Webapp's landing read reconciles the Cloud rows itself: no Machines page needed, and a
    fresh listing is not re-fetched on the next read."""
    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})

    listed = http.get("/api/gateway-connections").json()
    assert {row.get("cloudMachineId") for row in listed["connections"] if row.get("cloudMachineId")} == {"m1"}
    assert len(_listings(server)) == 1

    http.get("/api/gateway-connections")
    assert len(_listings(server)) == 1


def test_reading_saved_connections_never_contacts_the_portal_when_signed_out(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    _install_login(home, None)
    server.seen.clear()

    listed = http.get("/api/gateway-connections").json()
    assert [row["id"] for row in listed["connections"]] == ["local"]
    assert server.seen == []


def test_this_machines_saved_connection_takes_its_cloud_machine_name(gateway, portal, monkeypatch):
    """The local row names the machine the Webapp runs on ("Spark"), follows a Cloud rename, and
    never overwrites a name the user chose; signing out restores the generic title."""
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    store.store_path().unlink(missing_ok=True)
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark")]})

    _refresh(http)
    local = next(c for c in json.loads(store.store_path().read_text())["connections"] if c["id"] == "local")
    assert local["label"] == "Spark"

    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark 2")]})
    _refresh(http)
    local = next(c for c in json.loads(store.store_path().read_text())["connections"] if c["id"] == "local")
    assert local["label"] == "Spark 2"

    store.save_connection({"id": "local", "kind": "local", "label": "Studio"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark 3")]})
    _refresh(http)
    local = next(c for c in json.loads(store.store_path().read_text())["connections"] if c["id"] == "local")
    assert local["label"] == "Studio"

    _install_login(home, None)
    http.get("/api/cloud/machines")
    local = next(c for c in json.loads(store.store_path().read_text())["connections"] if c["id"] == "local")
    assert local["label"] == "Studio"


def test_signing_out_restores_an_auto_applied_machine_name(gateway, portal, monkeypatch):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark")]})
    _refresh(http)
    assert next(c for c in store.read_registry()["connections"] if c["id"] == "local")["label"] == "Spark"

    _install_login(home, None)
    http.get("/api/cloud/machines")
    assert next(c for c in store.read_registry()["connections"] if c["id"] == "local")["label"] == "This device"


def test_reading_saved_connections_detaches_rows_and_restores_local_label_after_sign_out(gateway, portal, monkeypatch):
    """Signing out after an earlier sync and reading /api/gateway-connections detaches auto rows and resets local."""
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark"),
        _machine("m2", "https://two.example.test", name="Relay"),
    ]})
    _refresh(http)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m2"}
    assert next(c for c in store.read_registry()["connections"] if c["id"] == "local")["label"] == "Spark"

    _install_login(home, None)
    server.seen.clear()
    listed = http.get("/api/gateway-connections").json()
    assert [row["id"] for row in listed["connections"]] == ["local"]
    assert listed["connections"][0]["label"] == "This device"
    assert server.seen == []


def test_identical_repeat_listings_do_not_rewrite_registry(gateway, portal, monkeypatch):
    """Repeat listings with the same Cloud self name must not rewrite gateway-connections.json."""
    import json

    (http, home), (server, _url) = gateway, portal
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark")]})

    _refresh(http)
    before_rev = json.loads((home / "gateway-connections.json").read_text(encoding="utf-8"))["revision"]
    _refresh(http)
    _refresh(http)
    after_rev = json.loads((home / "gateway-connections.json").read_text(encoding="utf-8"))["revision"]
    assert after_rev == before_rev


def test_detach_account_resets_local_label_atomically_on_local_row(gateway, portal):
    """Self-label provenance lives atomically on the local row and resets cleanly on detach."""
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import sync

    (_http, _home), (_server, _url) = gateway, portal
    listing = sync.Listing("acct-1", "Team", (_machine("m1", "https://one.example.test", name="Spark"),))
    sync.reconcile(listing, lambda m: m["id"] == "m1", lambda: True, complete=True)
    local = next(c for c in store.read_registry()["connections"] if c["id"] == "local")
    assert local["label"] == "Spark"
    assert local["cloudSelfAccountId"] == "acct-1"
    assert local["cloudSelfLabel"] == "Spark"

    sync.detach_account("acct-1")
    local = next(c for c in store.read_registry()["connections"] if c["id"] == "local")
    assert local["label"] == "This device"
    assert "cloudSelfAccountId" not in local and "cloudSelfLabel" not in local

def test_sign_out_during_inflight_relist_prevents_resurrection_via_list_if_stale(gateway, portal, monkeypatch):
    """Signing out while a relist is in flight clears _install_logins so the late answer lands nothing."""
    import threading

    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import machines, portal as cloud_portal, state

    (http, home), (server, _url) = gateway, portal
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", name="Spark"),
        _machine("m2", "https://two.example.test", name="Relay"),
    ]})
    _refresh(http)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m2"}

    entered = threading.Event()
    release = threading.Event()
    real_discover = cloud_portal.discover

    def blocked_discover(session):
        entered.set()
        release.wait(5.0)
        return real_discover(session)

    monkeypatch.setattr(cloud_portal, "discover", blocked_discover)
    machines.list_in_background()
    assert entered.wait(5.0)

    # Sign out while discover() is still blocked; /api/gateway-connections runs list_if_stale().
    _install_login(home, None)
    listed = http.get("/api/gateway-connections").json()
    assert [row["id"] for row in listed["connections"]] == ["local"]
    assert listed["connections"][0]["label"] == "This device"

    # Unblock the late discover() answer and wait for the background relist to finish.
    release.set()
    state.store.wait_relists(5.0)
    assert _rows(home) == {}
    assert next(c for c in store.read_registry()["connections"] if c["id"] == "local")["label"] == "This device"

def test_a_slow_login_refresh_never_holds_the_saved_connections_read(gateway, portal, monkeypatch):
    """GET /api/gateway-connections answers inside its first-read deadline while the install token
    is still being refreshed; the discovery then finishes in the background."""
    from hermes_cli.cloud_agents import accounts, machines, state

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    started, release = threading.Event(), threading.Event()
    real_install_session = accounts.install_session

    def slow_login(*, fresh=False):
        started.set()
        assert release.wait(10)
        return real_install_session(fresh=fresh)

    monkeypatch.setattr(accounts, "install_session", slow_login)
    watch = time.monotonic()
    listed = http.get("/api/gateway-connections")
    held = time.monotonic() - watch
    assert listed.status_code == 200
    assert [row["id"] for row in listed.json()["connections"]] == ["local"]
    assert started.is_set()  # the read left a discovery running, it did not skip one
    assert held < machines.SNAPSHOT_WAIT_S + 1.0

    release.set()  # the deferred discovery still reconciles the Cloud machines into the store
    machines._discovery.join(10)
    state.store.wait_relists(10)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}

def test_this_machine_is_flagged_self_never_saved_and_its_auto_row_removed(gateway, portal, monkeypatch):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"), _machine("m2", "https://two.example.test")]})
    _refresh(http)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1", "m2"}

    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:m1")
    monkeypatch.setenv("HERMES_DASHBOARD_PUBLIC_URL", "https://two.example.test/")
    snap = _refresh(http).json()
    assert snap["self"] == {"machineId": "m1"}
    flags = {m["id"]: (m["self"], m["connectionId"]) for m in snap["accounts"][0]["machines"]}
    assert flags == {"m1": (True, None), "m2": (True, None)}
    assert _rows(home) == {}


def test_relay_dials_an_auto_cloud_row_with_a_pass_from_its_accounts_listing(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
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
    _refresh(http)
    sleeper = next(r for r in _rows(home).values() if r["cloudMachineId"] == "m2")
    minted = len([s for s in server.seen if s["form"].get("audience")])
    # A background read of a sleeping machine is not sent (it would wake it): not even a pass is minted.
    with pytest.raises(relay.Asleep, match="asleep"):
        asyncio.run(relay.resolve_target(sleeper["id"], background=True))
    assert len([s for s in server.seen if s["form"].get("audience")]) == minted
    # The user's own request goes through: the request itself wakes a scale-to-zero machine.
    woken = asyncio.run(relay.resolve_target(sleeper["id"]))
    assert woken.base_url == "https://two.example.test" and woken.bearer.startswith("pass-agent:m2")

    forged = {"id": "forged", "kind": "cloud", "label": "Forged", "url": "https://evil.example.test",
              "authMode": "oauth", "cloudAccountId": "user-1:o1", "cloudMachineId": "m7"}
    store.mutate_registry(lambda reg: ({**reg, "connections": [*reg["connections"], forged]}, None))
    minted = len([s for s in server.seen if s["form"].get("audience")])
    with pytest.raises(relay.Unreachable, match="not in"):
        asyncio.run(relay.resolve_target("forged"))
    assert len([s for s in server.seen if s["form"].get("audience")]) == minted


def _install_login(home, token, **state):
    """The profile's own Nous login becomes *token* (None = ``hermes auth logout nous``), with
    *state* (``scope=``...) written beside it as a sign-in or refresh writes it."""
    auth = json.loads((home / "auth.json").read_text())
    nous = auth["providers"].pop("nous", None) or auth.pop("_signed_out")
    if token is None:
        auth["_signed_out"] = nous
    else:
        auth["providers"]["nous"] = {**nous, "access_token": token, "agent_key": token, **state}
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
    _refresh(http)
    assert {r.get("cloudAccountId") for r in _rows(home).values()} == {"user-1:o1"}

    # The install login is now another person: its listing re-adopts the hand-saved row at once.
    other = _jwt({"sub": "user-3", "email": "three@example.test"})
    server.listings[other] = (200, {"org": TEAM_B, "agents": [_machine("m2", "https://hand.example.test")]})
    _install_login(home, other)
    snap = _refresh(http).json()
    assert [a["account"]["id"] for a in snap["accounts"]] == ["user-3:o2"]
    rows = [(r["label"], r.get("cloudAccountId"), r.get("cloudMachineId")) for r in _rows(home).values()]
    assert rows == [("Hand", "user-3:o2", "m2")]

    _install_login(home, None)
    assert http.get("/api/cloud/machines").json()["accounts"] == []
    left = list(_rows(home).values())
    assert [r["label"] for r in left] == ["Hand"] and "cloudAccountId" not in left[0]


def _expire_install_login(home):
    from hermes_cli import auth

    auth._RESOLVE_TOKEN_CACHE.clear()  # the 5 s same-process memo would answer without reading the store
    doc = json.loads((home / "auth.json").read_text())
    doc["providers"]["nous"]["expires_at"] = (datetime.now(UTC) - timedelta(minutes=5)).isoformat()
    (home / "auth.json").write_text(json.dumps(doc))


def _refresh_scopes(server):
    return [s["form"].get("scope") for s in server.seen if s["form"].get("grant_type") == "refresh_token"]


def test_install_login_asks_for_the_cloud_scope_except_on_a_cloud_machine(gateway, portal, monkeypatch):
    from hermes_cli.auth import resolve_nous_access_token
    from hermes_cli.auth_nous import nous_install_scope

    (_http, home), (server, _url) = gateway, portal
    assert nous_install_scope() == "inference:invoke cloud_agents:manage"
    # An existing login gains the scope by asking on its next refresh; a Portal that answers without
    # it is stored as granted-without, and the next refresh simply asks again (no error, no re-login).
    for _ in range(2):
        _expire_install_login(home)
        assert resolve_nous_access_token() == INSTALL
        assert json.loads((home / "auth.json").read_text())["providers"]["nous"]["scope"] == "inference:invoke"
    assert _refresh_scopes(server) == ["inference:invoke cloud_agents:manage"] * 2

    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    assert nous_install_scope() == "inference:invoke"
    _expire_install_login(home)
    assert resolve_nous_access_token() == INSTALL
    assert _refresh_scopes(server)[-1] is None  # refreshes exactly as before: no scope asked


def test_self_hosted_dashboard_login_and_refresh_request_cloud_scope(gateway, portal, monkeypatch):
    from hermes_cli.auth import resolve_nous_access_token
    from hermes_cli.auth_nous import nous_install_scope

    (_http, home), (server, _url) = gateway, portal
    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:selfhost-1")
    assert nous_install_scope() == "inference:invoke cloud_agents:manage"
    _expire_install_login(home)
    assert resolve_nous_access_token() == INSTALL
    assert _refresh_scopes(server) == ["inference:invoke cloud_agents:manage"]


def test_team_switch_shows_the_new_teams_listing_refusal(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": []})
    [first] = _refresh(http).json()["accounts"]
    assert first["account"]["org"]["id"] == "o1"

    switched = _jwt({"sub": "user-1", "org_id": "o2"})
    _install_login(home, switched)
    server.listings[switched] = (403, {"error": "insufficient_scope", "message": "cloud_agents:manage required"})
    [card] = _refresh(http).json()["accounts"]
    assert card["account"]["id"] == "user-1:o2"
    assert (card["state"], card["errorCode"]) == ("error", "cloud_scope_required")
    assert card["account"]["canConnect"] is False and card["account"]["canCreate"] is False
    assert card["account"]["org"] is None


def test_an_install_login_without_the_cloud_scope_shows_scope_required_until_signed_in_again(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    old = _jwt({"sub": "user-1", "org_id": "o1", "email": "me@example.test"})
    _install_login(home, old)
    server.listings[old] = (403, {"error": "insufficient_scope", "message": "cloud_agents:manage required"})
    first = http.get("/api/cloud/machines").json()["accounts"][0]
    assert first["state"] == "error" and first["errorCode"] == "cloud_scope_required"
    assert first["account"]["canConnect"] is False and first["account"]["canCreate"] is False
    lists = sum(s["path"].startswith("/api/agents") for s in server.seen)
    assert http.get("/api/cloud/machines").json()["accounts"][0]["errorCode"] == "cloud_scope_required"
    assert sum(s["path"].startswith("/api/agents") for s in server.seen) == lists  # no re-list loop

    # Signing in to Nous again (`hermes auth login nous`) consents to the scope: the next listing clears it.
    fresh = _jwt({"sub": "user-1", "org_id": "o1", "email": "me@example.test", "v": 2})
    server.listings[fresh] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _install_login(home, fresh)
    [entry] = _refresh(http).json()["accounts"]
    assert entry["account"]["source"] == "install" and entry["state"] == "ready" and entry["errorCode"] is None
    assert entry["account"]["canConnect"] is True and entry["account"]["canCreate"] is True
    assert server.seen[-1]["auth"] == f"Bearer {fresh}"


def test_a_login_the_portal_refuses_a_machine_pass_asks_to_sign_in_to_nous_again(gateway, portal):
    """A login made before the Cloud consent lists fine but its pass exchange is refused (403, the
    refusal named only in ``WWW-Authenticate``): the relay says sign in again, typed, and the
    Machines card asks for it, through a refresh (same grant, new token), until a new sign-in,
    whose pass then opens the machine."""
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    _install_login(home, INSTALL, scope="inference:invoke", grant_obtained_at="2026-01-01T00:00:00+00:00")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))
    server.exchange_refusal = (403, {}, {"WWW-Authenticate": 'Bearer error="insufficient_scope"'})
    with pytest.raises(relay.SignInRequired):
        asyncio.run(relay.resolve_target(row["id"]))
    [card] = _refresh(http).json()["accounts"]  # a successful listing is no proof of the scope
    assert card["state"] == "ready" and card["errorCode"] == "cloud_scope_required"
    assert card["account"]["canConnect"] is False and card["account"]["canCreate"] is False

    refreshed = _jwt({"sub": "user-1", "email": "me@example.test", "v": 1})
    server.listings[refreshed] = server.listings[INSTALL]
    _install_login(home, refreshed, scope="inference:invoke")  # a refresh keeps the grant
    [card] = _refresh(http).json()["accounts"]
    assert card["errorCode"] == "cloud_scope_required"

    fresh = _jwt({"sub": "user-1", "email": "me@example.test", "v": 2})
    server.listings[fresh] = server.listings[INSTALL]
    server.exchange_refusal = None
    _install_login(home, fresh, grant_obtained_at="2026-06-01T00:00:00+00:00")  # a new device-code approval
    [card] = _refresh(http).json()["accounts"]
    assert card["errorCode"] is None
    assert asyncio.run(relay.resolve_target(row["id"])).bearer.startswith("pass-agent:m1")


def test_a_pass_refused_before_the_first_listing_still_shows_on_the_card(gateway, portal):
    """A cold gateway and an org-less login: the token route's re-list names the team, and the
    refusal is remembered under that team's account, the one the Machines card reads."""
    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.exchange_refusal = (403, {}, {"WWW-Authenticate": 'Bearer error="insufficient_scope"'})
    assert http.post("/api/cloud/agents/m1/token").status_code == 403
    assert http.post("/api/cloud/agents/m1/token").status_code == 403
    assert len([s for s in server.seen if s["path"] == "/api/oauth/token"]) == 1
    [card] = http.get("/api/cloud/machines").json()["accounts"]
    assert card["errorCode"] == "cloud_scope_required"


def test_a_refused_machine_pass_is_not_re_asked_until_a_new_sign_in(gateway, portal):
    """Once the portal refuses a grant for missing Cloud scope, neither background polls, other
    machines on the same account, the token route, nor a same-grant token refresh hits
    ``/api/oauth/token`` again until a new consented sign-in replaces the grant."""
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    _install_login(home, INSTALL, scope="inference:invoke", grant_obtained_at="2026-01-01T00:00:00+00:00")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"),
        _machine("m2", "https://two.example.test"),
    ]})
    _refresh(http)
    rows = {r["cloudMachineId"]: r for r in _rows(home).values()}
    server.exchange_refusal = (403, {"error": "insufficient_scope", "message": "cloud_agents:manage required"}, None)

    exchanges = lambda: [s for s in server.seen if s["path"] == "/api/oauth/token" and s["form"].get("audience")]

    with pytest.raises(relay.SignInRequired) as first:
        asyncio.run(relay.resolve_target(rows["m1"]["id"], background=True))
    assert first.value.reason == "insufficient_scope"
    assert len(exchanges()) == 1

    # Repeated background polls, foreground opens, sibling machines, and the token route all stay local.
    for _ in range(5):
        with pytest.raises(relay.SignInRequired) as exc_info:
            asyncio.run(relay.resolve_target(rows["m1"]["id"], background=True))
        assert exc_info.value.reason == "insufficient_scope"
    with pytest.raises(relay.SignInRequired) as exc_info:
        asyncio.run(relay.resolve_target(rows["m1"]["id"]))
    assert exc_info.value.reason == "insufficient_scope"
    with pytest.raises(relay.SignInRequired) as exc_info:
        asyncio.run(relay.resolve_target(rows["m2"]["id"], background=True))
    assert exc_info.value.reason == "insufficient_scope"
    for _ in range(2):
        res = http.post("/api/cloud/agents/m1/token?account=user-1:o1")
        assert res.status_code == 403 and res.json()["detail"]["code"] == "insufficient_scope"
    assert len(exchanges()) == 1

    [card] = http.get("/api/cloud/machines").json()["accounts"]
    assert card["errorCode"] == "cloud_scope_required"

    # A same-grant refresh rotates the token without gaining scope: still no exchange hit.
    refreshed = _jwt({"sub": "user-1", "email": "me@example.test", "v": 1})
    server.listings[refreshed] = server.listings[INSTALL]
    _install_login(home, refreshed, scope="inference:invoke")
    with pytest.raises(relay.SignInRequired):
        asyncio.run(relay.resolve_target(rows["m1"]["id"], background=True))
    assert len(exchanges()) == 1

    # A new sign-in (new grant_obtained_at) clears the refusal and mints cleanly.
    fresh = _jwt({"sub": "user-1", "email": "me@example.test", "v": 2})
    server.listings[fresh] = server.listings[INSTALL]
    server.exchange_refusal = None
    _install_login(home, fresh, scope="inference:invoke cloud_agents:manage",
                   grant_obtained_at="2026-06-01T00:00:00+00:00")
    target = asyncio.run(relay.resolve_target(rows["m1"]["id"], background=True))
    assert target.bearer.startswith("pass-agent:m1")
    assert len(exchanges()) == 2
    [card] = http.get("/api/cloud/machines").json()["accounts"]
    assert card["errorCode"] is None


def test_the_relay_re_lists_an_old_listing_before_trusting_that_a_machine_is_awake(gateway, portal):
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import machines
    from hermes_cli.cloud_agents.passes import PassRefused

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m1")
    # The machine fell asleep after a listing that is now older than the snapshot's own re-list age.
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test", isSleeping=True)]})
    from hermes_cli.cloud_agents import state

    entry = machines.listing("user-1:o1")
    state.store.set_listing("user-1:o1", dataclasses.replace(entry, listed_at=time.time() - machines.STALE_AFTER_S - 1))
    with pytest.raises(PassRefused, match="asleep"):
        reach.resolve_target(row["id"], background=True)


def test_machine_pass_refuses_a_row_whose_url_disagrees_with_the_listing(gateway, portal):
    from hermes_cli.cloud_agents import passes
    from hermes_cli.cloud_agents.passes import PassRefused

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))
    before = len(server.seen)
    with pytest.raises(PassRefused, match="moved"):
        passes.target({**row, "url": "https://other.example.test"})
    assert len(server.seen) == before


def test_a_client_cannot_stamp_or_strip_the_fields_only_the_machine_sync_writes(gateway, portal):
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))
    synced = ("cloudAccountId", "cloudMachineId", "autoDiscovered")
    forged = {"cloudAccountId": "user-1:o1", "cloudMachineId": "m1", "autoDiscovered": True}
    made = http.post("/api/gateway-connections", json={
        "kind": "remote", "label": "Mine", "url": "https://b.example.test", "authMode": "oauth", **forged})
    assert made.status_code == 200, made.text
    assert not set(forged) & set(_rows(home)[made.json()["connection"]["id"]])

    # A rename can neither drop nor re-point them: the stored row's are kept.
    edit = {**{k: row[k] for k in ("id", "kind", "label", "url", "authMode")}, "label": "Renamed",
            "cloudAccountId": "x", "autoDiscovered": False}
    assert http.post("/api/gateway-connections", json=edit).status_code == 200, edit
    stored = _rows(home)[row["id"]]
    assert stored["label"] == "Renamed" and {k: stored.get(k) for k in synced} == {k: row[k] for k in synced}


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
            _refresh(http)
        return body

    monkeypatch.setattr(nous, "discover", switched_while_listing)
    machines.relist(install, session, own_identity())
    rows = [(r.get("cloudAccountId"), r.get("cloudMachineId")) for r in _rows(home).values()]
    assert rows == [("user-3:o2", "m2")]
    assert json.loads((home / "cloud_install_accounts.json").read_text())["installs"] == {str(home): "user-3:o2"}
    assert machines.listing(install.id).listed_at is None


def test_an_older_listing_that_finishes_last_changes_nothing(gateway, portal, monkeypatch):
    from hermes_cli.cloud_agents import accounts, machines, portal as nous
    from hermes_cli.cloud_agents.self_id import own_identity

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://old.example.test")]})
    install, session = accounts.session_for(None)
    real = nous.discover
    answered, release = threading.Event(), threading.Event()

    def old_answer_arrives_late(listed_session, org=None):
        body = real(listed_session, org)
        if threading.current_thread().name == "older-listing":
            answered.set()
            release.wait(5)
        return body

    monkeypatch.setattr(nous, "discover", old_answer_arrives_late)
    older = threading.Thread(target=machines.relist, args=(install, session, own_identity()), name="older-listing")
    older.start()
    assert answered.wait(5)
    # Meanwhile the machine moved and fell asleep; a refresh started after it lands first.
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://new.example.test", isSleeping=True)]})
    _refresh(http)
    release.set()
    older.join(5)

    [row] = _rows(home).values()
    assert row["url"] == "https://new.example.test"
    [listed] = machines.listing("user-1:o1").machines
    assert listed["isSleeping"] is True and listed["dashboardUrl"] == "https://new.example.test"


def test_a_gateway_known_only_by_its_webapp_url_never_saves_or_relays_to_itself(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents.passes import PassRefused

    (http, home), (server, _url) = gateway, portal
    (home / "config.yaml").write_text("webapp:\n  public_url: https://two.example.test/\n")
    stopped = _machine("m1", "https://one.example.test", status="STOPPED")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agent": stopped, "agents": [
        stopped, _machine("m2", "https://two.example.test")]})
    # Starting another machine re-lists the account: this gateway (m2, by its Webapp URL) is not saved.
    assert http.post("/api/cloud/agents/m1/start").status_code == 200
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}

    own = {"id": "me", "kind": "cloud", "label": "Me", "url": "https://two.example.test", "authMode": "oauth",
           "cloudAccountId": "user-1:o1", "cloudMachineId": "m2"}
    store.mutate_registry(lambda reg: ({**reg, "connections": [*reg["connections"], own]}, None))
    minted = len([s for s in server.seen if s["form"].get("audience")])
    with pytest.raises(PassRefused, match="this gateway itself"):
        reach.resolve_target("me")
    assert len([s for s in server.seen if s["form"].get("audience")]) == minted


def test_moving_an_adopted_row_to_another_address_lets_go_of_the_machine(gateway, portal):
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test", "authMode": "oauth"})
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m2", "https://two.example.test")]})
    _refresh(http)
    [row] = _rows(home).values()
    assert row["cloudMachineId"] == "m2"

    store.save_connection({**{k: row[k] for k in ("id", "kind", "label", "authMode")},
                           "url": "https://elsewhere.example.test"})
    assert "cloudMachineId" not in _rows(home)[row["id"]]
    _refresh(http)
    assert _rows(home)[row["id"]]["url"] == "https://elsewhere.example.test"


def test_relay_dials_an_adopted_hand_saved_remote_row_with_the_machine_pass(gateway, portal):
    """The machine link, not ``kind``, makes a row a Cloud machine: a hand-saved ``remote`` row the
    sync adopted keeps its kind and label and is dialled with the install account's pass."""
    from hermes_cli import gateway_connections as store
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    saved = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test",
                                   "authMode": "oauth"})[0]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m2", "https://two.example.test")]})
    _refresh(http)
    row = _rows(home)[saved["id"]]
    assert (row["kind"], row["label"], row["cloudMachineId"]) == ("remote", "Mine", "m2")
    target = asyncio.run(relay.resolve_target(row["id"]))
    assert target.base_url == "https://two.example.test" and target.bearer.startswith("pass-agent:m2")


def test_a_row_moved_while_its_machine_is_checked_never_sends_its_new_headers_to_the_old_address(
        gateway, portal, monkeypatch):
    """The address and headers a Cloud row is dialled with come from one read: a row the user moves
    (new host, new private headers) during the listing wait is refused, not half-dialled."""
    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import passes

    (http, home), (server, _url) = gateway, portal
    saved = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test",
                                   "authMode": "oauth"})[0]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m2", "https://two.example.test")]})
    _refresh(http)
    row = _rows(home)[saved["id"]]
    listed = passes._listed

    def moved_during_the_wait(*args):
        found = listed(*args)
        store.save_connection({**{k: row[k] for k in ("id", "kind", "label", "authMode")},
                               "url": "https://elsewhere.example.test", "headers": {"X-Private": "for-elsewhere"}})
        return found

    monkeypatch.setattr(passes, "_listed", moved_during_the_wait)
    with pytest.raises(store.ConnectionStoreError, match="changed while connecting"):
        reach.resolve_target(row["id"])


def test_the_token_route_reuses_the_relays_cached_pass(gateway, portal):
    """Repeat ``POST /api/cloud/agents/{id}/token`` calls cost one portal exchange, shared with the relay."""
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    bodies = [http.post("/api/cloud/agents/m1/token?account=user-1:o1").json() for _ in range(5)]
    exchanges = [s for s in server.seen if s["form"].get("audience") == "agent:m1"]
    assert len(exchanges) == 1
    assert {b["access_token"] for b in bodies} == {bodies[0]["access_token"]}
    assert 0 < bodies[-1]["expires_in"] <= 600 and bodies[0]["token_type"] == "Bearer"
    row = next(iter(_rows(home).values()))
    assert asyncio.run(relay.resolve_target(row["id"])).bearer == bodies[0]["access_token"]
    assert len([s for s in server.seen if s["form"].get("audience") == "agent:m1"]) == 1


def test_a_request_bound_to_a_named_profile_still_reads_the_default_profiles_nous_login(gateway, portal):
    """The Nous sign-in is global: a request naming (or bound to) another profile, whose own auth
    holds a different login, still lists and relays with the DEFAULT profile's login."""
    from hermes_cli import webapp_relay_target as relay
    from hermes_cli.web_server_profiles import _config_profile_scope

    (http, home), (server, _url) = gateway, portal
    other = _jwt({"sub": "user-2", "email": "other@example.test"})
    coder = home / "profiles" / "coder"
    coder.mkdir(parents=True)
    (coder / "config.yaml").write_text("model: {}\n")
    auth = json.loads((home / "auth.json").read_text())
    auth["providers"]["nous"] = {**auth["providers"]["nous"], "access_token": other, "agent_key": other}
    (coder / "auth.json").write_text(json.dumps(auth))
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    server.listings[other] = (200, {"org": TEAM_B, "agents": [_machine("m9", "https://nine.example.test")]})

    snap = http.get("/api/cloud/machines?profile=coder").json()
    snap = _refresh(http, "?profile=coder").json()
    assert [e["account"]["id"] for e in snap["accounts"]] == ["user-1:o1"]
    assert [m["id"] for m in snap["accounts"][0]["machines"]] == ["m1"]
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}  # the shared root store
    assert not (coder / "gateway-connections.json").exists()
    row = next(iter(_rows(home).values()))
    with _config_profile_scope("coder"):
        target = asyncio.run(relay.resolve_target(row["id"]))
    assert target.bearer.startswith("pass-agent:m1")
    assert all(s["auth"] != f"Bearer {other}" for s in server.seen)


def test_concurrent_refreshes_of_one_account_share_one_portal_listing(gateway, portal):
    """Refresh joins the re-list already running for the account (single-flight), as the snapshot does."""
    from concurrent.futures import ThreadPoolExecutor

    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)  # the install account learns its team: one id from here on
    before = len(_listings(server))
    server.delay = 0.5
    with ThreadPoolExecutor(8) as pool:
        answers = list(pool.map(lambda _i: _refresh(http), range(8)))
    assert {a.status_code for a in answers} == {200}
    assert [m["id"] for m in answers[-1].json()["accounts"][0]["machines"]] == ["m1"]
    assert len(_listings(server)) - before == 1


def test_a_refresh_arriving_while_the_relist_thread_starts_joins_it(gateway, portal, monkeypatch):
    """A second concurrent refresh for an account joins the in-flight portal listing instead of
    starting a second listing beside it."""
    from hermes_cli.cloud_agents import portal as nous, state

    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    before = len(_listings(server))
    started, second_joined, release = threading.Event(), threading.Event(), threading.Event()
    real_discover, real_submit = nous.discover, state.store.submit_relist
    futures = []

    def slow_discover(session):
        started.set()
        assert release.wait(15)
        return real_discover(session)

    def tracking_submit(account_id, fn):
        future = real_submit(account_id, fn)
        futures.append(future)
        if len(futures) >= 2:
            second_joined.set()
        return future

    monkeypatch.setattr(nous, "discover", slow_discover)
    monkeypatch.setattr(state.store, "submit_relist", tracking_submit)
    results: list[int] = []
    first = threading.Thread(target=lambda: results.append(_refresh(http).status_code), daemon=True)
    first.start()
    assert started.wait(15)
    second = threading.Thread(target=lambda: results.append(_refresh(http).status_code), daemon=True)
    second.start()
    assert second_joined.wait(15)
    release.set()
    first.join(15)
    second.join(15)
    assert results == [200, 200]
    assert len(_listings(server)) - before == 1


def test_concurrent_token_requests_for_one_machine_share_one_portal_exchange(gateway, portal):
    """Reconnects arriving together (first use, near expiry, or the same rejected pass) wait for the
    one mint in flight and reuse its pass instead of each exchanging."""
    from concurrent.futures import ThreadPoolExecutor

    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    server.delay = 0.5
    with ThreadPoolExecutor(6) as pool:
        bodies = list(pool.map(lambda _i: http.post("/api/cloud/agents/m1/token?account=user-1:o1").json(),
                               range(6)))
    assert len({b["access_token"] for b in bodies}) == 1
    assert len([s for s in server.seen if s["form"].get("audience") == "agent:m1"]) == 1


def test_a_forced_refresh_never_returns_the_pass_the_machine_rejected(gateway, portal):
    """Desktop's reconnect after a 401 names the refused pass; the cache replaces exactly that one."""
    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    first = http.post("/api/cloud/agents/m1/token?account=user-1:o1").json()["access_token"]
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1", json={}).json()["access_token"] == first
    rotated = http.post("/api/cloud/agents/m1/token?account=user-1:o1", json={"rejectedToken": first}).json()
    assert rotated["access_token"] != first
    # The rotated pass is the cached one now, for the next plain call and for a stale rejection alike.
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").json()["access_token"] == rotated["access_token"]
    again = http.post("/api/cloud/agents/m1/token?account=user-1:o1", json={"rejectedToken": first}).json()
    assert again["access_token"] == rotated["access_token"]
    assert len([s for s in server.seen if s["form"].get("audience") == "agent:m1"]) == 2


def test_an_adopted_token_row_wakes_for_the_user_and_is_never_polled_awake(gateway, portal):
    """The machine link decides, not the sign-in: a hand-saved token-auth row the sync adopted keeps
    its own session token; a user's request to its sleeping machine goes through (and wakes it),
    a background read is not sent."""
    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents.passes import MachineAsleep

    (http, home), (server, _url) = gateway, portal
    saved = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test",
                                   "authMode": "token", "token": "hand-saved-session-token"})[0]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m2", "https://two.example.test", isSleeping=True)]})
    _refresh(http)
    assert _rows(home)[saved["id"]]["cloudMachineId"] == "m2"
    with pytest.raises(MachineAsleep):
        reach.resolve_target(saved["id"], background=True)
    url, headers = reach.resolve_target(saved["id"])
    assert url == "https://two.example.test"
    assert headers[reach.SESSION_TOKEN_HEADER] == "hand-saved-session-token" and "Authorization" not in headers


def test_a_completed_nous_sign_in_lists_the_machines_with_no_machines_page_open(gateway, portal):
    """Signing in to Nous on the gateway (Settings ▸ Providers, Desktop onboarding) lists on its own:
    the machines are saved without any ``/api/cloud/*`` read."""
    from hermes_cli import web_server_oauth as oauth
    from hermes_cli.anon_sign_in import Completed

    (_http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    sess = {"status": "pending", "_sign_in": iter([Completed(email="me@example.test")])}
    oauth._oauth_sessions["signin-test"] = sess
    try:
        oauth._nous_sign_in_poller("signin-test")
    finally:
        oauth._oauth_sessions.pop("signin-test", None)
    assert sess["status"] == "approved"
    deadline = time.time() + 10
    while time.time() < deadline and not (home / "gateway-connections.json").exists():
        time.sleep(0.05)
    while time.time() < deadline and not _rows(home):
        time.sleep(0.05)
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}
    assert len(_listings(server)) == 1


def _boot_gateway_dashboard():
    """Mount the dashboard as the gateway does at boot, and wait for its background listing."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli.cloud_agents import state
    from hermes_cli.web_server_app import http_lifespan

    app = FastAPI(lifespan=http_lifespan)
    app.state.ui_surface = "gateway"
    with TestClient(app):
        for thread in [t for t in threading.enumerate() if t.name == "cloud-list-at-boot"]:
            thread.join(10)
        state.store.wait_relists(10)


def test_a_gateway_boot_with_a_nous_login_lists_once_and_without_one_calls_no_portal(gateway, portal):
    """An existing sign-in saves the machines at boot, before any page opens; a signed-out install
    never contacts the portal."""
    (_http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _boot_gateway_dashboard()
    assert len(_listings(server)) == 1
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}

    _install_login(home, None)
    server.seen.clear()
    _boot_gateway_dashboard()
    assert server.seen == []


def test_restart_preserves_install_org_for_saved_rows_tokens_and_sleep_guard(gateway, portal):
    """After a gateway restart with an install JWT lacking an org claim, persisted rows and
    targeted token/refresh calls still recognize the install account without re-opening Settings."""
    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import accounts, machines, passes

    (http, home), (server, _url) = gateway, portal
    adopted = store.save_connection({
        "kind": "remote", "label": "Adopted", "url": "https://two.example.test",
        "authMode": "token", "token": "hand-saved-session-token",
    })[0]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"),
        _machine("m2", "https://two.example.test"),
    ]})
    _refresh(http)
    m1_row = next(r for r in _rows(home).values() if r.get("cloudMachineId") == "m1")
    assert m1_row["cloudAccountId"] == "user-1:o1"

    # Simulate a fresh gateway process after restart; m2 is now asleep.
    from hermes_cli.cloud_agents import state

    state.reset()
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://one.example.test"),
        _machine("m2", "https://two.example.test", isSleeping=True),
    ]})

    url, headers = reach.resolve_target(m1_row["id"])
    assert url == "https://one.example.test"
    assert headers["Authorization"].startswith("Bearer pass-agent:m1-")
    with pytest.raises(passes.MachineAsleep):
        reach.resolve_target(adopted["id"], background=True)
    tok = http.post("/api/cloud/agents/m1/token?account=user-1:o1")
    assert tok.status_code == 200
    refreshed = http.post("/api/cloud/machines/refresh", json={"accountId": "user-1:o1"})
    assert refreshed.json()["accounts"][0]["listedAt"] is not None

    # A different user's JWT never inherits the previous user's recorded org.
    other = _jwt({"sub": "user-2", "email": "other@example.test"})
    assert accounts._install_from_token(other, _url).id == "user-2:install"


def test_signed_out_background_list_skips_token_resolution(gateway, monkeypatch):
    from hermes_cli import auth
    from hermes_cli.cloud_agents import machines

    _, home = gateway
    _install_login(home, None)

    def unexpected_resolution():
        pytest.fail("A signed-out boot should not need the auth store lock")

    monkeypatch.setattr(auth, "resolve_nous_access_token", unexpected_resolution)
    machines.list_in_background()


def test_persist_nous_credentials_clears_resolve_token_cache_before_background_list(gateway, portal):
    """Completing a Nous re-sign-in clears the 5 s resolve_nous_access_token memo so the
    post-sign-in listing uses the fresh token rather than locking cloud_scope_required."""
    from hermes_cli import auth, auth_nous
    from hermes_cli.cloud_agents import machines, state

    (_http, home), (server, portal_url) = gateway, portal
    fresh = _jwt({"sub": "user-1", "email": "me@example.test", "iat": 9999999999})
    server.listings[INSTALL] = (403, {"error": "insufficient_scope"})
    server.listings[fresh] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})

    assert auth.resolve_nous_access_token() == INSTALL  # populates _RESOLVE_TOKEN_CACHE
    exp = (datetime.now(UTC) + timedelta(hours=1)).isoformat()
    auth_nous.persist_nous_credentials({
        "access_token": fresh, "refresh_token": "rt-fresh", "expires_at": exp, "portal_base_url": portal_url,
    })
    machines.list_in_background()
    state.store.wait_relists(5.0)
    [card] = _http.get("/api/cloud/machines").json()["accounts"]
    assert card["account"]["canCreate"] is True and card["account"]["canConnect"] is True
    assert card["errorCode"] is None
    assert {r["cloudMachineId"] for r in _rows(home).values()} == {"m1"}


def test_a_background_read_is_refused_when_a_stale_listing_cannot_be_re_confirmed(gateway, portal):
    """A failed re-list of an old listing never lets a poll wake the machine; the user's own
    request still goes through on the last listing (it wakes the machine, as on main)."""
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import machines
    from hermes_cli.cloud_agents.passes import MachineAsleep

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))
    from hermes_cli.cloud_agents import state

    entry = machines.listing("user-1:o1")
    state.store.set_listing("user-1:o1", dataclasses.replace(entry, listed_at=time.time() - machines.STALE_AFTER_S - 1))
    server.listings[INSTALL] = (502, {"error": "bad_gateway"})
    with pytest.raises(MachineAsleep, match="confirmed awake"):
        reach.resolve_target(row["id"], background=True)
    url, headers = reach.resolve_target(row["id"])
    assert url == "https://one.example.test" and headers["Authorization"].startswith("Bearer pass-agent:m1-")


def test_the_token_route_refuses_a_machine_not_in_the_accounts_listing(gateway, portal):
    """The audience comes from the listing, never from the caller: no pass for an unlisted machine."""
    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    refused = http.post("/api/cloud/agents/m-other/token?account=user-1:o1")
    assert refused.status_code == 404 and refused.json()["detail"]["code"] == "invalid_target"
    assert [s for s in server.seen if s["form"].get("audience")] == []
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200


def test_the_token_route_never_calls_a_machine_gone_when_the_portal_cannot_list(gateway, portal):
    """A portal outage on the re-list is transient (502), never ``invalid_target`` (access lost)."""
    (http, _home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (500, {"error": "server_error"})
    refused = http.post("/api/cloud/agents/m1/token")
    assert refused.status_code == 502 and refused.json()["detail"]["code"] != "invalid_target"
    assert [s for s in server.seen if s["form"].get("audience")] == []


def test_a_cold_gateway_whose_listing_refuses_scope_raises_sign_in_required(gateway, portal):
    """After a restart (empty listing cache), a portal sign-in refusal on ``/api/agents``
    still reaches the relay as ``SignInRequired`` (not generic ``Unreachable``), while background
    reads refuse as ``Asleep``."""
    from hermes_cli import webapp_relay_target as relay
    from hermes_cli.cloud_agents import state

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))

    state.store.reset()
    server.listings[INSTALL] = (403, {"error": "insufficient_scope", "message": "cloud_agents:manage required"})
    with pytest.raises(relay.SignInRequired):
        asyncio.run(relay.resolve_target(row["id"]))
    with pytest.raises(relay.Asleep):
        asyncio.run(relay.resolve_target(row["id"], background=True))


@pytest.mark.parametrize("install_claims", [{}, {"org_id": "o2"}], ids=["no-org-claim", "org-claim"])
def test_a_background_read_never_reaches_a_cloud_row_whose_account_is_not_resolved_yet(
        gateway, portal, install_claims):
    """Boot before any listing names the row's team (no org claim and no recorded team, or a login
    for another team): its sleep state is unknown, so a background read is refused, not sent with
    the row's own sign-in; the user's request still goes through and wakes the machine."""
    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import accounts, machines, passes
    from hermes_cli.cloud_agents.passes import MachineAsleep

    (http, home), (server, _url) = gateway, portal
    saved = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test",
                                   "authMode": "token", "token": "hand-saved-session-token"})[0]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m2", "https://two.example.test", isSleeping=True)]})
    _refresh(http)
    assert _rows(home)[saved["id"]]["cloudAccountId"] == "user-1:o1"

    # A fresh gateway whose install login does not (yet) resolve to the row's account.
    from hermes_cli.cloud_agents import state

    state.reset()
    accounts.store_path().unlink()
    _install_login(home, _jwt({"sub": "user-1", "email": "me@example.test", **install_claims}))
    server.seen.clear()

    with pytest.raises(MachineAsleep):
        reach.resolve_target(saved["id"], background=True)
    url, headers = reach.resolve_target(saved["id"])
    assert url == "https://two.example.test"
    assert headers[reach.SESSION_TOKEN_HEADER] == "hand-saved-session-token"


def test_a_machine_that_moves_onto_a_hand_saved_address_is_adopted_there(gateway, portal):
    """The machine's new address already has a hand-saved row: that row is adopted (its own fields
    kept) and dialled with the pass; the auto row at the old address goes, never dialled again."""
    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_reach as reach

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    auto_id = next(iter(_rows(home)))
    mine = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test",
                                  "authMode": "oauth"})[0]
    store.set_primary(auto_id)
    store.set_last_used(auto_id)
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://two.example.test")]})
    _refresh(http)
    rows = _rows(home)
    assert list(rows) == [mine["id"]]
    doc = json.loads((home / "gateway-connections.json").read_text())
    assert doc["primary"] == mine["id"] and doc["lastUsed"] == mine["id"]
    assert rows[mine["id"]]["label"] == "Mine" and rows[mine["id"]]["cloudMachineId"] == "m1"
    url, headers = reach.resolve_target(mine["id"])
    assert url == "https://two.example.test" and headers["Authorization"].startswith("Bearer pass-agent:m1-")


def test_a_second_machine_taking_a_released_auto_rows_url_is_not_deleted(gateway, portal):
    """When m1 moves onto a hand-saved row (releasing its old auto row) and m2 takes m1's vacated
    URL in the same listing, m2 is saved instead of adopting and losing the released auto row."""
    from hermes_cli import gateway_connections as store

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    mine = store.save_connection({"kind": "remote", "label": "Mine", "url": "https://two.example.test",
                                  "authMode": "oauth"})[0]
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m1", "https://two.example.test"),
        _machine("m2", "https://one.example.test"),
    ]})
    _refresh(http)
    rows = _rows(home)
    by_machine = {r.get("cloudMachineId"): r for r in rows.values()}
    assert set(by_machine) == {"m1", "m2"}
    assert by_machine["m1"]["id"] == mine["id"]
    assert by_machine["m2"]["url"] == "https://one.example.test"


def test_a_cloud_machine_mints_each_pass_for_the_viewer_it_names_and_caches_it_for_that_viewer(gateway, portal):
    """On a Hermes Cloud machine the pass is minted with the machine's own login, so each mint names
    the viewer (RFC 8693 ``actor_token``) and a pass minted for one viewer is never handed to another."""
    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))
    owner, teammate = _jwt({"sub": "user-1"}), _jwt({"sub": "user-2"})

    first = asyncio.run(relay.resolve_target(row["id"], actor_token=owner))
    exchange = [s["form"] for s in server.seen if s["form"].get("audience") == "agent:m1"]
    assert exchange[-1]["actor_token"] == owner
    assert exchange[-1]["actor_token_type"] == "urn:ietf:params:oauth:token-type:access_token"
    assert asyncio.run(relay.resolve_target(row["id"], actor_token=owner)).bearer == first.bearer  # cached
    assert first.actor_token == owner  # its socket tickets are minted for the same viewer

    other = asyncio.run(relay.resolve_target(row["id"], actor_token=teammate))
    exchange = [s["form"] for s in server.seen if s["form"].get("audience") == "agent:m1"]
    assert other.bearer != first.bearer and exchange[-1]["actor_token"] == teammate
    assert len(exchange) == 2
    asyncio.run(relay.resolve_target(row["id"]))  # no viewer named: a pass of its own, no actor
    exchange = [s["form"] for s in server.seen if s["form"].get("audience") == "agent:m1"]
    assert len(exchange) == 3 and "actor_token" not in exchange[-1]


def test_only_a_cloud_machine_names_the_viewer(monkeypatch):
    """Elsewhere the install's own login is the user's: no ``actor_token`` is sent."""
    from types import SimpleNamespace

    from hermes_cli import hosting
    from hermes_cli.cloud_agents.passes import actor_of

    session = SimpleNamespace(access_token="viewer-token", provider="nous")
    monkeypatch.setattr(hosting, "on_hermes_cloud_machine", lambda: False)
    assert actor_of(session) == ""
    monkeypatch.setattr(hosting, "on_hermes_cloud_machine", lambda: True)
    assert actor_of(session) == "viewer-token"
    assert actor_of(None) == ""
    # Only a Portal sign-in: a deployment session token stays on the machine.
    assert actor_of(SimpleNamespace(access_token="deploy-secret", provider="session_token")) == ""


def test_a_relay_socket_ticket_keeps_the_viewer_server_side():
    from hermes_cli.dashboard_auth.ws_tickets import consume_ticket
    from hermes_cli.web_routers.webapp import mint_socket_ticket
    from hermes_cli.web_session_sockets import RELAY_SOCKET

    identity = {"user_id": "user-1", "provider": "nous"}
    ticket = mint_socket_ticket(identity, RELAY_SOCKET, sign_in="g1", portal_token="viewer-token")
    assert consume_ticket(ticket)["portal_token"] == "viewer-token"
    assert "portal_token" not in consume_ticket(mint_socket_ticket(identity, RELAY_SOCKET, sign_in="g1"))


def test_departed_cloud_row_with_same_label_does_not_force_local_self_label_suffix(gateway, portal):
    """When an old auto-discovered Cloud row named 'Spark' departs in the same sync that names this
    host 'Spark', retiring the departed row first prevents local from being suffixed to 'Spark 2'."""
    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m-old", "https://old-spark.example.test", name="Spark"),
    ]})
    _refresh(http)
    assert any(r.get("cloudMachineId") == "m-old" and r.get("label") == "Spark" for r in _rows(home).values())

    # Old machine departed; this host is now the Cloud machine named "Spark".
    (home / "config.yaml").write_text("webapp:\n  public_url: https://spark.example.test/\n", encoding="utf-8")
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [
        _machine("m-new", "https://spark.example.test", name="Spark"),
    ]})
    _refresh(http)
    local_row = next(r for r in http.get("/api/gateway-connections").json()["connections"] if r["id"] == "local")
    assert local_row["label"] == "Spark"
