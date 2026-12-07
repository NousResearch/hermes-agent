"""Per-machine Hermes Cloud disconnect suppression and reconnect contracts (HADESK-117).

Reuses the local mock Nous Portal and gateway fixtures from ``test_cloud_machines``.
"""

from tests.hermes_cli.test_cloud_machines import (  # noqa: F401
    INSTALL,
    TEAM_A,
    _install_login,
    _machine,
    _refresh,
    _rows,
    gateway,
    portal,
)


def test_disconnecting_one_cloud_machine_suppresses_auto_discovery_and_keeps_others(gateway, portal):
    from hermes_cli import gateway_connections as store
    from hermes_cli.cloud_agents import passes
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

    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200
    assert ("user-1:o1", "m1") in passes._passes

    removed = http.delete(f"/api/gateway-connections/{by_machine['m1']['id']}")
    assert removed.status_code == 200, removed.text
    assert ("user-1:o1", "m1") not in passes._passes
    assert set(_rows(home)) == {by_machine["m2"]["id"]}

    snap = _refresh(http).json()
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
    from hermes_cli.cloud_agents import machines

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row_id = next(iter(_rows(home)))
    store.remove_connection(row_id)

    machines._listings.clear()
    machines._landed.clear()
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

    def racing_reconcile(listing, is_self, held):
        nonlocal raced
        if not raced:
            raced = True
            # Simulate a background refresh landing after reconnect read the cached entry
            # and before reconnect's reconcile acquires the registry lock.
            _refresh(http)
        return real_reconcile(listing, is_self, held)

    monkeypatch.setattr(sync, "reconcile", racing_reconcile)
    reconnected = http.post("/api/cloud/agents/m1/connect?account=user-1:o1")
    assert reconnected.status_code == 200, reconnected.text
    assert raced is True

    by_machine = {r["cloudMachineId"]: r for r in _rows(home).values()}
    assert by_machine["m1"]["url"] == "https://new-1.example.test"
    assert by_machine["m2"]["url"] == "https://new-2.example.test"
