"""On a Hermes Cloud machine every machine pass names the viewer it is for (RFC 8693 ``actor_token``):
each path that mints one hands the signed-in viewer on, and passes are cached per viewer."""

from __future__ import annotations

from types import SimpleNamespace

from tests.hermes_cli.test_cloud_machines import (
    INSTALL,
    TEAM_A,
    _jwt,
    _machine,
    _refresh,
    _rows,
    gateway,
    portal,
)

__all__ = ["gateway", "portal"]

VIEWER = "viewer-token"


def _signed_in_on_cloud(monkeypatch, app, token: str = VIEWER) -> None:
    """*app* serves a Hermes Cloud machine whose browser is signed in to the Portal."""
    from hermes_cli import hosting

    monkeypatch.setattr(hosting, "on_hermes_cloud_machine", lambda: True)

    @app.middleware("http")
    async def signed_in(request, call_next):
        request.state.session = SimpleNamespace(access_token=token, provider="nous")
        return await call_next(request)


def _exchanges(server, machine_id: str) -> list[dict]:
    return [s["form"] for s in server.seen if s["form"].get("audience") == f"agent:{machine_id}"]


def test_the_token_route_mints_for_the_signed_in_viewer(gateway, portal, monkeypatch):
    (http, _home), (server, _url) = gateway, portal
    _signed_in_on_cloud(monkeypatch, http.app)
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    assert http.post("/api/cloud/agents/m1/token?account=user-1:o1").status_code == 200
    assert _exchanges(server, "m1")[-1]["actor_token"] == VIEWER


def test_the_gateway_test_button_mints_for_the_signed_in_viewer(gateway, portal, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hermes_cli import gateway_connections_probe as probe
    from hermes_cli.web_routers import gateway_connections

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    app = FastAPI()
    app.include_router(gateway_connections.router)
    _signed_in_on_cloud(monkeypatch, app)
    asked: list[str] = []

    def resolve(connection_id, *, rejected_token="", background=False, actor_token=""):
        asked.append(actor_token)
        return "https://one.example.test", {"Authorization": "Bearer pass"}

    async def probed(*_target):
        return {"ok": True}

    monkeypatch.setattr(probe.reach, "resolve_target", resolve)
    monkeypatch.setattr(probe, "_probe", probed)
    row = next(iter(_rows(home).values()))
    assert TestClient(app).post(f"/api/gateway-connections/{row['id']}/test").json() == {"ok": True}
    assert asked == [VIEWER]


def test_a_refreshed_sign_in_of_the_same_viewer_reuses_its_pass(gateway, portal):
    """The per-viewer slot is the viewer's ``sub``, so a refreshed access token is the same viewer."""
    import asyncio

    from hermes_cli import webapp_relay_target as relay

    (http, home), (server, _url) = gateway, portal
    server.listings[INSTALL] = (200, {"org": TEAM_A, "agents": [_machine("m1", "https://one.example.test")]})
    _refresh(http)
    row = next(iter(_rows(home).values()))
    before = asyncio.run(relay.resolve_target(row["id"], actor_token=_jwt({"sub": "user-1", "iat": 1})))
    after = asyncio.run(relay.resolve_target(row["id"], actor_token=_jwt({"sub": "user-1", "iat": 2})))
    assert after.bearer == before.bearer and len(_exchanges(server, "m1")) == 1


def test_forgetting_a_machine_drops_its_per_viewer_passes_only(gateway):
    from hermes_cli.cloud_agents import state
    from hermes_cli.cloud_agents.state import MachinePass

    held = MachinePass("p", 2**31, "")
    for slot in ("m1", "m1#user-1", "m1#user-2", "m10#user-1"):
        state.store.store_pass("acct", slot, held)
    state.store.forget_machine("acct", "m1")
    assert [s for s in ("m1", "m1#user-1", "m1#user-2", "m10#user-1") if state.store.get_pass("acct", s)] == [
        "m10#user-1"]


def _oauth_row() -> str:
    from hermes_cli import gateway_connections as store

    saved, _registry = store.save_connection(
        {"kind": "remote", "label": "M", "url": "https://m.example.test", "authMode": "oauth"})
    return saved["id"]


def _answers(*codes: int):
    """Stand-in ticket posts: answers each status in turn, the last with a ticket."""
    queue = list(codes)

    def post(*_args, **_kwargs):
        code = queue.pop(0)
        return SimpleNamespace(status_code=code, json=lambda: {"ticket": "t"} if code == 200 else {})

    return post


def test_the_far_machines_socket_and_plugin_tickets_are_minted_for_the_viewer_and_retried_for_them(gateway, monkeypatch):
    from hermes_cli import gateway_connections_reach as reach
    from hermes_cli.cloud_agents import passes

    asked: list[str] = []

    def target(_entry, rejected_token="", background=False, actor_token=""):
        asked.append(actor_token)
        return "https://m.example.test", {"Authorization": f"Bearer pass-{len(asked)}"}

    monkeypatch.setattr(passes, "target", target)
    connection_id = _oauth_row()
    monkeypatch.setattr(reach, "_post_ticket", _answers(401, 200))
    assert reach.mint_ws_ticket(connection_id, actor_token=VIEWER) == "t"
    monkeypatch.setattr(reach, "_post_plugin_ticket", _answers(401, 200))
    assert reach.mint_plugin_ws_ticket(connection_id, "kanban", actor_token=VIEWER) == "t"
    assert asked == [VIEWER] * 4


def test_a_relayed_targets_socket_credentials_are_minted_for_its_viewer(monkeypatch):
    from hermes_cli import webapp_relay_target as relay

    asked: list[str] = []

    def mint_ws(_connection_id, *, for_base_url=None, actor_token=""):
        asked.append(actor_token)
        return "t"

    def mint_plugin(_connection_id, _plugin, *, profile=None, for_base_url=None, actor_token=""):
        asked.append(actor_token)
        return "t"

    monkeypatch.setattr(relay.reach, "mint_ws_ticket", mint_ws)
    monkeypatch.setattr(relay.reach, "mint_plugin_ws_ticket", mint_plugin)
    target = relay.Target("cid", "M", "https://m.example.test", {"Authorization": "Bearer p"}, actor_token=VIEWER)
    assert relay._socket_credential(target, "/api/ws") == ("ticket", "t")
    assert relay._plugin_socket_credential(target, "kanban") == ("subprotocol", "t")
    assert asked == [VIEWER, VIEWER]
