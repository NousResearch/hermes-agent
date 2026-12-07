"""A connection one signed-in person saves on a shared Webapp is theirs alone.

Two people signed in to one gateway's Webapp (a password login and an OAuth login, two dashboard
principals) through the real app and routes. What one saves, the other cannot list, reach, relay to,
edit, pick or delete: every route answers its id exactly as an unknown id. A row nobody owns (saved
without dashboard auth, by native Desktop or by the machine sync) stays everyone's, and without
dashboard auth a save records no owner.
"""
from __future__ import annotations

import json

import httpx
import pytest
from starlette.websockets import WebSocketDisconnect

from hermes_cli import gateway_connections as store
from hermes_cli import gateway_connections_oauth as oauth
from hermes_cli.dashboard_auth.principal import acting_as
from tests.hermes_cli import test_webapp_gated_sign_out as webapp_gate
from tests.hermes_cli.test_gateway_connections_oauth import REMOTE, FakeRemote
from tests.hermes_cli.test_webapp_gated_sign_out import _sign_in_with_oauth, _sign_in_with_password

gated = webapp_gate.gated  # the Webapp behind the sign-in gate (a password and an OAuth provider)

ORIGIN = {"Origin": "http://hermes.lan:9120"}
SECRET = "alice-personal-secret-XYZ123"

# (method, path suffix after /api/gateway-connections/<id>, json body)
_BY_ID = (
    ("DELETE", "", None),
    ("POST", "/primary", None),
    ("POST", "/test", None),
    ("GET", "/oauth", None),
    ("POST", "/oauth/start", {}),
    ("DELETE", "/oauth", None),
    ("GET", "/ssh", None),
    ("POST", "/ssh", None),
)


def _ids(client) -> list[str]:
    listed = client.get("/api/gateway-connections")
    assert listed.status_code == 200, listed.text
    return [c["id"] for c in listed.json()["connections"]]


def _socket_close(client, row_id: str) -> int:
    ticket = client.post("/api/webapp/socket-ticket?socket=relay")
    assert ticket.status_code == 200, ticket.text
    url = f"ws://hermes.lan:9120/api/relay/{row_id}/api/ws?relay_ticket={ticket.json()['ticket']}"
    with pytest.raises(WebSocketDisconnect) as closed, client.websocket_connect(url, headers=ORIGIN):
        pass
    return closed.value.code


def _same_answer(hidden, unknown, row_id: str) -> None:
    assert hidden.status_code == unknown.status_code, (hidden.text, unknown.text)
    assert hidden.text.replace(row_id, "X") == unknown.text.replace("no-such-row", "X")


def test_a_connection_one_person_saves_is_answered_to_another_as_no_such_connection(gated):
    alice, bob = gated.browser(), gated.browser()
    for client in (alice, bob):
        client.headers.update(ORIGIN)
    _sign_in_with_password(alice)
    _sign_in_with_oauth(bob)

    saved = alice.post("/api/gateway-connections", json={
        "kind": "remote", "label": "Alice home", "url": "http://127.0.0.1:1", "token": SECRET,
        "savedBy": "stub||stub-user-1"})  # a client never names the owner
    assert saved.status_code == 200, saved.text
    row = saved.json()["connection"]["id"]
    assert row in _ids(alice) and row not in _ids(bob)

    for method, suffix, body in _BY_ID:
        hidden = bob.request(method, f"/api/gateway-connections/{row}{suffix}", json=body)
        unknown = bob.request(method, f"/api/gateway-connections/no-such-row{suffix}", json=body)
        _same_answer(hidden, unknown, row)
    for path, body in (("/api/gateway-connections/last-used", {"id": row}),
                       ("/api/gateway-connections", {"id": row, "kind": "remote", "label": "Mine now",
                                                     "url": "http://127.0.0.1:1", "token": "bob"})):
        unknown = {**body, "id": "no-such-row"}
        _same_answer(bob.post(path, json=body), bob.post(path, json=unknown), row)
    _same_answer(bob.get(f"/api/relay/{row}/api/status"), bob.get("/api/relay/no-such-row/api/status"), row)
    assert _socket_close(bob, row) == _socket_close(bob, "no-such-row")

    # Alice's row is untouched: hers, with her credential, still her primary pick.
    assert alice.post(f"/api/gateway-connections/{row}/primary").status_code == 200
    stored = json.loads((gated.server.app.state.webapp_home / "gateway-connections.json").read_text())
    mine = next(c for c in stored["connections"] if c["id"] == row)
    assert mine["label"] == "Alice home" and mine["token"]["value"] == SECRET
    assert mine["savedBy"] == "basic||owner" and stored["primary"] == row
    assert bob.get("/api/gateway-connections").json()["primary"] == "local"

    # A row nobody owns (as native Desktop or the machine sync writes one) is still everyone's.
    stored["connections"].append({"id": "team-box", "kind": "remote", "label": "Team box",
                                  "url": "http://10.9.9.8:9119", "authMode": "token",
                                  "token": {"encoding": "plain", "value": "team-token-1"}})
    (gated.server.app.state.webapp_home / "gateway-connections.json").write_text(json.dumps(stored))
    assert "team-box" in _ids(alice) and "team-box" in _ids(bob)
    assert bob.post("/api/gateway-connections/team-box/primary").status_code == 200
    assert row in _ids(alice)


def test_without_dashboard_auth_a_save_records_no_owner_and_every_row_is_listed(tmp_path, monkeypatch):
    from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, serve_webapp

    webapp = serve_webapp(tmp_path, monkeypatch)
    client = webapp.client
    client.headers.update(_SESSION)
    saved = client.post("/api/gateway-connections", json={
        "kind": "remote", "label": "Home", "url": "http://10.9.9.9:9119", "token": SECRET})
    assert saved.status_code == 200, saved.text
    stored = json.loads((tmp_path / ".hermes" / "gateway-connections.json").read_text())
    assert all("savedBy" not in c for c in stored["connections"])
    assert _ids(client) == ["local", "home"]
    assert client.delete("/api/gateway-connections/home").status_code == 200


@pytest.fixture
def signed_in_pair(gated, monkeypatch):
    """Alice and Bob signed in to one gated Webapp, Alice holding a private OAuth row at a stand-in
    remote that enforces the native PKCE flow."""
    fake = FakeRemote()
    monkeypatch.setattr(oauth, "_client", lambda: httpx.Client(transport=httpx.MockTransport(fake.handle)))
    monkeypatch.setattr(oauth, "_flights", {})
    alice, bob = gated.browser(), gated.browser()
    for client in (alice, bob):
        client.headers.update(ORIGIN)
    _sign_in_with_password(alice)
    _sign_in_with_oauth(bob)
    saved = alice.post("/api/gateway-connections", json={
        "kind": "remote", "label": "Alice oauth", "url": REMOTE, "authMode": "oauth"})
    assert saved.status_code == 200, saved.text
    return fake, alice, bob, saved.json()["connection"]["id"]


def _start(fake, client, row):
    started = client.post(f"/api/gateway-connections/{row}/oauth/start", json={})
    assert started.status_code == 200, started.text
    code, state = fake.issue_code(started.json()["authorizeUrl"])
    return f"{oauth.CALLBACK_PATH}?code={code}&state={state}"


def test_the_owner_finishes_a_private_rows_sign_in_through_the_public_redirect(signed_in_pair):
    fake, alice, _bob, row = signed_in_pair
    # The redirect path is public (no session reaches it): the sign-in completes as its starter.
    page = alice.get(_start(fake, alice, row))
    assert page.status_code == 200, page.text
    status = alice.get(f"/api/gateway-connections/{row}/oauth").json()
    assert status["signedIn"] and not status["pending"]


def test_another_persons_requests_on_a_private_row_leave_its_pending_sign_in_usable(signed_in_pair):
    fake, alice, bob, row = signed_in_pair
    callback = _start(fake, alice, row)
    _same_answer(bob.delete(f"/api/gateway-connections/{row}/oauth"),
                 bob.delete("/api/gateway-connections/no-such-row/oauth"), row)
    pasted = bob.post(f"/api/gateway-connections/{row}/oauth/complete",
                      json={"url": f"http://127.0.0.1:9120{callback}"})
    assert pasted.status_code != 200
    assert alice.get(f"/api/gateway-connections/{row}/oauth").json()["pending"]
    assert alice.get(callback).status_code == 200
    assert alice.get(f"/api/gateway-connections/{row}/oauth").json()["signedIn"]


def test_a_launch_choice_lands_exactly_as_named_whatever_another_person_picked(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with acting_as("basic||alice"):
        hers, _ = store.save_connection({"kind": "remote", "label": "Alice home", "url": "http://10.1.1.1:9119",
                                         "token": "a-token"})
        store.set_last_used(hers["id"])
    with acting_as("basic||bob"):
        his, _ = store.save_connection({"kind": "remote", "label": "Bob home", "url": "http://10.1.1.2:9119",
                                        "token": "b-token"})
        store.set_primary(his["id"])
        assert store.read_registry()["lastUsed"] == his["id"]  # hers reads as his primary
        store.set_last_used(his["id"])  # ...and he opens that same row explicitly
    stored = json.loads(store.store_path().read_text())
    assert (stored["primary"], stored["lastUsed"]) == (his["id"], his["id"])
    with acting_as("basic||bob"):
        store.set_primary("local")
    assert json.loads(store.store_path().read_text())["primary"] == "local"


def test_a_sign_in_kept_for_an_unsaved_address_is_never_adopted_by_a_private_row(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    url = "http://10.1.1.3:9119"
    # Native Desktop signed in before any row named this address.
    store.tokens_path().write_text(json.dumps({"version": 1, "revision": 1, "tokens": {}, "undecrypted": {},
                                               "unbound": {url: {"accessToken": "desktop-at"}}}))
    with acting_as("basic||bob"):
        his, _ = store.save_connection({"kind": "remote", "label": "Bob box", "url": url, "authMode": "oauth"})
        assert store.read_tokens(his["id"]) is None
    shared, _ = store.save_connection({"kind": "remote", "label": "Team box", "url": url, "authMode": "oauth"})
    assert store.read_tokens(shared["id"])["accessToken"] == "desktop-at"
