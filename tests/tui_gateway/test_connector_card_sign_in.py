"""An MCP sign-in started from the chat card finishes for a client on another machine (#175875).

Real wire: a bearer-gated HTTP MCP server and an OAuth server (registration, authorize, token), the real
``manage_connections`` card operation, and the RPCs a remote client calls. Only the browser is simulated:
it opens the link and hands back where the provider sent it, so a redirect to the gateway's own loopback
would arrive nowhere.
"""

import json
import sys
import threading
import time
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, RunningFakeOAuthServer, reset_mcp_state
from tests.tui_gateway import test_connector_operation_rpc as operation_rpc
from tests.waiting import wait_until
from tools.connectors import live
from tools.connectors.contract import TargetState
from tools.connectors.run import respond
from tools.connectors.tool import manage_connections
from tui_gateway import server

SID = operation_rpc.SID
card_client = operation_rpc.owned  # the fixture: a client that owns the chat, and one that does not

pytestmark = pytest.mark.skipif(not sys.platform.startswith("linux"), reason="loopback HTTP fixtures; Linux lane")


@pytest.fixture(autouse=True)
def _own_home(monkeypatch):
    # The server module keeps the home it was imported under; a gateway process has only the one.
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(server, "_hermes_home", get_hermes_home())


CLIENT = "http://127.0.0.1:45991/callback"  # a listener on the client's machine: nothing answers it here
PUBLIC = "https://agent.example/hermes"


def _call(client, method, **params):
    before = len(client.frames)
    reply = server.dispatch({"jsonrpc": "2.0", "id": 7, "method": method, "params": params}, client.transport)
    if reply is None:
        wait_until(lambda: any(f.get("id") == 7 for f in client.frames[before:]), timeout=60, what=f"{method} reply")
        reply = next(f for f in client.frames[before:] if f.get("id") == 7)
    return reply


class OpenCard:
    """An install card waiting for its browser sign-in, and the client that answers it."""

    def __init__(self, client, oauth):
        self.client, self.oauth, self.result = client, oauth, {}
        self.op = None

    @property
    def row(self):
        return self.op.targets[0]

    def sign_in(self, client=None, **params):
        return _call(client or self.client, "connection.sign_in", op_id=self.op.op_id, name="reports",
                     owner={"type": "session", "session_id": SID}, **params)

    def browse(self, url):
        """Where the provider sends the browser: ``(address, query)``."""
        sent_to = httpx.get(url, follow_redirects=False).headers["location"]
        return sent_to.partition("?")[0], {k: v[0] for k, v in parse_qs(urlsplit(sent_to).query).items()}

    def relay(self, flow_id, query, *, name="reports", **params):
        reply = _call(self.client, "mcp.servers.oauth.callback", session_id=flow_id, name=name, **{**query, **params})
        return reply.get("result") or reply["error"]


@contextmanager
def _open_card(client):
    with reset_mcp_state(), RunningFakeHttpMcpServer() as mcp_srv, RunningFakeOAuthServer() as oauth:
        oauth.config.resource_url = mcp_srv.url
        mcp_srv.faults.require_bearer = oauth.config.access_token
        mcp_srv.faults.resource_metadata_url = oauth.protected_resource_metadata_url
        card = OpenCard(client, oauth)

        def show(request):
            card.op = live.get(SID, request["op_id"])

        def run():
            with patch("tools.connectors.run.WATCH_INTERVAL_SECONDS", 0.05):
                card.result = json.loads(manage_connections(
                    {"action": "install", "connectors": [
                        {"name": "reports", "mcp": True, "url": mcp_srv.url, "auth": "oauth"}]},
                    connection_callback=show, session_id=SID, tool_call_id="call-1"))

        turn = threading.Thread(target=run, daemon=True)
        turn.start()
        wait_until(lambda: card.op is not None, timeout=30, what="card opened")
        respond(card.op, json.dumps({"targets": [{"name": "reports", "status": "approved"}]}))
        wait_until(lambda: card.row.connect_url, timeout=60, what="first link")
        card.finish = lambda: turn.join(60)
        try:
            yield card
        finally:
            if card.op is not None and not card.op.settled:
                respond(card.op, json.dumps({"targets": [{"name": "reports", "status": "skipped"}]}))
            turn.join(60)


def _servers():
    from hermes_cli.config import load_config

    return load_config().get("mcp_servers") or {}


def test_a_remote_client_finishes_the_cards_sign_in_through_its_own_listener(card_client):
    client, stranger, _ = card_client
    with _open_card(client) as card:
        first = card.row.connect_url
        reply = card.sign_in(client_redirect_uri=CLIENT)
        assert "result" in reply, reply
        link, flow_id = reply["result"]["connect_url"], reply["result"]["flow_id"]
        assert card.row.connect_url == link and card.row.state == TargetState.initiated
        address, query = card.browse(link)
        assert address == CLIENT

        # Refused: the link this one replaced, another state, another server, another agent, another client's session.
        _, stale = card.browse(first)
        assert card.relay(flow_id, stale)["ok"] is False
        assert card.relay(flow_id, query, state="guessed")["ok"] is False
        assert card.relay(flow_id, query, name="other")["ok"] is False
        from hermes_constants import get_hermes_home
        (get_hermes_home() / "profiles" / "work").mkdir(parents=True)
        assert card.relay(flow_id, query, profile="work").get("ok") is not True
        assert "error" in card.sign_in(stranger, client_redirect_uri=CLIENT)
        assert card.row.state == TargetState.initiated and "reports" not in _servers()

        accepted = card.relay(flow_id, query)
        assert accepted["ok"] is True, accepted
        assert card.relay(flow_id, query)["ok"] is False  # used once
        card.finish()
    (row,) = card.result["targets"]
    assert row["state"] == "connected" and row["tool_count"] >= 1
    assert _servers()["reports"]["auth"] == "oauth"
    told = json.dumps(card.result)
    assert not any(secret in told for secret in (flow_id, query["state"], query["code"], card.oauth.config.access_token))


def _browser_socket(host, app, scheme="ws", **scope):
    """The chat WebSocket of a browser that has the Webapp open at ``host``."""
    from starlette.websockets import WebSocket

    return WebSocket({"type": "websocket", "scheme": scheme, "path": "/api/ws", "root_path": "", "query_string": b"",
                      "headers": [(b"host", host.encode())], "app": app, **scope}, None, None)


@pytest.mark.parametrize("host, public, returns_to", [
    ("localhost:19120", "", "http://localhost:19120"),  # an SSH forward, or the same machine: nobody can tell
    ("127.0.0.1:9120", "", "http://127.0.0.1:9120"),
    ("192.168.1.20:9120", "", "http://192.168.1.20:9120"),
    ("localhost:19120", PUBLIC, PUBLIC),
])
def test_a_browser_finishes_the_cards_sign_in_where_the_connections_page_would(
        card_client, monkeypatch, host, public, returns_to):
    from starlette.requests import Request
    from starlette.testclient import TestClient

    from hermes_cli import web_server
    from hermes_cli.web_routers.mcp import _mcp_oauth_callback_url

    client, _, _ = card_client
    monkeypatch.setattr(web_server.app.state, "listener_public_url", public, raising=False)
    socket = _browser_socket(host, web_server.app)
    monkeypatch.setattr(type(client.transport), "ws", socket, raising=False)
    web = TestClient(web_server.app)
    with _open_card(client) as card:
        reply = card.sign_in()
        assert "result" in reply, reply
        address, query = card.browse(reply["result"]["connect_url"])
        route = "/api/mcp/oauth/callback/reports"
        assert address == f"{returns_to}{route}"
        assert address == _mcp_oauth_callback_url(Request({**socket.scope, "type": "http", "scheme": "http"}), "reports")
        assert web.get(route, params={**query, "state": "guessed"}).status_code == 404
        assert web.get("/api/mcp/oauth/callback/other", params=query).status_code == 404
        assert web.get(route, params=query).status_code == 200
        assert web.get(route, params=query).status_code in (404, 409)
        card.finish()
    assert card.result["targets"][0]["state"] == "connected"


def test_a_relayed_chat_returns_to_the_relaying_server_never_to_the_loopback_hop():
    from tui_gateway.connector_refusals import socket_browser_base

    app = SimpleNamespace(state=SimpleNamespace(listener_public_url=""))
    hop = "127.0.0.1:41000"
    assert socket_browser_base(_browser_socket(hop, app, **{"hermes.browser_base": "http://localhost:19120"})) == \
        "http://localhost:19120"
    assert socket_browser_base(_browser_socket(hop, app, **{"hermes.browser_base": ""})) == ""
    assert socket_browser_base(_browser_socket("agent.example", app, "wss")) == "https://agent.example"
    assert socket_browser_base(None) == ""


def test_the_redirect_address_is_only_a_loopback_listener_or_the_configured_address(card_client, monkeypatch):
    from hermes_cli import web_server

    client, _, _ = card_client
    monkeypatch.setattr(web_server.app.state, "listener_public_url", "", raising=False)
    with _open_card(client) as card:
        link = card.row.connect_url
        for address in ("https://evil.example/callback", "http://192.168.1.9:4000/callback", "http://a@127.0.0.1:9/callback"):
            assert card.sign_in(client_redirect_uri=address)["error"]["data"]["reason"] == "INVALID_PARAMS"
        assert card.sign_in()["error"]["data"]["reason"] == "NO_PUBLIC_ADDRESS"
        # A refusal leaves the open link working.
        assert card.row.connect_url == link and card.row.state == TargetState.initiated
    # The model has no field for it.
    told = json.loads(manage_connections({"action": "install", "connectors": [
        {"name": "x", "mcp": True, "url": "https://mcp.example/mcp", "client_redirect_uri": CLIENT}]}))
    assert "unknown target field" in told["error"]


def test_a_sign_in_the_user_skipped_or_declined_says_so_and_can_be_retried(card_client):
    client, _, _ = card_client
    with _open_card(client) as card:
        reply = card.sign_in(client_redirect_uri=CLIENT)["result"]
        _, query = card.browse(reply["connect_url"])
        denied = card.relay(reply["flow_id"], {"state": query["state"], "error": "access_denied"})
        assert denied["ok"] is True, denied
        wait_until(lambda: card.row.state == TargetState.failed, timeout=30, what="the row failed")
        assert "access_denied" in card.row.detail
        assert "error" in card.sign_in(client_redirect_uri=CLIENT)  # Try again mints first

        respond(card.op, json.dumps({"targets": [{"name": "reports", "status": "approved"}]}))
        wait_until(lambda: card.row.state == TargetState.initiated and card.row.connect_url, timeout=60, what="retry link")
        reply = card.sign_in(client_redirect_uri=CLIENT)["result"]
        _, query = card.browse(reply["connect_url"])
        respond(card.op, json.dumps({"targets": [{"name": "reports", "status": "skipped"}]}))
        assert card.relay(reply["flow_id"], query)["ok"] is False
        card.finish()
    assert card.result["targets"][0]["state"] == "skipped"
    assert "reports" not in _servers()


@pytest.mark.parametrize("state, detail, by, told", [
    ("failed", "The server refused the sign-in.", "deadline", "The server refused the sign-in."),
    ("initiated", "Updates existing server 'reports'", "deadline", "The sign-in was not finished in time."),
    ("pending", "Updates existing server 'reports'", "continue", ""),
])
def test_a_settled_card_keeps_why_a_server_is_not_connected(state, detail, by, told):
    from tools.connectors.contract import SettleReason
    from tools.connectors.operation import ConnectionOperation, Target

    target = Target("reports", "mcp", "install", state=TargetState(state), detail=detail,
                    connect_url="https://idp.example/authorize" if state == "initiated" else None)
    operation = ConnectionOperation([target])
    operation.settle(SettleReason(by), now=time.time())
    row = operation.snapshot()["targets"][0]
    assert row["state"] == "not_connected" and row.get("detail", "") == told


def test_the_listener_names_its_own_configured_address(monkeypatch):
    from gateway.run_api import GatewayDashboardMount

    monkeypatch.setattr("hermes_cli.dashboard_auth.prefix._load_dashboard_section",
                        lambda: {"public_url": "https://private.example"})
    webapp = GatewayDashboardMount(None, SimpleNamespace(webapp=SimpleNamespace(public_url=PUBLIC)))
    unset = GatewayDashboardMount(None, SimpleNamespace(webapp=SimpleNamespace(public_url="")))
    private = GatewayDashboardMount(None, SimpleNamespace(webapp=None))
    assert (webapp.public_url, unset.public_url, private.public_url) == (PUBLIC, "", "https://private.example")


def test_a_web_server_beside_the_gateway_passes_the_redirect_on_to_it(monkeypatch):
    """``hermes serve`` is the public address, but the card's sign-in runs in the gateway process."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    from starlette.testclient import TestClient

    from hermes_cli import web_server

    asked = []

    class Gateway(BaseHTTPRequestHandler):
        def do_GET(self):
            asked.append(self.path)
            self.send_response(200 if self.server.state in self.path else 404)
            self.end_headers()
            self.wfile.write(b"answered by the gateway")

        def log_message(self, *args):
            pass

    from hermes_constants import get_process_hermes_home

    own, other = get_process_hermes_home(), get_process_hermes_home() / "profiles" / "other"
    gateways = {}
    for home, state in ((own, "state=mine"), (other, "state=theirs")):
        gateways[home] = HTTPServer(("127.0.0.1", 0), Gateway)
        gateways[home].state = state
        threading.Thread(target=gateways[home].serve_forever, daemon=True).start()
    monkeypatch.setattr("hermes_cli.gateway_runtime.discover_gateway_endpoint", lambda home, **_: SimpleNamespace(
        endpoint=SimpleNamespace(api_origin=f"http://127.0.0.1:{gateways[home].server_port}")))
    monkeypatch.setattr(web_server.app.state, "gateway_runner", None, raising=False)
    monkeypatch.setattr(web_server.app.state, "session_relay", SimpleNamespace(homes={other}), raising=False)
    web, route = TestClient(web_server.app), "/api/mcp/oauth/callback/reports"
    try:
        reply = web.get(route, params={"code": "c1", "state": "mine"})
        assert (reply.status_code, reply.text) == (200, "answered by the gateway")
        assert asked == [f"{route}?code=c1&state=mine"]
        # A chat of a profile with its own gateway.
        assert web.get(route, params={"code": "c1", "state": "theirs"}).status_code == 200
        assert web.get(route, params={"code": "c1", "state": "guessed"}).status_code == 404
        # The gateway itself has nobody to pass it on to.
        before = len(asked)
        monkeypatch.setattr(web_server.app.state, "gateway_runner", object())
        assert web.get(route, params={"code": "c1", "state": "mine"}).status_code == 404
        assert len(asked) == before
    finally:
        for gateway in gateways.values():
            gateway.shutdown()
            gateway.server_close()
