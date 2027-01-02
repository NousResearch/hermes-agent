"""Native Desktop opens a remote ``hermes serve``'s host terminal with the connection's own credential.

The credential mints a one-use ``host-terminal`` ticket (``POST /api/webapp/socket-ticket``), and the
socket offers it as the ``hermes-gateway-ticket.`` subprotocol, so no credential rides the URL. The
standalone dashboard still mints none.
"""
import pytest
from starlette.testclient import TestClient

from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, serve_webapp
from tests.hermes_cli.test_web_host_terminal_persistence import metadata


@pytest.fixture
def serve(tmp_path, monkeypatch):
    rig = serve_webapp(tmp_path, monkeypatch)
    monkeypatch.setattr(rig.server.app.state, "ui_surface", "serve", raising=False)
    return rig


def test_serve_opens_its_host_terminal_for_a_ticket_offered_as_a_subprotocol(serve):
    response = serve.client.post("/api/webapp/socket-ticket", params={"socket": "host-terminal"}, headers=_SESSION)
    assert response.status_code == 200, response.text
    protocols = ["hermes-gateway-v1", f"hermes-gateway-ticket.{response.json()['ticket']}"]

    with TestClient(serve.host) as shells:
        with shells.websocket_connect("ws://localhost/api/host-terminal?cols=80&rows=24", subprotocols=protocols) as ws:
            # The ticket-bearing protocol is a credential: only the stable one is selected.
            assert ws.accepted_subprotocol == "hermes-gateway-v1"
            assert metadata(ws)["terminalId"]
    assert len(serve.shells) == 1


def test_the_standalone_dashboard_still_mints_no_host_terminal_ticket(serve, monkeypatch):
    monkeypatch.setattr(serve.server.app.state, "ui_surface", "dashboard", raising=False)
    response = serve.client.post("/api/webapp/socket-ticket", params={"socket": "host-terminal"}, headers=_SESSION)
    assert response.status_code == 404
