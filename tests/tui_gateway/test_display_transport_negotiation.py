"""Native-screen clients negotiate before a WebSocket can wait on the wrong protocol."""
from hermes_cli.dashboard_auth import ws_tickets

def _rpc(server, method, params):
    return server.handle_request({"jsonrpc":"2.0", "id":7, "method":method, "params":params})

def test_native_transport_refuses_old_client_before_minting_a_ticket(monkeypatch):
    from bots.desktop import native, runtime
    from tui_gateway import server
    monkeypatch.setattr(native, "running", lambda: True)
    monkeypatch.setattr(native, "desktop_mode", lambda: False)
    from dataclasses import replace
    base = runtime.status()
    monkeypatch.setattr(runtime, "status", lambda: replace(base, transport=native.TRANSPORT, supported=True, installed=True, running=True))
    status = _rpc(server, "display.status", {})["result"]
    assert status["transport_negotiation"] is True
    refused = _rpc(server, "display.observe", {})
    assert refused["error"]["data"]["code"] == "unsupported_display_transport"
    assert "updated Hermes Desktop" in refused["error"]["message"]
    assert "result" not in refused
    observed = _rpc(server, "display.observe", {"supported_transports": ["rfb", "native-window-v1"]})["result"]
    assert observed["transport"] == "native-window-v1"
    ticket = ws_tickets.consume_ticket(observed["ticket"])
    assert ticket["transport"] == "native-window-v1"


def test_main_desktop_serves_unmodified_rfb_clients(monkeypatch):
    from dataclasses import replace
    from bots.desktop import native, runtime
    from tui_gateway import server
    base = runtime.status()
    monkeypatch.setattr(native, 'running', lambda: True)
    monkeypatch.setattr(native, 'desktop_mode', lambda: True)
    monkeypatch.setattr(runtime, 'status', lambda: replace(base, transport='rfb', geometry='1600x900', supported=True, installed=True, running=True))
    old = _rpc(server, 'display.observe', {})['result']
    assert old['transport'] == 'rfb'
    assert ws_tickets.consume_ticket(old['ticket'])['transport'] == 'native-rfb-v1'
    new = _rpc(server, 'display.observe', {'supported_transports':['rfb',native.TRANSPORT]})['result']
    assert new['transport'] == native.TRANSPORT
    assert ws_tickets.consume_ticket(new['ticket'])['transport'] == native.TRANSPORT
