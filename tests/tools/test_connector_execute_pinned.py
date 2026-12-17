"""A call pinned with ``@app:`` goes only to the pinned execute route, over real HTTP to a loopback fake gateway."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tools.connectors import account_pin
from tools.connectors.gateway import bridge, files
from tools.connectors.gateway.client import ConnectorClient
from tools.connectors.gateway.merge import partition_calls

SID = "sess-wire"
T_WORK = "2026-12-01T00:00:00.000Z"


class _Gateway:
    """Loopback gateway: records every request; ``answer(path, body)`` -> (status, headers, json)."""

    def __init__(self, answer):
        self.seen, self.answer = [], answer
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                gateway.seen.append((self.path, body))
                status, headers, payload = gateway.answer(self.path, body)
                data = json.dumps(payload).encode()
                self.send_response(status)
                for name, value in {"Content-Type": "application/json", **headers}.items():
                    self.send_header(name, value)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.origin = f"http://127.0.0.1:{self.server.server_address[1]}"

    def client(self):
        return ConnectorClient(endpoint_resolver=lambda: self.origin, header_provider=lambda url: {"Authorization": "Bearer t"},
                               sleep=lambda _s: None)


ENFORCED = {"x-connector-account-pin": "enforced"}


def _ok(account):
    return {"result": {"connector": "googledrive", "tool": "GOOGLEDRIVE_SEARCH", "data": {"ok": True}, "account": account}}


@pytest.fixture
def pinned(monkeypatch):
    rows = [
        {"connectionId": "ca_work", "connector": "googledrive", "alias": "work", "label": "w", "status": "active",
         "disabled": False, "updatedAt": T_WORK},
        {"connectionId": "ca_home", "connector": "googledrive", "alias": "home", "label": "h", "status": "active",
         "disabled": False, "updatedAt": "2026-12-02T00:00:00.000Z"},
    ]
    monkeypatch.setattr(account_pin, "_default_accounts", lambda: [dict(r) for r in rows])
    monkeypatch.setattr(account_pin, "current_session_id", lambda: SID)
    monkeypatch.setattr("tools.connectors.gateway.client.agent_off", lambda: frozenset())
    monkeypatch.setattr(files, "agent_off", lambda: frozenset())
    monkeypatch.setattr(files, "_FILE_INPUTS", {})
    account_pin.clear(SID)
    pin, refusal = account_pin.resolve_mention("googledrive/work")
    assert refusal is None
    account_pin.bind(SID, pin)
    yield rows
    account_pin.clear(SID)


def _run(gateway, calls):
    planned = list(partition_calls(calls).remote)
    return bridge.run_remote(planned, "call-1", availability=lambda: True, client_factory=gateway.client)


DRIVE = {"name": "connectors__googledrive__SEARCH", "arguments": {}}
SLACK = {"name": "connectors__slack__POST", "arguments": {}}


@pytest.mark.parametrize("status, headers, payload, code", [
    (200, ENFORCED, _ok("work"), None),
    (200, {}, _ok("work"), "ACCOUNT_PIN_NOT_ENFORCED"),            # gateway that ignored the pin
    (200, ENFORCED, _ok("home"), "ACCOUNT_PIN_MISMATCH"),          # ran on another account: never success
    (404, {}, {"error": {"code": "NOT_FOUND", "message": "no route"}}, "ACCOUNT_PIN_UNSUPPORTED"),
    (409, ENFORCED, {"code": "ACCOUNT_PIN_MISMATCH", "family": "product", "message": "changed"}, "ACCOUNT_PIN_MISMATCH"),
])
def test_pinned_call_is_one_request_to_the_pinned_route_and_never_falls_back(pinned, status, headers, payload, code):
    gateway = _Gateway(lambda path, body: (status, headers, payload) if path.endswith("/execute-pinned")
                       else (200, {}, _ok("work")))
    try:
        [entry] = _run(gateway, [DRIVE])
    finally:
        gateway.server.shutdown()
    assert [path for path, _ in gateway.seen] == ["/v1/connectors/execute-pinned"]  # no retry, no unpinned fallback
    body = gateway.seen[0][1]
    assert body["expectedConnectionId"] == "ca_work" and body["expectedUpdatedAt"] == T_WORK
    assert body["call"]["connector"] == "googledrive" and body["call"]["arguments"]["connector_alias"] == "work"
    assert "account" not in body["call"]
    if code is None:
        assert "error" not in entry and entry["response"] == {"ok": True}
    else:
        assert entry["error"]["code"] == code and "response" not in entry


def test_unpinned_calls_keep_the_ordinary_route_beside_a_pinned_one(pinned):
    gateway = _Gateway(lambda path, body: (200, ENFORCED if path.endswith("-pinned") else {},
                                           _ok("work" if path.endswith("-pinned") else None)))
    try:
        entries = _run(gateway, [SLACK, DRIVE, SLACK])
    finally:
        gateway.server.shutdown()
    paths = [path for path, _ in gateway.seen]
    assert paths == ["/v1/connectors/execute", "/v1/connectors/execute-pinned", "/v1/connectors/execute"]
    assert all("expectedConnectionId" not in body for path, body in gateway.seen if path.endswith("/execute"))
    assert all("error" not in entry for entry in entries)


def test_reconnect_during_schema_lookup_still_sends_the_original_binding(pinned):
    def answer(path, body):
        if path.endswith("/schemas"):
            pinned[0]["connectionId"], pinned[0]["updatedAt"] = "ca_replaced", "2026-12-09T00:00:00.000Z"
            return 200, {}, {"schemas": {"GOOGLEDRIVE_SEARCH": {"connector": "googledrive", "tool": "GOOGLEDRIVE_SEARCH",
                                                                "inputSchema": {"properties": {"q": {"type": "string"}}}}}}
        return 409, ENFORCED, {"code": "ACCOUNT_PIN_MISMATCH", "family": "product", "message": "changed"}

    gateway = _Gateway(answer)
    try:
        [entry] = _run(gateway, [{"name": "connectors__googledrive__SEARCH", "arguments": {"q": "x"}}])
    finally:
        gateway.server.shutdown()
    executes = [body for path, body in gateway.seen if path.endswith("/execute-pinned")]
    assert [p for p, _ in gateway.seen] == ["/v1/connectors/schemas", "/v1/connectors/execute-pinned"]
    assert executes[0]["expectedConnectionId"] == "ca_work" and executes[0]["expectedUpdatedAt"] == T_WORK
    assert entry["error"]["code"] == "ACCOUNT_PIN_MISMATCH"


def test_pin_without_a_usable_binding_is_not_sent(pinned):
    account_pin.bind(SID, account_pin.AppPin("googledrive", "work", "ca_work", "yesterday"))
    pinned[0]["updatedAt"] = "yesterday"  # the directory agrees, but the stamp is no ISO datetime
    gateway = _Gateway(lambda path, body: (200, ENFORCED, _ok("work")))
    try:
        [entry] = _run(gateway, [DRIVE])
    finally:
        gateway.server.shutdown()
    assert gateway.seen == [] and entry["error"]["code"] == "ACCOUNT_PIN_MISSING"
