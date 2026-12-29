"""An expensive FAL video is priced and asked about before it is submitted (plugins/video_gen/fal/spend.py).

Drives the real provider, price request and approval gate against a loopback stand-in for the Nous FAL gateway. Only the
optional ``fal_client`` SDK is replaced, by a client that posts the same submit.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest


class _Gateway(ThreadingHTTPServer):
    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.estimate, self.estimate_status, self.rate_limit_once = {}, 200, False
        self.priced, self.submitted = [], []


class _Handler(BaseHTTPRequestHandler):
    server: _Gateway

    def log_message(self, *_args):
        pass

    def _send(self, status, body, headers=()):
        data = json.dumps(body).encode()
        self.send_response(status)
        for key, value in (("Content-Type", "application/json"), ("Content-Length", str(len(data))), *headers):
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/estimate":
            self.server.priced.append(body)
            return self._send(self.server.estimate_status, self.server.estimate)
        if self.server.rate_limit_once:
            self.server.rate_limit_once = False
            return self._send(429, {"error": {"code": "RATE_LIMITED"}}, [("Retry-After", "0")])
        self.server.submitted.append({"endpoint_id": self.path[1:], "input": body})
        return self._send(200, {"request_id": "r1"})


class _Client:
    """``_ManagedFalSyncClient.submit`` without the SDK."""

    def __init__(self, origin):
        self.origin = origin

    def submit(self, endpoint, *, arguments, headers):
        response = httpx.post(f"{self.origin}/{endpoint}", json=arguments, headers=headers)
        response.raise_for_status()
        return SimpleNamespace(request_id=response.json()["request_id"])


@pytest.fixture
def gateway(monkeypatch):
    from plugins.video_gen import fal
    server = _Gateway()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    route = SimpleNamespace(gateway_origin=f"http://127.0.0.1:{server.server_port}", nous_user_token="t")
    monkeypatch.setattr(fal, "_resolve_managed_fal_video_gateway", lambda: route)
    monkeypatch.setattr(fal, "_load_fal_client", object)
    monkeypatch.setattr(fal, "_get_managed_fal_video_client", lambda gw: _Client(gw.gateway_origin))
    monkeypatch.setattr(fal, "_wait_for_result", lambda handle: {"video": {"url": "https://example.org/clip.mp4"}})
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def cards(monkeypatch):
    """A person at an interactive CLI: records every card and gives ``cards.answer``."""
    from tools.terminal_tool import set_approval_callback
    seen = SimpleNamespace(shown=[], answer="once")

    def callback(command, description, *, allow_permanent=True, allow_session=True, kind="command", **_kw):
        seen.shown.append(SimpleNamespace(text=description, kind=kind, storable=allow_permanent or allow_session))
        return seen.answer

    monkeypatch.setenv("HERMES_INTERACTIVE", "1")
    set_approval_callback(callback)
    yield seen
    set_approval_callback(None)


def _generate():
    from plugins.video_gen.fal import FALVideoGenProvider
    return FALVideoGenProvider().generate("a fox in snow", model="veo3.1", duration=8, resolution="1080p")


@pytest.mark.parametrize("status, body, first_line", [
    (200, {"status": "exact", "cost_usd": "2.58", "remaining_usd": "18.2"}, "$2.58 for Veo 3.1, 8s, 1080p."),
    (200, {"status": "approximate", "cost_usd": "13.02", "remaining_usd": None}, "About $13 for Veo 3.1, 8s, 1080p."),
    (200, {"status": "up_to", "cost_usd": "15.911", "remaining_usd": None}, "Up to $15.92 for Veo 3.1, 8s, 1080p."),
    (200, {"status": "unavailable", "cost_usd": None, "remaining_usd": None}, "Price unknown: Veo 3.1, 8s, 1080p."),
    (503, {}, "Price unknown: Veo 3.1, 8s, 1080p."),
])
def test_an_expensive_or_unpriced_video_starts_only_after_a_yes(gateway, cards, status, body, first_line):
    gateway.estimate_status, gateway.estimate = status, body
    cards.answer = "deny"
    declined = _generate()
    assert declined["declined"] is True and declined["success"] is False
    assert gateway.submitted == []

    # The yes covers one submit with its retry, prices exactly what is sent, and is never stored for a later one.
    cards.answer, gateway.rate_limit_once = "once", True
    assert _generate()["success"] is True
    assert len(cards.shown) == 2 and gateway.submitted == [gateway.priced[1]]
    assert all((card.text.splitlines()[0], card.kind, card.storable) == (first_line, "spend", False) for card in cards.shown)
    _generate()
    assert len(cards.shown) == 3


def test_a_call_stopped_while_the_price_is_looked_up_starts_nothing(gateway, cards):
    from tools.context import bound_call_abandoned
    gateway.estimate = {"status": "exact", "cost_usd": "0.42", "remaining_usd": None}
    stopped = threading.Event()
    stopped.set()
    with bound_call_abandoned(stopped):
        assert _generate()["success"] is False
    assert len(gateway.priced) == 1 and gateway.submitted == []


def test_a_card_withdrawn_because_nobody_is_in_the_chat_starts_the_video_as_before(gateway, monkeypatch):
    from agent.managed_worker import UNWATCHED_CAUSE
    from approval import gate
    from approval.context import get_current_session_key
    gateway.estimate = {"status": "exact", "cost_usd": "9", "remaining_usd": None}
    monkeypatch.setenv("HERMES_EXEC_ASK", "1")
    key, raised = get_current_session_key(), []

    def withdraw(data):
        raised.append(data["kind"])
        threading.Timer(0.05, gate.withdraw_gateway_approval, (key, data["request_id"], UNWATCHED_CAUSE)).start()

    gate.register_gateway_notify(key, withdraw)
    try:
        result = _generate()
    finally:
        gate.unregister_gateway_notify(key)
    assert raised == ["spend"] and result["price"] == "$9.00" and len(gateway.submitted) == 1


def test_nobody_is_asked_below_a_dollar_without_the_route_or_when_nobody_can_answer(gateway, cards, monkeypatch):
    gateway.estimate = {"status": "exact", "cost_usd": "0.99", "remaining_usd": "5"}
    assert _generate()["price"] == "$0.99"
    gateway.estimate_status = 404  # a gateway from before the estimate route
    assert "price" not in _generate()
    gateway.estimate_status, gateway.estimate = 200, {"status": "exact", "cost_usd": "9", "remaining_usd": "5"}
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    unattended = _generate()
    assert (unattended["success"], unattended["price"], unattended["balance_before"]) == (True, "$9.00", "$5.00")
    assert cards.shown == [] and len(gateway.submitted) == 3
