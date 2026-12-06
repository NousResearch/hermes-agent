"""A window-owned request on the session authority waits for the window that shows the chat.

Each Desktop client that does not show the session declines with NOT_SHOWN_CODE (4404). One decline is
a vote, not an answer (main's sidecar ``tui_gateway/server_requests.py::_decline``): the request stays
open for the owner and settles with the not-shown refusal only once every attached client declined.
"""
import json
import threading
import time

from gateway import session_server_requests as ssr


class _Fanout:
    def __init__(self, *clients):
        self.clients = list(clients)
        self.sent = []

    def transports(self):
        return list(self.clients)

    def write(self, frame):
        self.sent.append(frame)


class _Events:
    def __init__(self, *clients):
        self.fanout = _Fanout(*clients)

    def publish(self, *args, **kwargs):
        pass


def _ask(events):
    out = {}
    worker = threading.Thread(target=lambda: out.update(value=ssr.ask_viewer(
        events, "s1", "preview.act", {"action": "elements"}, timeout=5, replay=False)), daemon=True)
    worker.start()
    deadline = time.monotonic() + 2
    while not events.fanout.sent and time.monotonic() < deadline:
        time.sleep(0.01)
    return worker, out, events.fanout.sent[0]["id"]


def _decline(rid, transport):
    return ssr.resolve({"jsonrpc": "2.0", "id": rid, "error": {
        "code": ssr.NOT_SHOWN_CODE, "message": "This window is not showing the session."}}, transport=transport)


def test_one_clients_decline_leaves_the_request_for_the_window_showing_the_chat():
    showing, bystander = object(), object()
    events = _Events(showing, bystander)
    worker, out, rid = _ask(events)

    assert _decline(rid, bystander)
    worker.join(0.5)
    assert worker.is_alive()

    assert ssr.resolve({"jsonrpc": "2.0", "id": rid, "result": {"value": '{"success": true}'}}, transport=showing)
    worker.join(2)
    assert out["value"] == '{"success": true}'


def test_every_client_declining_settles_with_the_not_shown_refusal_at_once():
    first, second = object(), object()
    events = _Events(first, second)
    worker, out, rid = _ask(events)

    _decline(rid, first)
    _decline(rid, first)  # a repeat vote counts once
    worker.join(0.3)
    assert worker.is_alive()

    _decline(rid, second)
    worker.join(2)
    assert not worker.is_alive()
    assert json.loads(out["value"]) == {"success": False, "error": ssr.NOT_SHOWN_MESSAGE}


def test_a_decline_from_an_unknown_transport_does_not_settle():
    events = _Events(object())
    worker, out, rid = _ask(events)

    assert _decline(rid, None)
    worker.join(0.3)
    assert worker.is_alive()

    ssr.resolve({"jsonrpc": "2.0", "id": rid, "result": {"value": "ok"}})
    worker.join(2)
    assert out["value"] == "ok"


def test_any_other_error_still_settles_the_request():
    events = _Events(object(), object())
    worker, out, rid = _ask(events)

    ssr.resolve({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "unknown method"}})
    worker.join(2)
    assert not worker.is_alive()
    assert out["value"] == ""
