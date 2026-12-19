"""``request.answer`` is for a client that did NOT receive a server request and answers it from its
resume snapshot (a Bot Mode room window answering a member's prompt). A ``device.*`` or vault
``preview.act`` request is never in that snapshot: only the socket it was sent to may answer it.
In-process that is the transport pin; a compute-host child's request is held to it by the parent."""

from __future__ import annotations

import threading

import pytest

from tui_gateway import server


class _Supervisor:
    def __init__(self):
        self.responses = []

    def respond(self, sid, params, *, timeout=15.0):
        self.responses.append((sid, dict(params)))
        return {"type": "respond.ack"}


@pytest.fixture
def host_session(monkeypatch):
    """A session whose turns run in a compute-host child, and the supervisor that reaches it."""
    sid, supervisor = "host-session", _Supervisor()
    server._sessions[sid] = {
        "agent": None, "agent_ready": threading.Event(), "session_key": "session-key", "history": [],
        "history_lock": threading.Lock(), "history_version": 0, "running": False, "_compute_host_active": True}
    monkeypatch.setattr(server, "_load_cfg", lambda: {"dashboard": {"turn_isolation": True}})
    monkeypatch.setattr(server, "_get_compute_host_supervisor", lambda _cfg=None: supervisor)
    monkeypatch.setattr(server, "write_json", lambda _message: True)
    yield sid, supervisor
    server._sessions.pop(sid, None)


def _child_asks(sid: str, method: str, params: dict) -> None:
    server._relay_compute_host_rpc(
        {"jsonrpc": "2.0", "id": "srq-host", "method": method, "params": {"session_id": sid, **params}})


def _request_answer(result: dict) -> dict:
    reply = server.handle_request(
        {"id": "r1", "method": "request.answer", "params": {"id": "srq-host", "result": result}})
    return reply["result"]


@pytest.mark.parametrize("method, params", [
    ("device.exec", {"command": "id"}),
    ("preview.act", {"action": "vault", "expression": "fill()"}),
])
def test_a_request_that_is_never_replayed_takes_no_proxied_answer(host_session, method, params):
    sid, supervisor = host_session
    _child_asks(sid, method, params)

    assert _request_answer({"value": "from another client"}) == {"status": "expired"}
    assert supervisor.responses == []

    # The client the request was sent to still answers it with a response frame.
    frame = {"jsonrpc": "2.0", "id": "srq-host", "result": {"value": "ok"}}
    assert server.dispatch(dict(frame)) is None
    assert supervisor.responses == [(sid, {"frame": frame})]


def test_a_replayed_request_still_takes_a_proxied_answer(host_session):
    sid, supervisor = host_session
    _child_asks(sid, "approval", {"command": "ls"})

    assert _request_answer({"decision": "deny"}) == {"status": "ok"}
    assert supervisor.responses == [
        (sid, {"frame": {"jsonrpc": "2.0", "id": "srq-host", "result": {"decision": "deny"}}})]
