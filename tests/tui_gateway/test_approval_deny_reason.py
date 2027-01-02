"""A typed deny reason on a Desktop folder/site card reaches the agent on the legacy tui_gateway.

Desktop sends ``{choice: "deny", reason}`` either as the response to the ``approval`` server request or
as ``approval.respond`` params; both must hand ``reason`` to ``resolve_gateway_approval``, which puts it
in the BLOCKED message the model reads.
"""
import pytest

from tests.tui_gateway import test_protocol

rpc_server = pytest.fixture()(test_protocol.server.__wrapped__)


def test_approval_deny_reason_reaches_the_agent(rpc_server, monkeypatch):
    from approval import gate as approval
    from tui_gateway import server_requests

    server = rpc_server
    server._sessions["ui-1"] = {"session_key": "agent-1", "history": []}
    calls = []
    monkeypatch.setattr(approval, "resolve_gateway_approval",
                        lambda key, choice, **kwargs: calls.append(kwargs.get("reason")) or 1)
    server.handle_request({"id": "r4", "method": "approval.respond", "params": {
        "session_id": "ui-1", "request_id": "req-1", "choice": "deny", "reason": "not that folder"}})

    sent = {}
    monkeypatch.setattr(server_requests, "send_async", lambda kind, sid, payload, cb: sent.setdefault("cb", cb) and None)
    monkeypatch.setattr(approval, "register_gateway_settle", lambda *a: True)
    server._emit_approval_request("ui-1", {"request_id": "req-2", "command": "x", "description": ""})
    sent["cb"]({"choice": "deny", "reason": "not that site"})
    sent["cb"]({"choice": "once"})
    assert calls == ["not that folder", "not that site", None]


def test_batched_schedule_include_reaches_the_agent(rpc_server, monkeypatch):
    """The jobs the user kept on a batched schedule card reach ``resolve_gateway_approval`` by both paths."""
    from approval import gate as approval
    from tui_gateway import server_requests

    server = rpc_server
    server._sessions["ui-1"] = {"session_key": "agent-1", "history": []}
    calls = []
    monkeypatch.setattr(approval, "resolve_gateway_approval",
                        lambda key, choice, **kwargs: calls.append((choice, kwargs.get("include"))) or 1)
    server.handle_request({"id": "r5", "method": "approval.respond", "params": {
        "session_id": "ui-1", "request_id": "req-1", "choice": "once", "include": [1, 3]}})

    sent = {}
    monkeypatch.setattr(server_requests, "send_async",
                        lambda kind, sid, payload, cb: sent.update(cb=cb, payload=payload) and None)
    monkeypatch.setattr(approval, "register_gateway_settle", lambda *a: True)
    jobs = [{"index": 1, "name": "a", "summary": "daily"}, {"index": 2, "name": "b", "summary": "weekly"}]
    server._emit_approval_request("ui-1", {"request_id": "req-2", "command": "x", "description": "",
                                           "kind": "schedule", "jobs": jobs})
    assert [j["index"] for j in sent["payload"]["jobs"]] == [1, 2]
    sent["cb"]({"choice": "session", "include": [2]})
    sent["cb"]({"choice": "once"})
    assert calls == [("once", [1, 3]), ("session", [2]), ("once", None)]
