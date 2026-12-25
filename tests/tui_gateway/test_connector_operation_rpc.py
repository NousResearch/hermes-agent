"""The Connectors page's connection operation over the real dispatch path.

- ``connectors.operation.status`` reads the live operation; ``deadline_at`` is the server's, never recomputed
- ``connection.respond`` skips apps or ends the operation, and can say nothing else about a row
- every transition and the settlement emit ``connection.update``, without the links
"""

import json
import os
import threading
import time
from contextlib import ExitStack, suppress

import pytest

from tools.connectors import live
from tools.connectors.contract import Actor, TargetState
from tools.connectors.operation import ConnectionOperation, Target
from tui_gateway import server
from tui_gateway.transport import StdioTransport


class PipeClient:
    def __init__(self, stack):
        read_fd, write_fd = os.pipe()
        self.reader = stack.enter_context(os.fdopen(read_fd, "r", encoding="utf-8"))
        self.writer = os.fdopen(write_fd, "w", encoding="utf-8")
        stack.callback(lambda: suppress(BrokenPipeError) and self.writer.close())
        self.transport = StdioTransport(lambda: self.writer, threading.Lock())
        self.frames = []
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        for line in self.reader:
            self.frames.append(json.loads(line))

    def write(self, obj):
        return self.transport.write(obj)

    def close(self):
        pass

    def events(self, kind, *, expect=1):
        deadline = time.time() + 2
        while time.time() < deadline:
            found = [f["params"] for f in list(self.frames) if f.get("method") == "event" and f["params"]["type"] == kind]
            if len(found) >= expect:
                return found
            time.sleep(0.01)
        return [f["params"] for f in list(self.frames) if f.get("method") == "event" and f["params"]["type"] == kind]


KEY = "account:op-rpc"


@pytest.fixture
def client(monkeypatch):
    live._open.clear()
    monkeypatch.setattr("tools.connectors.ensure_guest_identity", lambda: None)
    monkeypatch.setattr("tools.connectors.managed.ensure_guest_identity", lambda: None)
    monkeypatch.setattr("tools.connectors.connectors_available", lambda: True)
    with ExitStack() as stack:
        page = PipeClient(stack)
        monkeypatch.setattr(server, "_broadcast_global_event",
                            lambda kind, payload: page.write({"method": "event", "params": {"type": kind, "payload": payload}}))
        yield page
    live._open.clear()


def _rpc(client, method, **params):
    before = len(client.frames)
    response = server.dispatch({"jsonrpc": "2.0", "id": 7, "method": method,
                                "params": {"owner": {"type": "account"}, **params}}, client.transport)
    if response is not None:
        return response
    deadline = time.time() + 5
    while time.time() < deadline:
        replies = [frame for frame in list(client.frames)[before:] if frame.get("id") == 7]
        if replies:
            return replies[-1]
        time.sleep(0.01)
    raise AssertionError("no reply")


def _open_op(session_key=KEY):
    operation = ConnectionOperation([Target("gmail", "connector", "connect"), Target("notion", "connector", "connect")],
                                    session_key=session_key)
    live.open(operation)
    return operation


def test_status_returns_the_live_snapshot_with_the_server_deadline(client):
    operation = _open_op()
    operation.transition("gmail", TargetState.initiated, Actor.backend_watcher, connect_url="https://l/gmail")
    result = _rpc(client, "connectors.operation.status", op_id=operation.op_id)["result"]
    assert (result["op_id"], result["deadline_at"]) == (operation.op_id, operation.deadline_at)
    assert result["settled"] is False and result["settled_by"] is None
    by = {t["name"]: t for t in result["targets"]}
    assert by["gmail"]["state"] == "initiated" and by["gmail"]["connect_url"] == "https://l/gmail"
    assert by["notion"]["state"] == "pending"
    assert _rpc(client, "connectors.operation.status")["error"]["code"] == 4000
    assert _rpc(client, "connectors.operation.status", op_id="nope")["error"]["code"] == 4004


def test_respond_skips_an_app_and_every_client_hears_of_it_without_the_links(client):
    operation = _open_op()
    operation.transition("gmail", TargetState.initiated, Actor.backend_watcher, connect_url="https://l/gmail")
    reply = _rpc(client, "connection.respond", op_id=operation.op_id,
                 result={"targets": [{"name": "notion", "status": "skipped"}]})
    assert reply["result"] == {"status": "ok", "settled": False}
    assert operation.target("notion").state == TargetState.skipped
    update = client.events("connection.update", expect=2)[-1]["payload"]
    assert (update["target"], update["to"], update["actor"]) == ("notion", "skipped", "user")
    assert update["owner"] == {"type": "account"} and "https://l/gmail" not in json.dumps(update)


def test_skipping_an_app_that_has_just_connected_is_no_error(client):
    operation = _open_op()
    operation.transition("gmail", TargetState.initiated, Actor.backend_watcher)
    operation.transition("gmail", TargetState.connected, Actor.backend_watcher)
    reply = _rpc(client, "connection.respond", op_id=operation.op_id,
                 result={"targets": [{"name": "gmail", "status": "skipped"}, {"name": "notion", "status": "skipped"}]})
    assert reply["result"] == {"status": "ok", "settled": True}
    assert [target.state for target in operation.targets] == [TargetState.connected, TargetState.skipped]


@pytest.mark.parametrize("claim", [{"status": "connected"}, {"status": "approved", "env": {"TOKEN": "x"}}])
def test_respond_cannot_claim_an_outcome(client, claim):
    operation = _open_op()
    reply = _rpc(client, "connection.respond", op_id=operation.op_id, result={"targets": [{"name": "gmail", **claim}]})
    assert reply["error"]["code"] in (4000, 4002), reply
    assert operation.target("gmail").state == TargetState.pending


def test_continue_settles_the_operation_for_every_client(client):
    operation = _open_op()
    assert _rpc(client, "connection.respond", op_id=operation.op_id, result={"settled_by": "continue"})["result"]["settled"]
    settled = [u["payload"] for u in client.events("connection.update") if u["payload"]["settled"]]
    assert [(u["op_id"], u["settled_by"]) for u in settled] == [(operation.op_id, "continue")]


@pytest.fixture
def mints(monkeypatch):
    asked = []

    class Client:
        status = "initiated"

        def __init__(self, **_):
            pass

        def connections(self, names, *, reinitiate=False, **_):
            asked.append((tuple(names), reinitiate))
            row = {"status": Client.status, **({"status_reason": "vendor: still no"} if Client.status == "failed" else {})}
            return {"results": [{"connector": n, "connect_url": f"https://l/{n}/2", **row} for n in names]}

    monkeypatch.setattr("tools.connectors.gateway.client.ConnectorClient", Client)
    asked_with = type("Mints", (), {"asked": asked, "client": Client})
    return asked_with


@pytest.mark.parametrize("dead", [TargetState.failed, TargetState.expired])
@pytest.mark.parametrize("answer", ["initiated", "failed"])
def test_try_again_makes_a_new_link_or_leaves_the_row_failed_without_one(client, mints, dead, answer):
    """A waiting app keeps the link it was minted with, so the call answers with the open operation and mints nothing."""
    operation = _open_op()
    for name in ("gmail", "notion"):
        operation.transition(name, TargetState.initiated, Actor.backend_watcher, connect_url=f"https://l/{name}/1")
    actor = Actor.clock if dead == TargetState.expired else Actor.backend_watcher
    operation.transition("notion", dead, actor, detail="vendor: nope")
    mints.client.status = answer

    assert "result" in _rpc(client, "connectors.connect", connectors=["gmail"])
    assert mints.asked == [] and operation.target("gmail").connect_url == "https://l/gmail/1"

    assert "result" in _rpc(client, "connectors.connect", connectors=["notion"], reconnect=True)
    assert mints.asked == [(("notion",), True)]
    row = operation.target("notion")
    assert (row.state, row.connect_url) == ((TargetState.initiated, "https://l/notion/2") if answer == "initiated"
                                           else (TargetState.failed, None))
