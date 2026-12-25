"""``manage_connections`` through the TUI gateway: the real tool, the real card request, a real client's answers."""

import json
import os
import threading
import time
from contextlib import ExitStack, suppress

import pytest

from gateway.session_context import clear_session_vars, reset_session_vars
from tests.waiting import wait_until
from tools.connectors import live
from tools.connectors.tool import manage_connections
from tui_gateway import server, server_requests
from tui_gateway.connection_capabilities import apply_client_capabilities
from tui_gateway.transport import StdioTransport

SID = "connector-operation-e2e"


class PipeClient:
    """A real JSON-RPC pipe transport, following the gateway RPC test fixture idiom."""

    def __init__(self, stack):
        read_fd, write_fd = os.pipe()
        self.reader = stack.enter_context(os.fdopen(read_fd, "r", encoding="utf-8"))
        self.writer = os.fdopen(write_fd, "w", encoding="utf-8")
        stack.callback(self._cleanup)
        self.transport = StdioTransport(lambda: self.writer, threading.Lock())
        self.frames = []
        self._frames_lock = threading.Lock()
        self._closed = False
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self):
        for line in self.reader:
            with self._frames_lock:
                self.frames.append(json.loads(line))

    def _cleanup(self):
        if self._closed:
            return
        self._closed = True
        with suppress(BrokenPipeError):
            self.writer.close()
        self._reader.join(timeout=5)
        assert not self._reader.is_alive()

    def events(self, event_type, predicate=lambda _payload: True):
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            with self._frames_lock:
                events = [
                    frame["params"]["payload"]
                    for frame in self.frames
                    if frame.get("method") == "event"
                    and frame.get("params", {}).get("type") == event_type
                    and predicate(frame["params"].get("payload") or {})
                ]
            if events:
                return events
            time.sleep(0.01)
        with self._frames_lock:
            return [
                frame["params"]["payload"]
                for frame in self.frames
                if frame.get("method") == "event"
                and frame.get("params", {}).get("type") == event_type
                and predicate(frame["params"].get("payload") or {})
            ]


class FakeConnectorClient:
    """The only fake: the tool-gateway HTTP client boundary."""

    def __init__(self):
        self._connected = set()
        self._lock = threading.Lock()

    def list_connectors(self, **_):
        with self._lock:
            connected = set(self._connected)
        return [
            {"connector": name, "enabled": True, "connected": name in connected}
            for name in ("gmail", "notion")
        ]

    def connections(self, connectors, *, reinitiate=False, **_):
        return {
            "results": [
                {
                    "connector": name,
                    "status": "initiated",
                    "connect_url": f"https://connect.example/{name}",
                    "connection_id": f"ca_{name}",
                    "reinitiated": reinitiate,
                }
                for name in connectors
            ]
        }

    def account_status(self, connection_id, *, timeout=None):
        """The one route the watcher reads: the account the mint named."""
        name = connection_id.split("ca_", 1)[-1]
        with self._lock:
            active = name in self._connected
        return {
            "connectionId": connection_id,
            "connector": name,
            "status": "active" if active else "pending",
            "label": f"{name}_a",
            "active": active,
            "createdAt": "2026-09-14T10:00:00.000Z",
            "updatedAt": "2026-09-14T10:00:00.000Z",
        }

    def set_connected(self, name):
        with self._lock:
            self._connected.add(name)


@pytest.fixture
def owned_session(monkeypatch, tmp_path):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    reset_session_vars()
    live._open.clear()
    server_requests.reset_for_tests()
    with ExitStack() as stack:
        owner = PipeClient(stack)
        session = {
            "transport": owner.transport,
            "agent": None,
            "session_key": SID,
            "history": [],
            "history_lock": threading.Lock(),
            "history_version": 0,
            "running": False,
            "attached_images": [],
            "source": "desktop",
        }
        monkeypatch.setitem(server._sessions, SID, session)
        monkeypatch.setattr(server, "_transport_is_live_peer", lambda _peer: True)
        yield owner
    live._open.clear()
    reset_session_vars()


def _draws_cards(client):
    apply_client_capabilities(client.transport, {"server_requests": True, "cards": True})


def _cards(client):
    with client._frames_lock:
        return [frame for frame in client.frames if frame.get("method") == "card"]


def _card_where(client, predicate):
    """The newest card question whose rows fit."""
    wait_until(lambda: any(predicate(_rows(frame)) for frame in _cards(client)), timeout=10, what="the card to get there")
    return next(frame for frame in reversed(_cards(client)) if predicate(_rows(frame)))


def _rows(frame):
    return {target["name"]: target for target in frame["params"]["card"]["data"]["targets"]}


def _connect(card_channel, client):
    tokens = server._set_session_context(SID)
    try:
        # The agent's durable session_id is not the gateway session key: compaction rotates it mid-turn.
        return json.loads(manage_connections(
            {"action": "connect", "connectors": ["gmail", "notion"]}, client_factory=lambda: client,
            session_id="20260914_rotated_agent_id", tool_call_id="call-1", card_channel=card_channel))
    finally:
        clear_session_vars(tokens)


def test_a_client_that_draws_cards_settles_the_operation_row_by_row(owned_session, monkeypatch):
    client = FakeConnectorClient()
    monkeypatch.setattr("tools.connectors.managed.WATCH_TICK_SECONDS", 0.05)
    _draws_cards(owned_session)
    result = {}
    tool = threading.Thread(target=lambda: result.update(_connect(server._agent_cbs(SID)["card_channel"], client)), daemon=True)
    tool.start()

    first = _card_where(owned_session, lambda rows: {row["state"] for row in rows.values()} == {"initiated"})
    assert first["params"]["tool_call_id"] == "call-1" and first["params"]["deadline_at"] > time.time()
    assert {name: row["connect_url"] for name, row in _rows(first).items()} == {
        "gmail": "https://connect.example/gmail", "notion": "https://connect.example/notion"}

    client.set_connected("gmail")
    second = _card_where(owned_session, lambda rows: rows["gmail"]["state"] == "connected")
    assert second["params"]["rev"] > first["params"]["rev"]
    # A window that attaches now is handed the card as it stands, not as it was first shown.
    assert [entry["id"] for entry in server._open_requests(SID)] == [second["id"]]

    server_requests.resolve_response({"id": second["id"], "result": {
        "rev": second["params"]["rev"], "action": "skip:notion", "values": {}}}, owned_session.transport)
    tool.join(timeout=10)
    assert not tool.is_alive()
    assert (result["status"], result["settled_by"]) == ("settled", "all_resolved")
    assert {target["name"]: target["state"] for target in result["targets"]} == {"gmail": "connected", "notion": "skipped"}
    assert "connect_url" not in json.dumps(result)
    final = owned_session.events("card.update", lambda payload: payload["state"] == "done")[-1]
    assert [target["state"] for target in final["card"]["data"]["targets"]] == ["connected", "skipped"]
    assert not live._open and not server._open_requests(SID)


def _call(client, method, **params):
    owner = {"type": "session", "session_id": SID}
    before = len(client.frames)
    reply = server.dispatch({"jsonrpc": "2.0", "id": 9, "method": method, "params": {"owner": owner, **params}}, client.transport)
    if reply is None:
        wait_until(lambda: any(frame.get("id") == 9 for frame in client.frames[before:]), timeout=10, what="the reply")
        reply = next(frame for frame in client.frames[before:] if frame.get("id") == 9)
    return reply


def test_a_client_that_draws_no_cards_settles_the_operation_by_events_and_calls(owned_session, monkeypatch):
    """Hermes Tern, and Desktop 1.1."""
    client = FakeConnectorClient()
    monkeypatch.setattr("tools.connectors.managed.WATCH_TICK_SECONDS", 0.05)
    result = {}
    tool = threading.Thread(target=lambda: result.update(_connect(server._agent_cbs(SID)["card_channel"], client)), daemon=True)
    tool.start()
    wait_until(lambda: owned_session.events("connection.request"), timeout=10, what="the request event")
    request = owned_session.events("connection.request")[0]
    assert request["tool_call_id"] == "call-1"
    assert {t["name"]: t["connect_url"] for t in request["targets"]} == {
        "gmail": "https://connect.example/gmail", "notion": "https://connect.example/notion"}
    assert server._pending_connection_request_payload(SID)["op_id"] == request["op_id"]
    status = _call(owned_session, "connectors.operation.status", op_id=request["op_id"])
    assert {t["state"] for t in status["result"]["targets"]} == {"initiated"}

    client.set_connected("gmail")
    wait_until(lambda: any(update.get("target") == "gmail" and update.get("to") == "connected"
                           for update in owned_session.events("connection.update")), timeout=10, what="gmail to connect")
    reply = _call(owned_session, "connection.respond", op_id=request["op_id"],
                  result={"targets": [{"name": "notion", "status": "skipped"}]})
    assert reply["result"] == {"status": "ok", "settled": True}
    tool.join(timeout=10)
    assert {target["name"]: target["state"] for target in result["targets"]} == {"gmail": "connected", "notion": "skipped"}
    last = owned_session.events("connection.update")[-1]
    assert (last["settled"], last["settled_by"], last["card_id"]) == (True, "all_resolved", request["card_id"])
    assert _call(owned_session, "connection.respond", op_id=request["op_id"], result={"settled_by": "continue"})["error"]["code"] == 4004
    assert not live._open and server._pending_connection_request_payload(SID) is None
