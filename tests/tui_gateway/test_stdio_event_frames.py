"""Events and server requests reach stdout only where a client reads it, never the log of a ``serve`` or dashboard process."""

import io
import json
import uuid

import pytest

from tui_gateway import server
from tui_gateway.event_replay import events_since

PROMPT, REPLY = "SYSTEM-PROMPT-MARK", "CHAT-REPLY-MARK"


@pytest.fixture
def stdout(monkeypatch):
    out = io.StringIO()
    monkeypatch.setattr(server, "_real_stdout", out)
    return out


@pytest.fixture
def sid():
    return f"stdio-{uuid.uuid4().hex}"  # a torn-down id is never replayed again


def _emit_turn_end(sid):
    """Whether each frame was delivered."""
    return [
        server._emit("message.complete", sid, {"text": REPLY, "status": "complete", "usage": {}}),
        server._emit("session.info", sid, {"model": "m", "system_prompt": PROMPT}),
        server.write_json({"jsonrpc": "2.0", "id": "srq-1", "method": "clarify",
                           "params": {"session_id": sid, "question": REPLY}}),
    ]


@pytest.mark.parametrize("registered", [False, True], ids=["session gone", "session on the stdio fallback"])
def test_events_without_a_client_stay_out_of_the_service_log(stdout, sid, monkeypatch, registered):
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    if registered:
        monkeypatch.setitem(server._sessions, sid, {"transport": server._stdio_transport})
    assert _emit_turn_end(sid) == [False] * 3
    assert stdout.getvalue() == ""


def test_a_dropped_event_is_still_replayed_to_a_client_that_comes_back(stdout, sid, monkeypatch):
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    _emit_turn_end(sid)
    assert PROMPT in json.dumps(events_since(sid, 0)) and stdout.getvalue() == ""


def test_the_stdio_client_still_gets_every_event(stdout, sid, monkeypatch):
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", True)
    _emit_turn_end(sid)
    frames = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [f["params"].get("type", f["method"]) for f in frames] == ["message.complete", "session.info", "clarify"]
    assert frames[1]["params"]["payload"]["system_prompt"] == PROMPT


def test_a_connected_client_still_gets_every_event(stdout, sid, monkeypatch):
    class Client:
        frames = []

        def write(self, frame):
            self.frames.append(frame["params"].get("type", frame["method"]))
            return True

    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    monkeypatch.setitem(server._sessions, sid, {"transport": Client()})
    _emit_turn_end(sid)
    assert Client.frames == ["message.complete", "session.info", "clarify"] and stdout.getvalue() == ""


def test_replies_are_written_without_a_client(stdout, monkeypatch):
    monkeypatch.setattr(server, "_stdio_is_rpc_channel", False)
    assert server.write_json({"jsonrpc": "2.0", "id": "1", "result": {}}) is True
    assert json.loads(stdout.getvalue())["id"] == "1"
