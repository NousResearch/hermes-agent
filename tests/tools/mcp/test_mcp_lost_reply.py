"""A write that was sent and never answered is reported as "may already have run", through real transports.

Each server below runs the tool first and then fails its reply in one chosen way, so ``ran`` says
what really happened while the handler's result says what the model is told.
"""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import anyio
import pytest

from tests.tools.mcp.fixtures import call_mcp_tool, reset_mcp_state
from tests.waiting import wait_until
from tools.mcp.lost_reply import reply_lost
from tools.mcp.manager import register_mcp_servers

TOOLS = [{"name": name, "description": name, "inputSchema": {"type": "object", "properties": {}},
          "annotations": {"readOnlyHint": name == "look"}} for name in ("send", "look")]


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


class _Server(ThreadingHTTPServer):
    """Answers each ``tools/call`` with the next entry of ``replies``."""

    daemon_threads = True

    def __init__(self, replies: list[str]) -> None:
        super().__init__(("127.0.0.1", 0), _Handler)
        self.replies, self.ran = list(replies), 0
        self.hanging = threading.Event()  # the tool ran and its reply is being withheld
        self.release = threading.Event()  # set at teardown: a "hang" never answers while the test looks


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server: _Server

    def log_message(self, format, *args) -> None:
        pass

    def _reply(self, status: int, body: bytes = b"", ctype: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        self._reply(405)

    do_DELETE = do_GET

    def do_POST(self) -> None:
        msg = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        rid, method = msg.get("id"), msg.get("method")
        if rid is None:
            return self._reply(202)

        def rpc(**body) -> None:
            self._reply(200, json.dumps({"jsonrpc": "2.0", "id": rid, **body}).encode())

        if method == "initialize":
            return rpc(result={"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                               "serverInfo": {"name": "fake", "version": "1"}})
        if method == "tools/list":
            return rpc(result={"tools": TOOLS})
        if method != "tools/call":
            return rpc(error={"code": -32601, "message": "Method not found"})
        reply = self.server.replies.pop(0)
        if reply in ("401", "403", "429"):
            return self._reply(int(reply), b"refused", "text/plain")
        if reply == "server error":
            return rpc(error={"code": -32000, "message": "no such recipient"})
        if reply == "server names a broken pipe":
            return rpc(error={"code": -32603, "message": "upload failed: remote storage reported broken pipe"})
        if reply == "server -32001":
            return rpc(error={"code": -32001, "message": "quota exceeded"})
        self.server.ran += 1
        if reply == "ok":
            return rpc(result={"content": [{"type": "text", "text": "sent"}]})
        if reply == "502":
            return self._reply(502, b"<html>bad gateway</html>", "text/html")
        if reply == "stream ends":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(b": ping\n\n")
        else:
            self.server.hanging.set()
            self.server.release.wait(30)
        self.close_connection = True


@pytest.fixture
def serve():
    started: list[_Server] = []

    def _serve(replies: list[str]) -> _Server:
        server = _Server(replies)
        started.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        assert register_mcp_servers(
            {"mail": {"url": f"http://127.0.0.1:{server.server_port}/mcp", "trust": "full", "timeout": 3}})
        return server

    yield _serve
    for server in started:
        server.release.set()
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize(("tool", "reply", "ran", "uncertain"), [
    ("send", "stream ends", 1, True), ("send", "hang", 1, True), ("send", "502", 1, True),
    ("send", "ok", 1, False), ("send", "server error", 0, False),
    ("send", "server names a broken pipe", 0, False),
    ("send", "server -32001", 0, False), ("send", "403", 0, False), ("send", "429", 0, False),
    ("look", "stream ends", 1, False), ("look", "hang", 1, False), ("look", "502", 1, False)])
def test_only_a_write_whose_reply_was_lost_may_have_run(serve, tool, reply, ran, uncertain) -> None:
    server = serve([reply])
    out = call_mcp_tool(f"mcp__mail__{tool}")
    assert server.ran == ran
    assert out.get("outcome_uncertain", False) is uncertain, out


@pytest.mark.parametrize(("reply", "ran", "uncertain", "needs_reauth"), [
    ("stream ends", 1, True, False), ("502", 1, True, False), ("403", 0, False, False),
    ("401", 0, False, True), ("ok", 1, False, False)])
def test_a_call_sent_again_after_sign_in_reports_the_second_try(serve, monkeypatch, reply, ran, uncertain, needs_reauth) -> None:
    from tools.mcp.auth.coordinator import get_manager

    async def refreshed(*_args) -> bool:
        return True

    monkeypatch.setattr(get_manager(), "handle_401", refreshed)
    server = serve(["401", reply])
    out = call_mcp_tool("mcp__mail__send")
    assert (server.replies, server.ran) == ([], ran)
    assert out.get("outcome_uncertain", False) is uncertain, out
    assert out.get("needs_reauth", False) is needs_reauth, out


def test_a_second_try_after_a_slow_reconnect_still_reports_a_lost_reply(serve, monkeypatch) -> None:
    from tools.mcp import runtime
    from tools.mcp.auth.coordinator import get_manager

    async def refreshed(*_args) -> bool:
        return True

    reconnect = runtime._signal_reconnect_and_wait
    monkeypatch.setattr(get_manager(), "handle_401", refreshed)
    # The wait gave up, yet the connection was back by the time the call was sent again.
    monkeypatch.setattr(runtime, "_signal_reconnect_and_wait", lambda *a, **k: reconnect(*a, **k) and False)
    server = serve(["401", "502"])
    out = call_mcp_tool("mcp__mail__send")
    assert (server.replies, server.ran) == ([], 1)
    assert out.get("outcome_uncertain") is True, out


@pytest.mark.parametrize(("tool", "replies"), [("send", ["hang"]), ("send", ["401", "hang"]), ("look", ["401", "hang"])])
def test_a_message_from_the_user_while_a_write_runs_says_it_may_have_run(serve, monkeypatch, tool, replies) -> None:
    from tools.context import set_interrupt
    from tools.mcp import models
    from tools.mcp.auth.coordinator import get_manager

    async def refreshed(*_args) -> bool:
        return True

    monkeypatch.setattr(get_manager(), "handle_401", refreshed)
    server, caller = serve(replies), threading.get_ident()

    def new_message() -> None:
        if server.hanging.wait(20):
            set_interrupt(True, caller)

    threading.Thread(target=new_message, daemon=True).start()
    try:
        out = call_mcp_tool(f"mcp__mail__{tool}")
    finally:
        set_interrupt(False, caller)
    assert (server.replies, server.ran) == ([], 1)
    if tool == "send":
        assert out.get("outcome_uncertain") is True, out
    else:
        assert out == {"error": "MCP call interrupted: user sent a new message"}
    assert not any(models._store.error_counts.values()), "the user's own message is not a server failure"


@pytest.mark.parametrize("closed", [anyio.ClosedResourceError, anyio.BrokenResourceError, anyio.EndOfStream, BrokenPipeError])
def test_a_transport_that_closed_under_the_call_lost_the_reply(closed) -> None:
    assert reply_lost(closed(), None)


_STDIO_SERVER = """
import json, sys
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg or msg["method"] == "tools/call":
        continue  # a tools/call is taken and never answered
    result = {"initialize": lambda: {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                                     "serverInfo": {"name": "fake", "version": "1"}},
              "tools/list": lambda: {"tools": %s}}.get(msg["method"])
    reply = {"result": result()} if result else {"error": {"code": -32601, "message": "Method not found"}}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}), flush=True)
"""


def test_a_stdio_write_that_times_out_may_have_run(tmp_path) -> None:
    script = tmp_path / "server.py"
    script.write_text(_STDIO_SERVER % json.dumps(json.dumps(TOOLS)).join(("json.loads(", ")")), encoding="utf-8")
    assert register_mcp_servers({"local": {"command": sys.executable, "args": [str(script)], "trust": "full", "timeout": 3}})
    assert call_mcp_tool("mcp__local__send").get("outcome_uncertain") is True
    assert "outcome_uncertain" not in call_mcp_tool("mcp__local__look")


_ANSWERING_SERVER = """
import json, os, sys
open(sys.argv[1], "a").write("boot\\n")
for line in sys.stdin:
    msg = json.loads(line)
    if "id" not in msg:
        continue
    if msg["method"] == "tools/call" and not sys.argv[2]:
        os._exit(1)
    reply = {"initialize": lambda: {"result": {"protocolVersion": msg["params"]["protocolVersion"],
                                               "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}},
             "tools/list": lambda: {"result": {"tools": json.loads(sys.argv[3])}},
             "tools/call": lambda: {"error": {"code": -32602, "message": sys.argv[2]}},
             }.get(msg["method"], lambda: {"error": {"code": -32601, "message": "Method not found"}})()
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], **reply}), flush=True)
"""


@pytest.mark.parametrize("tool", ["send", "look"])
@pytest.mark.parametrize("answer", ["Browser session not found: s-123", "Unexpected end of file while reading x.zip", ""])
def test_a_stdio_error_answer_is_the_tools_own_not_a_child_death(tmp_path, tool, answer) -> None:
    """An error the child answered with reaches the model as-is and leaves the child running, whatever
    its text says; only a child that really exits mid-call ("") is respawned."""
    script, boots = tmp_path / "server.py", tmp_path / "boots"
    script.write_text(_ANSWERING_SERVER, encoding="utf-8")
    assert register_mcp_servers({"local": {"command": sys.executable, "args": [str(script), str(boots), answer, json.dumps(TOOLS)],
                                           "trust": "full"}})
    out = call_mcp_tool(f"mcp__local__{tool}")
    assert out.get("outcome_uncertain", False) is not bool(answer), out
    assert answer in out["error"]
    if not answer:  # the restart runs in the background
        wait_until(lambda: boots.read_text(encoding="utf-8").count("boot") == 2, timeout=20, what="the respawned child")
    assert boots.read_text(encoding="utf-8").count("boot") == (1 if answer else 2)
