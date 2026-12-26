"""A stdio server that prints text on the same line as a reply still gets its reply read (#60775)."""

import asyncio
import json
import sys
import textwrap

import pytest

pytest.importorskip("mcp")

# ``level=info ...`` with no newline, then the JSON-RPC reply on the same line. It also logs every
# request it receives, the way a debug build does: that echo must never be read as a server request.
_SERVER = textwrap.dedent(r'''
    import json, sys
    unexpected = 0
    for line in sys.stdin:
        msg = json.loads(line)
        if "method" not in msg:
            unexpected += 1  # the client answered our own log line
            continue
        if msg.get("id") is None:
            continue
        print("DEBUG recv " + line.strip(), flush=True)
        method = msg["method"]
        if method == "initialize":
            result = {"protocolVersion": msg["params"]["protocolVersion"], "capabilities": {"tools": {}},
                      "serverInfo": {"name": "noisy", "version": "1"}}
        elif method == "tools/list":
            result = {"tools": [{"name": n, "inputSchema": {"type": "object"}} for n in ("clean", "glued")]}
        else:
            result = {"content": [{"type": "text", "text": f"unexpected={unexpected}"}]}
            copy = {"content": [{"type": "text", "text": "[REDACTED]"}]}  # logged before the real reply
            print("DEBUG send " + json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": copy}), flush=True)
        if method == "initialize" or msg.get("params", {}).get("name") == "glued":
            sys.stdout.write('level=info msg=mem.init cfg={"budget_mb": 1} ')
        print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
''')


def test_reply_printed_after_log_text_on_the_same_line_is_read(tmp_path):
    from tools.mcp.connection import MCPServerTask

    server_py = tmp_path / "server.py"
    server_py.write_text(_SERVER, encoding="utf-8")

    async def drive():
        server = MCPServerTask("noisy")
        config = {"command": sys.executable, "args": [str(server_py)], "connect_timeout": 20, "protocol": "legacy"}
        try:
            await asyncio.wait_for(server.start(config), timeout=30)
            texts = []
            for name in ("clean", "clean", "glued"):
                result = await asyncio.wait_for(server.session.call_tool(name, {}), timeout=20)
                texts.append(result.content[0].text)
            return texts
        finally:
            await server.shutdown()

    assert asyncio.run(drive()) == ["unexpected=0"] * 3


def test_waiting_for_one_reply_never_drops_the_real_reply_to_another(monkeypatch):
    """A server that logs its replies: a real one that comes late, then two overlapping calls."""
    import anyio
    from mcp.shared.message import SessionMessage
    from mcp_types import jsonrpc_message_adapter

    from tools.mcp import stdio_noise

    # Only a server already known to reply cleanly gets any time for the real reply to follow.
    monkeypatch.setattr(stdio_noise, "_REAL_REPLY_GRACE_S", 0)

    def real(request_id):
        reply = {"jsonrpc": "2.0", "id": request_id, "result": {"text": "real"}}
        return SessionMessage(jsonrpc_message_adapter.validate_python(reply, by_name=False))

    def logged(request_id):
        line = json.dumps({"jsonrpc": "2.0", "id": request_id, "result": {"text": "copy"}})
        try:
            jsonrpc_message_adapter.validate_json("DEBUG send " + line, by_name=False)
        except ValueError as exc:
            return exc

    async def drive():
        send, receive = anyio.create_memory_object_stream(10)
        stream = stdio_noise.recover_replies(receive, "noisy")
        got = []

        async def read(count):
            for _ in range(count):
                message = (await stream.receive()).message
                got.append((message.id, message.result["text"]))

        async with send, receive:
            await send.send(real(0))
            await read(1)
            async with anyio.create_task_group() as tasks:
                await send.send(logged(1))
                tasks.start_soon(read, 1)
                await anyio.wait_all_tasks_blocked()  # the reader now holds the copy
                await send.send(real(1))
            for item in (logged(2), logged(3), real(2)):
                await send.send(item)
            await read(2)
        return got

    assert sorted(asyncio.run(drive())) == [(0, "real"), (1, "real"), (2, "real"), (3, "copy")]
