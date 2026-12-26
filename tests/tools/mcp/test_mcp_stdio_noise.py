"""A stdio server that prints text on the same line as a reply still gets its reply read (#60775)."""

import asyncio
import sys
import textwrap

import pytest

pytest.importorskip("mcp")

# ``level=info ...`` with no newline, then the JSON-RPC reply on the same line. It also logs every
# request it receives, the way a debug build does: that echo must never be read as a server request.
_SERVER = textwrap.dedent(r'''
    import json, sys, time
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
        elif method == "tools/call":
            time.sleep(0.6)  # the real reply comes well after its logged copy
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
