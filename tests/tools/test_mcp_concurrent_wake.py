"""Two tool calls wake the same idle-recycled stdio MCP server almost together.

Nothing in Hermes is faked: MCPServerTask.run() spawns a real stdio MCP server (a small mcp SDK
server written to tmp_path), recycles it after idle_timeout_seconds, and the tool handler from
_make_tool_handler wakes it. The server appends its PID to a file when it starts.

Regression for #160911.
"""
import asyncio
import sys
import threading
import time

import pytest

from tests.waiting import wait_until
from tools import mcp_tool_loop as mloop
from tools.mcp_tool import MCPServerTask
from tools.mcp_tool_common import _core
from tools.mcp_tool_handlers import _make_tool_handler
from tools.mcp_tool_scope import _server_key

SERVER = '''
import os, sys
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
with open(sys.argv[1], "a") as f:
    f.write(f"{os.getpid()}\\n")
app = MCPServer("bridge")

@app.tool(annotations=ToolAnnotations(readOnlyHint=True))
def lookup() -> str:
    return f"pid {os.getpid()}"

app.run()
'''


@pytest.mark.parametrize("callers", [2, 1])
def test_concurrent_wake_of_recycled_stdio_server(tmp_path, monkeypatch, callers):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    script, pids = tmp_path / "server.py", tmp_path / "pids"
    script.write_text(SERVER)
    spawned = lambda: pids.read_text().split() if pids.exists() else []

    task = MCPServerTask("bridge")
    key = _server_key("bridge")
    monkeypatch.setitem(_core._servers, key, task)
    monkeypatch.setitem(_core._server_trust_levels, key, "full")
    mloop._ensure_mcp_loop()
    loop = mloop._running_loop()
    runner = asyncio.run_coroutine_threadsafe(task.run(
        {"command": sys.executable, "args": [str(script), str(pids)], "idle_timeout_seconds": 1}), loop)
    handler = _make_tool_handler("bridge", "lookup", 30)
    try:
        wait_until(lambda: task.session is not None, what="first spawn up")  # first spawn up
        wait_until(lambda: task.session is None and task._is_recycled_stdio(),
                   what="server recycled when idle")  # recycled when idle
        assert len(spawned()) == 1

        results = {}
        t1 = threading.Thread(target=lambda: results.update(call1=handler({})))
        t1.start()
        wait_until(lambda: len(spawned()) == 2, what="call 1 woke the server")  # call 1 woke it; child up
        if callers == 2:
            t2 = threading.Thread(target=lambda: results.update(call2=handler({})))
            t2.start()
            t2.join(60)
        t1.join(60)
        # Quiescence window: a buggy wake tears the fresh session down and spawns again
        # after the calls return; there is no event for "nothing further happens".
        time.sleep(2)  # health: allow HX013 -- the settle window IS the behaviour under test
        short = {k: ("result" if '"result"' in v else v.split('"error": "')[1][:80]) for k, v in sorted(results.items())}
        print(f"\ncallers={callers} spawns={len(spawned())} {short}")
        assert len(spawned()) == 2                      # expected: the wake spawns one child
        assert all('"result"' in r for r in results.values())
    finally:
        async def stop():
            task._shutdown_event.set()
            task._reconnect_event.set()
        asyncio.run_coroutine_threadsafe(stop(), loop).result(5)
        try:
            runner.result(20)
        except Exception:
            runner.cancel()
