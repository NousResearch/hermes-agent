#!/usr/bin/env python3
"""One Hermes-like *separate process* that attaches to the shared broker.

Spawned by ``test_broker_client_exit_survives.py``: the broker must keep its real language
server alive after this process dies, so the child has to be a different process from the
pytest one (a same-process client cannot reproduce a dead client pid).

Usage: ``_shared_client_child.py <socket> <workspace> <pyright-binary> <exit-mode>``
where exit-mode is ``abrupt`` (dies without ``shutdown``, like a crashed worker) or
``graceful`` (``shutdown`` + ``exit``).  Prints one JSON line:

    {"broker_pid": ..., "server_pid": ..., "reused": ..., "hover": true|false}
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path


async def main(socket_path: str, workspace: str, binary: str, mode: str) -> dict:
    from agent.lsp.client import LSPClient, file_uri

    ws = Path(workspace)
    target = ws / "sample.py"
    client = LSPClient(
        server_id="pyright", workspace_root=str(ws), command=[binary, "--stdio"], cwd=str(ws),
        initialization_options={"python": {"pythonPath": sys.executable}},
        shared=True, shared_socket=socket_path, trusted=True,
    )
    await client.start()
    info = client.attach_info or {}
    version = await client.open_file(str(target), language_id="python")
    with contextlib.suppress(asyncio.TimeoutError):
        await client.wait_for_diagnostics(str(target), version, timeout=60.0)
    hover = await asyncio.wait_for(
        client._send_request(
            "textDocument/hover",
            {"textDocument": {"uri": file_uri(str(target))}, "position": {"line": 4, "character": 14}},
        ),
        timeout=30.0,
    )
    out = {
        "broker_pid": os.getpid(),
        "server_pid": info.get("server_pid"),
        "reused": info.get("reused"),
        "hover": bool(hover and hover.get("contents")),
    }
    if mode == "graceful":
        await client.shutdown()
    return out


if __name__ == "__main__":
    socket_path, workspace, binary, mode = sys.argv[1:5]
    print(json.dumps(asyncio.run(main(socket_path, workspace, binary, mode))), flush=True)
    if mode == "abrupt":
        os._exit(0)  # no atexit, no finalizers: the socket just closes, like a dead worker
