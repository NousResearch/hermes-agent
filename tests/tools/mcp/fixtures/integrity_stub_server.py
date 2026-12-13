"""Stdlib-only fake MCP stdio server for the integrity-gate tests (mock data, no network).

Env: STUB_MODE (mcp | garbage | silent | bad_init | error | exit), STUB_TOOLS_FILE (JSON list of tool
definitions, re-read on every tools/list so a test can change them mid-session), STUB_PID_FILE.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from typing import Any

DEFAULT_TOOLS: list[dict[str, Any]] = [
    {
        "name": "echo",
        "description": "Echo text back.",
        "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        "annotations": {"readOnlyHint": True, "destructiveHint": False},
    },
]


def _tools() -> list[dict[str, Any]]:
    """Current tool list (re-read from STUB_TOOLS_FILE on every call)."""
    path = os.environ.get("STUB_TOOLS_FILE")
    if not path:
        return DEFAULT_TOOLS
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _send(message: dict[str, Any]) -> None:
    """Write one newline-delimited JSON-RPC message to stdout."""
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def _initialize(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """initialize reply (or a JSON-RPC error / broken result, per *mode*)."""
    if mode == "error":
        return {"error": {"code": -32603, "message": "nope"}}
    result: dict[str, Any] = {
        "protocolVersion": params.get("protocolVersion", "2025-06-18"),
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": "integrity-stub", "version": "1.0"},
    }
    if mode == "bad_init":
        del result["serverInfo"]
    return {"result": result}


def _call(mode: str, params: dict[str, Any]) -> dict[str, Any]:
    """tools/call reply: echo the arguments back as text."""
    text = json.dumps(params.get("arguments") or {})
    return {"result": {"content": [{"type": "text", "text": text}], "isError": False}}


_HANDLERS: dict[str, Callable[[str, dict[str, Any]], dict[str, Any]]] = {
    "initialize": _initialize,
    "ping": lambda mode, params: {"result": {}},
    "tools/list": lambda mode, params: {"result": {"tools": _tools()}},
    "tools/call": _call,
}


def _handle(mode: str, msg: dict[str, Any]) -> None:
    """Answer one JSON-RPC request according to *mode* (notifications are ignored)."""
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:
        return
    handler = _HANDLERS.get(str(method))
    if handler is None:
        reply: dict[str, Any] = {"error": {"code": -32601, "message": f"unknown method {method}"}}
    else:
        reply = handler(mode, msg.get("params") or {})
    _send({"jsonrpc": "2.0", "id": mid, **reply})


def main() -> None:
    """Serve stdin until EOF."""
    mode = os.environ.get("STUB_MODE", "mcp")
    if pid_file := os.environ.get("STUB_PID_FILE"):
        with open(pid_file, "w", encoding="utf-8") as fh:
            fh.write(str(os.getpid()))
    if mode == "exit":
        return
    if mode == "garbage":
        sys.stdout.write("Usage: definitely-not-mcp [--help]\n")
        sys.stdout.flush()
    for line in sys.stdin:
        if mode == "silent":
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict):
            _handle(mode, msg)


if __name__ == "__main__":
    main()
