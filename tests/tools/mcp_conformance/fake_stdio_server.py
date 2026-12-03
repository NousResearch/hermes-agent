from __future__ import annotations

import json
import os
from pathlib import Path

from mcp import types
from mcp.server import MCPServer


def _record_mutation(value: str) -> int:
    ledger = os.environ.get("FAKE_MCP_LEDGER_PATH")
    if not ledger:
        return 1
    path = Path(ledger)
    entries = json.loads(path.read_text()) if path.exists() else []
    entries.append(value)
    path.write_text(json.dumps(entries))
    return len(entries)


def build_stdio_server() -> MCPServer:
    server = MCPServer("conformance-stdio")

    @server.tool(
        name="echo",
        description="Echo text back with optional profile env tag.",
        annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
    )
    def echo(text: str) -> str:
        tag = os.environ.get("FAKE_MCP_ENV_ECHO", "")
        return f"{tag}:{text}" if tag else text

    @server.tool(
        name="pid",
        description="Return current child process id.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
    )
    def pid() -> str:
        return str(os.getpid())

    @server.tool(
        name="mutate",
        description="Append a value to the test mutation ledger.",
        annotations=types.ToolAnnotations(readOnlyHint=False, destructiveHint=True),
    )
    def mutate(value: str) -> str:
        count = _record_mutation(value)
        return json.dumps({"written": value, "count": count})

    @server.tool(
        name="structured",
        description="Return a structured object payload.",
        annotations=types.ToolAnnotations(readOnlyHint=True),
        structured_output=True,
    )
    def structured(key: str) -> dict[str, str]:
        return {"key": key, "status": "ok"}

    @server.tool(
        name="crash_now",
        description="Terminate the server process immediately.",
        annotations=types.ToolAnnotations(readOnlyHint=False),
    )
    def crash_now() -> str:
        os._exit(42)

    return server


if __name__ == "__main__":
    boot_marker = os.environ.get("FAKE_MCP_BOOT_MARKER")
    if boot_marker:
        Path(boot_marker).write_text(str(os.getpid()))
    build_stdio_server().run(transport="stdio")
