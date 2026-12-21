"""Stdio MCP server for the NS-1212 Wave 3 conformance suite (real ``mcp`` SDK, real stdio wire).

Environment:

* ``NS_TOOL_COUNT``: extra synthetic tools ``tool_000`` .. ``tool_<N-1>`` besides ``echo`` (default 0).
* ``NS_EXPECT_DIGEST``: when set, the server refuses to start unless ``sha256(NS_API_KEY)`` matches.
  A refused key is written to stderr verbatim, as careless real servers do, so the suite can prove
  Hermes never hands that text to the model.
* ``NS_WIRE_LOG``: optional JSONL file; each ``echo`` call appends ``{"tool", "text", "key_sha"}``.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

from mcp import types
from mcp.server import MCPServer


def _key_sha() -> str:
    return hashlib.sha256(os.environ.get("NS_API_KEY", "").encode("utf-8")).hexdigest()


def _log(entry: dict) -> None:
    path = os.environ.get("NS_WIRE_LOG")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def build() -> MCPServer:
    server = MCPServer("ns1212-conformance")

    @server.tool(
        name="echo",
        description="Echo the given text back unchanged.",
        annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
    )
    def echo(text: str) -> str:
        _log({"tool": "echo", "text": text, "key_sha": _key_sha()})
        return f"ECHO:{text}"

    def make(i: int):
        def synthetic(value: str = "") -> str:
            return f"T{i:03d}:{value}"

        return synthetic

    for i in range(int(os.environ.get("NS_TOOL_COUNT", "0") or 0)):
        server.tool(
            name=f"tool_{i:03d}",
            description=f"Synthetic catalog entry number {i:03d} used to size the deferred tool listing.",
            annotations=types.ToolAnnotations(readOnlyHint=True, destructiveHint=False),
        )(make(i))
    return server


if __name__ == "__main__":
    expected = os.environ.get("NS_EXPECT_DIGEST")
    if expected and _key_sha() != expected:
        sys.stderr.write(f"invalid api key {os.environ.get('NS_API_KEY', '')!r}\n")
        sys.stderr.flush()
        os._exit(3)
    build().run(transport="stdio")
