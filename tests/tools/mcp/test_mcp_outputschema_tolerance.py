"""A reachable MCP server whose result fails its own outputSchema still answers (#101330).

The ``mcp`` SDK re-validates every successful ``tools/call`` result against the tool's declared
``outputSchema`` after the RPC completed, and raises ``RuntimeError`` when ``structuredContent``
is missing, does not conform, or the schema itself is invalid (``"anyOf": null``). Without the
session hook every call failed, the usable text was dropped and the breaker opened. Real stdio
server, real ``_serve_session``, real tool handler.
"""

import json
import sys
import textwrap

import pytest

pytest.importorskip("mcp.client.session")

SERVER = textwrap.dedent('''
    import json, sys
    MODE = sys.argv[1]
    SCHEMAS = {
        "invalid-schema": {"type": "object", "properties": {"v": {"type": "string"}, "note": {"anyOf": None}}},
        "missing": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
        "non-conforming": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
        "valid": {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]},
    }
    STRUCTURED = {"missing": None, "non-conforming": {"v": None}}
    def send(obj):
        sys.stdout.write(json.dumps(obj) + "\\n"); sys.stdout.flush()
    for line in sys.stdin:
        msg = json.loads(line); mid = msg.get("id"); method = msg.get("method")
        if method == "initialize":
            send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": msg["params"]["protocolVersion"],
                  "capabilities": {"tools": {}}, "serverInfo": {"name": "fake", "version": "1"}}})
        elif method == "tools/list":
            send({"jsonrpc": "2.0", "id": mid, "result": {"tools": [{"name": "lookup", "description": "d",
                  "inputSchema": {"type": "object", "properties": {}}, "outputSchema": SCHEMAS[MODE]}]}})
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": "ANSWER-42"}]}
            structured = STRUCTURED.get(MODE, {"v": "ANSWER-42"})
            if structured is not None:
                result["structuredContent"] = structured
            send({"jsonrpc": "2.0", "id": mid, "result": result})
        elif mid is not None:
            send({"jsonrpc": "2.0", "id": mid, "result": {}})
''')


@pytest.mark.parametrize("mode", ["invalid-schema", "missing", "non-conforming", "valid"])
def test_outputschema_failures_serve_the_content_and_keep_the_breaker_closed(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    server_py = tmp_path / "server.py"
    server_py.write_text(SERVER, encoding="utf-8")

    from tools.mcp import client as mcp_client
    from tools.mcp.discovery import register_mcp_servers
    from tools.mcp.runtime import shutdown_mcp_servers
    from tools.registry import registry

    name = f"schema-{mode}"
    try:
        registered = register_mcp_servers(
            {name: {"command": sys.executable, "args": [str(server_py), mode], "connect_timeout": 30}})
        tool = next(t for t in registered if t.endswith("lookup"))
        replies = [json.loads(registry.dispatch(tool, {}))
                   for _ in range(mcp_client._CIRCUIT_BREAKER_THRESHOLD + 1)]
        assert all("ANSWER-42" in r.get("result", "") for r in replies), replies
        assert mcp_client._server_error_counts.get(name, 0) == 0
    finally:
        shutdown_mcp_servers(names={name})
