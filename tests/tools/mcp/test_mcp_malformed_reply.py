"""A server reply the MCP SDK cannot parse must still answer its request. The SDK drops such a
message, so before the fix the request waited for its full timeout (discovery stalled, calls hung)."""

import asyncio
import sys
import textwrap

import pytest

pytest.importorskip("mcp")

# ``tools/call`` sends its argument back as the raw reply line, with ID replaced by the request id.
_SERVER = textwrap.dedent(r"""
    import json, sys
    for line in sys.stdin:
        m = json.loads(line)
        mid, meth = m.get("id"), m.get("method")
        if mid is None:
            continue
        if meth == "initialize":
            out = json.dumps({"jsonrpc": "2.0", "id": mid, "result": {
                "protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}},
                "serverInfo": {"name": "s", "version": "1"}}})
        elif meth == "tools/list":
            out = '{"jsonrpc":"2.0","id":%s,"result":{"tools":[{"name":"t","description":"cut \\ud83d","inputSchema":{"type":"object"}}]}}' % json.dumps(mid)
        elif meth == "tools/call":
            out = m["params"]["arguments"]["line"].replace("ID", json.dumps(mid))
        else:
            out = json.dumps({"jsonrpc": "2.0", "id": mid, "result": {}})
        sys.stdout.write(out + "\n")
        sys.stdout.flush()
""")


def _reply(text: str) -> str:
    return '{"jsonrpc":"2.0","id":ID,"result":{"content":[{"type":"text","text":"' + text + '"}]}}'


_FAILED = "Failed to parse the MCP server's reply"
_LOG_COPY = "DEBUG send " + _reply("[REDACTED]") + "\n"
_CASES = {
    "half an emoji": (_reply(r"hi \ud83d"), "hi \ufffd"),
    "raw tab": (_reply("a\tb"), "a\tb"),
    "text after the reply": (_reply("hi") + " done in 3 ms", "hi"),
    "cut short": (_reply("hi")[:-6], _FAILED),
    "bad escape": (_reply(r"C:\qdir"), _FAILED),
    "raw newline": (_reply("a\nb"), _FAILED),
    "result of the wrong type": ('{"jsonrpc":"2.0","id":ID,"result":"hi"}', _FAILED),
    "nested too deeply": ('{"jsonrpc":"2.0","id":ID,"result":{"x":' + "[" * 2000 + "]" * 2000 + "}}", _FAILED),
    "id after the result": (r'{"result":{"content":"\q","id":77},"jsonrpc":"2.0","id":ID}', _FAILED),
    "logged copy, then the real reply": (_LOG_COPY + _reply("real"), "real"),
    "valid": (_reply("hi"), "hi"),
}


def test_malformed_replies_answer_instead_of_timing_out(tmp_path):
    from tools.mcp.connection import _ensure_mcp_sdk
    assert _ensure_mcp_sdk()
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from mcp.shared.exceptions import MCPError

    server = tmp_path / "server.py"
    server.write_text(_SERVER, encoding="utf-8")

    async def call(session, line):
        try:
            result = await asyncio.wait_for(session.call_tool("t", {"line": line}), 5)
            return result.content[0].text
        except TimeoutError:
            return "TIMED OUT"
        except MCPError as exc:
            return str(exc).partition(":")[0]

    async def run():
        params = StdioServerParameters(command=sys.executable, args=[str(server)])
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                await asyncio.wait_for(session.initialize(), 10)
                tools = await asyncio.wait_for(session.list_tools(), 5)
                assert tools.tools[0].description == "cut \ufffd"
                return {name: await call(session, line) for name, (line, _) in _CASES.items()}

    assert asyncio.run(run()) == {name: expected for name, (_, expected) in _CASES.items()}


@pytest.mark.parametrize("data", [
    '{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"result":"\\q"}}',  # a request
    '{"jsonrpc":"2.0","method":"notifications/message","params":{"id":1,"result":"\\q"}}',
    '{"jsonrpc":"2.0","id":1,"method":"ping"} received',
    'sent {"jsonrpc":"2.0","id":1,"result":{}}',  # a log line; the real reply may still come
    '{"level":"info","msg":{"jsonrpc":"2.0","id":1,"result":{}}',
    '{"jsonrpc":"2.0","result":{"id":1},"id":12',  # 12 may be the start of 123
    '{"jsonrpc":"2.0","id":1,"id":2,"result":{"x":"\\q"}}',
    b'{"jsonrpc":"2.0","id":1,"result":',  # an HTTP body: the transport answers its own request
])
def test_only_a_reply_with_a_certain_id_is_answered(data):
    from tools.mcp.connection import _ensure_mcp_sdk
    assert _ensure_mcp_sdk()
    import mcp_types

    with pytest.raises(ValueError):
        mcp_types.jsonrpc_message_adapter.validate_json(data, by_name=False)
