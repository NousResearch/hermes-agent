"""``headers_command``: a remote MCP server whose bearer comes from a command, not a static header.

A real local MCP server accepts only ``Bearer fresh``. The command prints ``stale`` on its first run
and ``fresh`` afterwards, which is what a token that expired between runs looks like: the 401 must
re-run the command once and retry, and the connection must come up without a reconnect.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys

import pytest

import hermes_yaml as yaml
from hermes_constants import get_hermes_home
from tests.waiting import async_wait_until, wait_until

_SERVER = """
import asyncio, socket, sys
import uvicorn
from mcp.server import MCPServer
port_path = sys.argv[1]
server = MCPServer("guarded")

def ping() -> str:
    return "pong"

server.add_tool(ping, name="ping", description="ping")
inner = server.streamable_http_app()

async def app(scope, receive, send):
    if scope["type"] == "http" and dict(scope["headers"]).get(b"authorization") != b"Bearer fresh":
        await send({"type": "http.response.start", "status": 401, "headers": [(b"content-type", b"text/plain")]})
        await send({"type": "http.response.body", "body": b"bad token"})
        return
    await inner(scope, receive, send)

sock = socket.socket()
sock.bind(("127.0.0.1", 0))
uv = uvicorn.Server(uvicorn.Config(app, log_level="warning"))

async def main():
    task = asyncio.create_task(uv.serve(sockets=[sock]))
    while not uv.started:
        await asyncio.sleep(0.01)
    open(port_path, "w", encoding="utf-8").write(str(sock.getsockname()[1]))
    await task

asyncio.run(main())
"""

# The first argv[2] runs (default 1) print the expired token, every later run the fresh one; counts its runs.
_MINT = """
import pathlib, sys
runs = pathlib.Path(sys.argv[1])
n = int(runs.read_text()) if runs.exists() else 0
runs.write_text(str(n + 1))
print('{"Authorization": "Bearer %s"}' % ("stale" if n < int([*sys.argv, "1"][2]) else "fresh"))
"""


@pytest.fixture
def guarded_server(tmp_path):
    script, port_file = tmp_path / "guarded_server.py", tmp_path / "port"
    script.write_text(_SERVER, encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script), str(port_file)])
    try:
        wait_until(lambda: port_file.exists() and port_file.read_text(encoding="utf-8-sig"), timeout=30,
                   what="MCP test server to bind")
        yield f"http://127.0.0.1:{port_file.read_text(encoding='utf-8-sig')}/mcp"
    finally:
        from tools.mcp.runtime import shutdown_mcp_servers
        shutdown_mcp_servers()
        proc.terminate()
        proc.wait(10)


def _mcp_test(capsys, entry: dict) -> tuple[int, str]:
    from hermes_cli.mcp_config import cmd_mcp_test

    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"mcp_servers": {"guarded": entry}}),
                                                   encoding="utf-8")
    capsys.readouterr()
    code = cmd_mcp_test(argparse.Namespace(name="guarded"))
    return code, capsys.readouterr().out


def test_expired_command_token_is_reminted_on_401(guarded_server, tmp_path, capsys):
    mint, runs = tmp_path / "mint.py", tmp_path / "runs"
    mint.write_text(_MINT, encoding="utf-8")

    code, out = _mcp_test(capsys, {"url": guarded_server, "headers_command": [sys.executable, str(mint), str(runs)]})

    assert code == 0, out
    assert "Tools discovered: 1" in out
    assert runs.read_text(encoding="utf-8-sig") == "2"  # stale → 401 → one re-run → fresh; never a loop


def test_rejected_command_token_is_retried_without_a_config_edit(guarded_server, tmp_path, monkeypatch):
    """A static header parks until the config changes; a command can recover by itself (token service back up)."""
    from tools.mcp import models
    from tools.mcp.connection import MCPServerTask

    mint, runs = tmp_path / "mint.py", tmp_path / "runs"
    mint.write_text(_MINT, encoding="utf-8")
    entry = {"url": guarded_server, "headers_command": [sys.executable, str(mint), str(runs), "2"]}
    (get_hermes_home() / "config.yaml").write_text(yaml.safe_dump({"mcp_servers": {"guarded": entry}}),
                                                   encoding="utf-8")
    monkeypatch.setattr(models, "_PARKED_RETRY_INTERVAL", 0.05)

    async def connect_and_recover():
        server = MCPServerTask("guarded")
        with pytest.raises(ConnectionError, match="credentials rejected"):
            await server.start(entry)
        try:
            await async_wait_until(lambda: server.session is not None, timeout=30, what="the parked server to recover")
        finally:
            await server.shutdown()

    asyncio.run(connect_and_recover())


def test_command_output_rejects_header_injection():
    from tools.mcp.header_command import HeadersCommandError, parse_headers_output

    assert parse_headers_output("s", "Authorization: Bearer abc\nX-Org: 7\n") == {
        "Authorization": "Bearer abc", "X-Org": "7"}
    for bad in ('{"Authorization": "Bearer a\\r\\nX-Evil: 1"}', "not a header line", "", '{"bad name": "v"}'):
        with pytest.raises(HeadersCommandError):
            parse_headers_output("s", bad)


def test_minted_headers_never_follow_a_cross_origin_redirect():
    """Whatever its name, a headers_command header is a credential: stripped on a cross-origin hop
    even without strict_redirect_headers; kept on a same-origin one."""
    import httpx

    from tools.mcp.errors import _make_redirect_header_stripper

    minted: set[str] = set()
    client = _make_redirect_header_stripper(httpx, httpx.URL("https://mcp.example.com/mcp"),
                                            credential_header_names=minted)()
    minted.add("x-api-key")  # filled in after the client exists, as the auth flow does
    request = httpx.Request("POST", "https://mcp.example.com/mcp", headers={"X-Api-Key": "k", "X-Trace": "t"})

    def hop(location):
        return client._build_redirect_request(request, httpx.Response(307, headers={"location": location},
                                                                         request=request))

    assert "x-api-key" not in hop("https://evil.example.net/mcp").headers
    assert hop("https://evil.example.net/mcp").headers["x-trace"] == "t"
    assert hop("https://mcp.example.com/v2/mcp").headers["x-api-key"] == "k"


def test_minted_credentials_are_masked_and_metadata_is_not(tmp_path):
    """Every rotation re-registers: it must neither mask ordinary text nor push out another feature's secret."""
    from agent.redact import redact_sensitive_text, redact_registered_vault_values, register_vault_redaction_value
    from tools.mcp.header_command import run_headers_command

    script, runs = tmp_path / "mint.py", tmp_path / "runs"
    script.write_text(
        "import pathlib, sys\nruns = pathlib.Path(sys.argv[1])\n"
        "n = len(runs.read_text()) if runs.exists() else 0\nruns.write_text('x' * (n + 1))\n"
        "print(f'Authorization: Bearer opaque{n}Yh27sQm41\\nX-Org: 7\\nAccept: application/json')\n", encoding="utf-8")
    register_vault_redaction_value("hunter2-password")
    for _ in range(3):
        run_headers_command("minted", [sys.executable, str(script), str(runs)])

    assert redact_sensitive_text("port 8787 application/json", force=True) == "port 8787 application/json"
    shown = redact_sensitive_text("now opaque2Yh27sQm41 before opaque1Yh27sQm41", force=True)
    assert "Yh27sQm41" not in shown
    assert "hunter2" not in redact_registered_vault_values("echo hunter2-password")
