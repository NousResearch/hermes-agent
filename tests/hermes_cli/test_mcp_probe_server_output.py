"""A failed stdio MCP probe quotes what the server wrote to stderr.

A server that hangs or exits before the handshake leaves only "timed out" or "Connection closed",
while the reason (a bad argument, a missing module) sits in mcp-stderr.log. ``hermes mcp test``,
the Desktop and the dashboard all show the probe's exception text, so the output rides there.
"""

import sys

import pytest

from hermes_cli.mcp_config import _probe_single_server


@pytest.mark.parametrize("script, expected", [
    ("import sys\nsys.stderr.write('Error: Cannot find module express\\n')\nsys.exit(1)\n",
     "The server wrote:\n  Error: Cannot find module express"),
    ("import sys\nsys.exit(1)\n", None),
], ids=["crash-with-output", "silent-crash"])
def test_failed_stdio_probe_quotes_the_server_output(tmp_path, monkeypatch, script, expected):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    server = tmp_path / "server.py"
    server.write_text(script, encoding="utf-8")

    with pytest.raises(Exception) as caught:
        _probe_single_server("broken", {"command": sys.executable, "args": [str(server)], "connect_timeout": 10})

    message = str(caught.value)
    if expected:
        assert expected in message and "starting MCP server" not in message
    else:
        assert "The server wrote" not in message
