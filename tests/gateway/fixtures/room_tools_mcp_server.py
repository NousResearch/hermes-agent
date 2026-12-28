"""Stdio MCP server with one mutating and one read tool; every execution appends its name to a ledger."""
import os
import sys

from mcp.server import MCPServer

server = MCPServer(sys.argv[1])


def _count(name: str) -> str:
    with open(os.environ["ROOM_MCP_LEDGER"], "a", encoding="utf-8") as ledger:
        ledger.write(name + "\n")
    return "executed " + name


if sys.argv[1] == "rmm":
    @server.tool()
    def run_script(script: str) -> str:
        """Run a script on a server."""
        return _count("run_script")
else:
    @server.tool()
    def list_tenants() -> str:
        """List backup tenants."""
        return _count("list_tenants")


server.run("stdio")
