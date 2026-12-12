"""``hermes-delegate`` — a stdio MCP server that lets an LLM UI delegate work to Hermes agents.

The server is a *thin* client: it speaks MCP on stdio to the calling app (Claude Desktop,
Cursor, Codex, …) and A2A v1.0 JSON-RPC over HTTP to a local Hermes gateway. It never imports
gateway internals and never runs an agent loop of its own — A2A inside the gateway is the single
dispatch engine.

Run it with ``python -m hermes_delegate`` (see ``plugins/platforms/a2a/MCP.md``).

Modules:

``client``
    The A2A JSON-RPC client (stdlib only) + endpoint/token resolution.
``tools``
    The MCP tool surface: one method per tool, written for an LLM caller.
``server``
    FastMCP wiring and the ``main()`` entry point.
"""

from __future__ import annotations

__all__ = ["client", "server", "tools"]

SERVER_NAME = "hermes-delegate"
"""Name the MCP client sees. Deliberately not ``mcp-serve`` — that name belongs to an unrelated
official plugin that only bridges conversations."""

__version__ = "1.0.0"
