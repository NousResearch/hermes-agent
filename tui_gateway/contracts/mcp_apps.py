"""Contracts for the MCP Apps host methods (``tui_gateway/methods_mcp_apps.py``, stable spec 2026-01-26).

Every request names its view by ``view_token``, the unguessable per-view capability the gateway put
on that call's ``tool.complete`` event (never a tool-call id). MCP results travel as the SDK
produced them (camelCase MCP keys inside an open model)."""

from __future__ import annotations

from pydantic import Field

from .base import JsonValue, Result, WireEnum
from .common import OpenModel, SessionParams
from .registry import method


class McpAppViewParams(SessionParams):
    view_token: str = Field(min_length=16, max_length=128)


class McpAppViewStatus(WireEnum):
    pending = "pending"
    result = "result"
    cancelled = "cancelled"


class McpAppViewResult(Result):
    """``html``: the view's ``ui://`` document, or None when it could not be read (the Desktop then
    shows the text result alone). ``arguments`` are what the server received; ``result`` is the raw
    ``CallToolResult`` once the call settled."""

    status: McpAppViewStatus
    resource_uri: str
    html: str | None = None
    tool: dict[str, JsonValue]
    arguments: dict[str, JsonValue]
    result: dict[str, JsonValue] | None = None


method(
    "mcp.app.view",
    params=McpAppViewParams,
    result=McpAppViewResult,
    doc="An MCP App view of one model tool call: its HTML, arguments and raw result.",
)


class McpAppReadResourceParams(McpAppViewParams):
    uri: str = Field(min_length=1, max_length=2048)


class McpAppReadResourceResult(OpenModel):
    """The SDK ``ReadResourceResult`` unchanged."""

    contents: list[JsonValue]


method(
    "mcp.app.read_resource",
    params=McpAppReadResourceParams,
    result=McpAppReadResourceResult,
    doc="``resources/read`` of a ``ui://`` resource on the server the view's call ran on.",
)


class McpAppCallToolParams(McpAppViewParams):
    name: str = Field(min_length=1, max_length=256)
    arguments: dict[str, JsonValue] | None = None


class McpAppCallToolResult(OpenModel):
    """The SDK ``CallToolResult`` unchanged."""

    content: list[JsonValue] = Field(default_factory=list)


method(
    "mcp.app.call_tool",
    params=McpAppCallToolParams,
    result=McpAppCallToolResult,
    doc="``tools/call`` from a view, on its call's server, through the same trust gate as a model call.",
)
