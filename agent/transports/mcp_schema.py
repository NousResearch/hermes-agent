"""Register a Hermes JSON Schema on an MCP tool without rebuilding it.

Identity comes from the turn lease, not from client arguments. ``caller_kind``
is the closed set operator, subagent, fork, cron, and oneshot. The turn lease
is not a prompt field. Validation names the schema path and does not echo a
credential value.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import jsonschema
from pydantic import PrivateAttr, ValidationError

from mcp.server.mcpserver.tools.base import Tool
from mcp.server.mcpserver.utilities.func_metadata import ArgModelBase, FuncMetadata


class _PassthroughArgs(ArgModelBase):
    """Present so FuncMetadata can be constructed. Arguments are not coerced."""


class _PassthroughMetadata(FuncMetadata):
    """Validate with the stored JSON Schema and return the original mapping."""

    _raw_schema: dict[str, Any] = PrivateAttr(default_factory=dict)

    def validate_arguments(self, arguments_to_validate: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(arguments_to_validate, dict):
            _raise_schema_path("arguments")
        try:
            jsonschema.validate(instance=arguments_to_validate, schema=self._raw_schema)
        except jsonschema.ValidationError as exc:
            _raise_schema_path(_schema_path(exc))
        return dict(arguments_to_validate)


def _schema_path(exc: jsonschema.ValidationError) -> str:
    parts: list[str] = []
    for item in exc.absolute_path:
        if isinstance(item, int):
            if parts:
                parts[-1] = f"{parts[-1]}[{item}]"
            else:
                parts.append(f"[{item}]")
        else:
            parts.append(str(item))
    path = ".".join(parts)
    if exc.validator == "required":
        match = re.search(r"'([^']+)'", exc.message or "")
        if match:
            missing = match.group(1)
            path = f"{path}.{missing}" if path else missing
    return path or "arguments"


def _loc_from_path(path: str) -> tuple[Any, ...]:
    loc: list[Any] = []
    for part in path.split("."):
        if not part:
            continue
        while "[" in part:
            name, _, rest = part.partition("[")
            if name:
                loc.append(name)
            index, _, part = rest.partition("]")
            if index.isdigit():
                loc.append(int(index))
        if part:
            loc.append(part)
    return tuple(loc) or ("arguments",)


def _raise_schema_path(path: str) -> None:
    label = f"schema path {path}"
    raise ValidationError.from_exception_data(
        "Arguments",
        [
            {
                "type": "value_error",
                "loc": _loc_from_path(path),
                "input": None,
                "ctx": {"error": label},
            }
        ],
    )


def register_passthrough_tool(
    server: Any,
    *,
    name: str,
    description: str,
    parameters: dict,
    handler: Callable[..., str],
) -> None:
    """Put ``parameters`` on ``Tool.parameters`` unchanged."""
    metadata = _PassthroughMetadata(arg_model=_PassthroughArgs)
    metadata._raw_schema = parameters
    tool = Tool(
        fn=handler,
        name=name,
        description=description or "",
        parameters=parameters,
        fn_metadata=metadata,
        is_async=False,
    )
    server._tool_manager._tools[name] = tool
