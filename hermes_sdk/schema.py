"""Build a tool's JSON schema from a typed Python function.

Pure: a function and its docstring in, a ``{"name", "description", "parameters"}`` dict out. The model
reads ``description`` to decide when to call the tool, so it comes from the docstring's first paragraph;
each parameter's description comes from the Google-style ``Args:`` section.
"""

from __future__ import annotations

import enum
import inspect
import re
import types
import typing
from dataclasses import dataclass
from typing import Any, Callable, Literal, Union

__all__ = ["ToolSpec", "tool_spec"]

_SCALARS: dict[type, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}
_ARG_LINE = re.compile(r"^\s{2,}(\w+)(?:\s*\([^)]*\))?:\s*(.*)$")
_SECTION = re.compile(r"^(Args|Arguments|Parameters|Returns|Raises|Yields|Examples?|Notes?):\s*$")


@dataclass(frozen=True)
class ToolSpec:
    """What the registry needs to know about a tool, read from its function."""

    name: str
    description: str
    parameters: dict[str, Any]
    is_async: bool

    def schema(self) -> dict[str, Any]:
        return {"name": self.name, "description": self.description, "parameters": self.parameters}


def tool_spec(fn: Callable[..., Any], *, name: str | None = None, description: str | None = None) -> ToolSpec:
    """Read ``fn``'s signature, type hints and docstring into a :class:`ToolSpec`.

    Raises ``TypeError`` when a parameter has no type hint or a hint with no JSON schema equivalent, so a
    plugin fails at load, where its author sees it, instead of handing the model a vague schema.
    """
    summary, arg_docs = _parse_docstring(inspect.getdoc(fn) or "")
    hints = typing.get_type_hints(fn, include_extras=False)
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param in inspect.signature(fn).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        if param.name not in hints:
            raise TypeError(f"tool {fn.__name__!r}: parameter {param.name!r} needs a type hint")
        prop = _json_schema(hints[param.name], where=f"{fn.__name__}.{param.name}")
        if param.name in arg_docs:
            prop["description"] = arg_docs[param.name]
        if param.default is param.empty:
            required.append(param.name)
        elif param.default is not None:
            prop["default"] = param.default.value if isinstance(param.default, enum.Enum) else param.default
        properties[param.name] = prop
    parameters: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        parameters["required"] = required
    return ToolSpec(
        name=name or fn.__name__,
        description=description or summary,
        parameters=parameters,
        is_async=inspect.iscoroutinefunction(fn),
    )


def _json_schema(hint: Any, *, where: str) -> dict[str, Any]:
    if hint in _SCALARS:
        return {"type": _SCALARS[hint]}
    if isinstance(hint, type) and issubclass(hint, enum.Enum):
        return {"type": "string", "enum": [member.value for member in hint]}
    origin, args = typing.get_origin(hint), typing.get_args(hint)
    if origin is Literal:
        return {"type": _SCALARS.get(type(args[0]), "string"), "enum": list(args)}
    if origin in (Union, types.UnionType):
        present = [arg for arg in args if arg is not type(None)]
        if len(present) == 1:
            return _json_schema(present[0], where=where)
        return {"anyOf": [_json_schema(arg, where=where) for arg in present]}
    if hint is list or origin is list:
        return {"type": "array", "items": _json_schema(args[0], where=where)} if args else {"type": "array"}
    if hint is dict or origin is dict:
        return {"type": "object"}
    raise TypeError(f"tool parameter {where}: no JSON schema for type hint {hint!r}")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """The first paragraph, and each ``Args:`` entry (continuation lines joined)."""
    summary = doc.split("\n\n", 1)[0].replace("\n", " ").strip()
    args: dict[str, str] = {}
    current: str | None = None
    in_args = False
    for line in doc.splitlines():
        section = _SECTION.match(line.strip())
        if section:
            in_args = section.group(1) in {"Args", "Arguments", "Parameters"}
            current = None
            continue
        if not in_args:
            continue
        match = _ARG_LINE.match(line)
        if match:
            current = match.group(1)
            args[current] = match.group(2).strip()
        elif current and line.strip():
            args[current] = f"{args[current]} {line.strip()}".strip()
    return summary, args
