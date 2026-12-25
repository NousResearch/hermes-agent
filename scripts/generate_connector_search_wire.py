#!/usr/bin/env python3
"""Render the connector search wire models from the published OpenAPI document.

    python scripts/generate_connector_search_wire.py tests/fixtures/connector_search_openapi.json \\
        > tools/connectors/gateway/_generated_search_wire.py

Reads the document from the path given, or from stdin when the argument is ``-`` or absent.

The response schema says what a current gateway sends; ``x-legacy-alternatives`` says what an older
one may send instead. The client reads both, so a response field is required only when the schema
requires it and no legacy alternative omits it. Bounds, patterns and closed objects are the
producer's promises: the client checks presence and type only, because a stricter reader turns a
gateway upgrade into a failed search, and the gateway trims text with ECMAScript rules Python's
``str.strip`` does not share.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from typing import Any

OPERATION = ("/v1/connectors/search", "post")


@dataclass(frozen=True)
class Model:
    name: str
    side: str  # "request" or "response"
    paths: tuple[str, ...]  # schema locations merged into one model, in field order
    base: str = ""
    only: tuple[str, ...] = ()  # wire names this model takes; empty takes all


# ``results[]`` is an array item, ``schemas.*`` a map value, ``sources.native`` a named property.
MODELS = (
    Model("ConnectorSearchQuery", "request", ("queries[]",)),
    Model("ConnectorSearchRequest", "request", ("",)),
    # The /schemas route answers with this subset of a search schema.
    Model("ConnectorToolSchema", "response", ("schemas.*",),
          only=("connector", "tool", "description", "inputSchema", "fileDownloadable")),
    Model("SearchToolSchema", "response", ("schemas.*",), base="ConnectorToolSchema"),
    Model("ConnectorSearchResult", "response", ("results[]",)),
    Model("ConnectorConnectionStatus", "response", ("connections[]", "knownConnectors[]")),
    Model("SearchSourceStatus", "response", ("sources.native", "sources.composio")),
    Model("ConnectorSearchResponse", "response", ("",)),
)

# Client decisions the document cannot state, keyed by (model, wire name). Each must name a field
# the document still has, so a contract change that removes one fails generation.
SKIPPED = {
    ("SearchToolSchema", "retryPolicy"),  # nothing in the client reads it yet
}
TYPES = {
    # x-legacy-alternatives.knownConnectors: older gateways list bare slugs.
    ("ConnectorSearchResponse", "knownConnectors"): "list[str | ConnectorConnectionStatus]",
    # A source this client does not know still reports a status, and any status but "ok" degrades.
    ("ConnectorSearchResponse", "sources"): "dict[str, SearchSourceStatus]",
    ("SearchSourceStatus", "status"): "str",
}
DEFAULTS = {
    ("SearchToolSchema", "toolkitComplete"): False,  # absent: the listing may be partial
    ("ConnectorConnectionStatus", "description"): "",  # knownConnectors rows carry none
}
# x-legacy-alternatives entries that relax one response field, by legacy key.
LEGACY_NULLABLE = {"tools": ("ConnectorSearchResult", "tools")}  # omitted or null: the group degrades
LEGACY_NOT_NULL = {"useCase": ("ConnectorSearchResult", "useCase")}  # may be omitted, never null

_SCALARS = {"string": "str", "boolean": "bool", "integer": "int", "number": "float"}
_SUPPORTED_KEYS = {"type", "properties", "required", "items", "additionalProperties", "enum", "description",
                   "readOnly", "minLength", "maxLength", "minItems", "maxItems", "minimum", "maximum",
                   "pattern", "format", "x-normalization", "example"}


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _child(node: dict[str, Any], segment: str) -> dict[str, Any]:
    if segment.endswith("[]"):
        node = _child(node, segment[:-2]) if segment[:-2] else node
        return node["items"]
    if segment == "*":
        return node["additionalProperties"]
    return node["properties"][segment]


def _resolve(root: dict[str, Any], path: str) -> dict[str, Any]:
    node = root
    for segment in filter(None, re.split(r"\.|(?<=\[\])", path)):
        node = _child(node, segment)
    return node


def _join(path: str, name: str) -> str:
    return f"{path}.{name}" if path else name


def _check_keywords(node: dict[str, Any], where: str) -> None:
    unknown = set(node) - _SUPPORTED_KEYS
    if unknown:
        raise SystemExit(f"{where}: unsupported schema keywords {sorted(unknown)}")


def _owner(path: str) -> str:
    owners = [m.name for m in MODELS if path in m.paths and not m.only]
    if not owners:
        raise SystemExit(f"{path}: no model takes this object")
    return owners[0]


def _python_type(node: dict[str, Any], path: str) -> str:
    _check_keywords(node, path)
    if "enum" in node:
        return "Literal[" + ", ".join(json.dumps(value) for value in node["enum"]) + "]"
    kind = node.get("type")
    if kind in _SCALARS:
        return _SCALARS[kind]
    if kind == "array":
        return f"list[{_python_type(node['items'], path + '[]')}]"
    if kind == "object":
        if "properties" in node:
            return _owner(path)
        values = node.get("additionalProperties", {})
        return "dict[str, Any]" if values in ({}, True) else f"dict[str, {_python_type(values, path + '.*')}]"
    raise SystemExit(f"{path}: unsupported schema type {kind!r}")


@dataclass(frozen=True)
class Field:
    wire: str
    annotation: str
    default: Any  # _REQUIRED, None, or a JSON value
    reject_null: bool = False


_REQUIRED = object()


def _fields(model: Model, root: dict[str, Any], legacy: dict[str, Any], taken: set[str]) -> list[Field]:
    omitted = legacy.get("omittedDefaults", {})
    nullable = {target for key, target in LEGACY_NULLABLE.items() if key in legacy}
    not_null = {target for key, target in LEGACY_NOT_NULL.items() if key in legacy}
    nodes = [(path, _resolve(root, path)) for path in model.paths]
    order: dict[str, tuple[str, dict[str, Any]]] = {}
    for path, node in nodes:
        _check_keywords(node, path or "<root>")
        for wire, schema in node["properties"].items():
            order.setdefault(wire, (path, schema))
    fields = []
    for wire, (path, schema) in order.items():
        key = (model.name, wire)
        if key in SKIPPED or wire in taken or (model.only and wire not in model.only):
            continue
        annotation = TYPES.get(key) or _python_type(schema, _join(path, wire))
        required = all(wire in node.get("required", ()) for _, node in nodes)
        legacy_default = next((omitted[_join(p, wire)] for p, _ in nodes if _join(p, wire) in omitted), _REQUIRED)
        if model.side == "request":
            default = _REQUIRED if required else None
        elif key in nullable or key in not_null:
            default = None
        elif legacy_default is not _REQUIRED:
            default = legacy_default
        elif key in DEFAULTS:
            default = DEFAULTS[key]
        else:
            default = _REQUIRED if required else None
        fields.append(Field(wire, annotation, default, reject_null=key in not_null))
    return fields


def _check_policy(by_model: dict[str, set[str]]) -> None:
    for model, wire in (*SKIPPED, *TYPES, *DEFAULTS, *LEGACY_NULLABLE.values(), *LEGACY_NOT_NULL.values()):
        if wire not in by_model.get(model, set()):
            raise SystemExit(f"client policy names {model}.{wire}, which the document no longer has")


def _field_line(field: Field) -> str:
    name = _snake(field.wire)
    annotation = field.annotation if field.default is not None else f"{field.annotation} | None"
    args = []
    if field.default is _REQUIRED:
        pass
    elif isinstance(field.default, (list, dict)):
        if field.default:
            raise SystemExit(f"{field.wire}: a non-empty default is not supported")
        args.append(f"default_factory={type(field.default).__name__}")
    else:
        literal = json.dumps(field.default) if isinstance(field.default, str) else repr(field.default)
        args.append(f"default={literal}")
    if name != field.wire:
        args.append(f"alias={json.dumps(field.wire)}")
    if not args:
        return f"    {name}: {annotation}"
    if len(args) == 1 and args[0].startswith("default="):
        return f"    {name}: {annotation} = {args[0].removeprefix('default=')}"
    return f"    {name}: {annotation} = Field({', '.join(args)})"


def _null_validator(field: Field) -> list[str]:
    name = _snake(field.wire)
    return [
        "",
        f"    @field_validator({json.dumps(name)})",
        "    @classmethod",
        f"    def _reject_null_{name}(cls, value: Optional[str]) -> str:",
        "        if value is None:",
        f"            raise ValueError({json.dumps(field.wire + ' must be a string when present')})",
        "        return value",
    ]


def render(document: dict[str, Any]) -> str:
    if not str(document.get("openapi", "")).startswith("3.0."):
        raise SystemExit("expected an OpenAPI 3.0 document")
    path, method = OPERATION
    operation = document["paths"][path][method]
    request = operation["requestBody"]["content"]["application/json"]["schema"]
    response = operation["responses"]["200"]["content"]["application/json"]["schema"]
    legacy = operation.get("x-legacy-alternatives", {})
    for key in (*LEGACY_NULLABLE, *LEGACY_NOT_NULL, "knownConnectors"):
        if key not in legacy:
            raise SystemExit(f"x-legacy-alternatives.{key} is gone: review the client policy")

    seen: dict[str, set[str]] = {}
    for model in MODELS:
        root = request if model.side == "request" else response
        seen[model.name] = {wire for p in model.paths for wire in _resolve(root, p)["properties"]}
    _check_policy(seen)

    lines = [
        f"# Generated by scripts/generate_connector_search_wire.py from the {json.dumps(document['info']['title'])} OpenAPI",
        f"# document, version {document['info']['version']}. Do not edit; regenerate.",
        f'"""Wire models for ``{method.upper()} {path}``."""',
        "",
        "from __future__ import annotations",
        "",
        "from typing import Any, Literal, Optional",
        "",
        "from pydantic import BaseModel, ConfigDict, Field, field_validator",
        "",
        "",
        "class _Wire(BaseModel):",
        '    model_config = ConfigDict(extra="ignore", populate_by_name=True)',
    ]
    fields_of: dict[str, list[Field]] = {}
    for model in MODELS:
        root = request if model.side == "request" else response
        inherited = {f.wire for f in fields_of.get(model.base, [])}
        fields = _fields(model, root, legacy, inherited)
        fields_of[model.name] = [*fields_of.get(model.base, []), *fields]
        lines += ["", "", f"class {model.name}({model.base or '_Wire'}):"]
        lines += [_field_line(field) for field in fields] or ["    pass"]
        for field in fields:
            if field.reject_null:
                lines += _null_validator(field)
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    source = argv[1] if len(argv) > 1 else "-"
    raw = sys.stdin.buffer.read() if source == "-" else open(source, "rb").read()
    # Bytes both ways, so Windows newline translation cannot make the output differ by platform.
    sys.stdout.buffer.write(render(json.loads(raw.decode("utf-8"))).encode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
