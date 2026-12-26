"""Resolve schema annotations to concrete argument positions, not schema positions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator, Literal

from tools.connectors.gateway.wire import FileMode
from tools.schema_sanitizer import resolve_local_schema_ref


@dataclass(frozen=True)
class FileInput:
    path: tuple[str | int, ...]
    kind: Literal["upload", "download"]
    mode: FileMode
    value: Any
    constraints: dict[str, Any]

    @property
    def pointer(self) -> str:
        return "".join("/" + str(key).replace("~", "~0").replace("/", "~1") for key in self.path)


def _children(node, value):
    if isinstance(value, dict):
        properties = node.get("properties") or {}
        for key, child in value.items():
            yield key, properties.get(key, node.get("additionalProperties")), child
    if isinstance(value, list):
        prefix = node.get("prefixItems") or ()
        for index, child in enumerate(value):
            yield index, prefix[index] if index < len(prefix) else node.get("items"), child


def _connector_input(path, node, value) -> FileInput | None:
    for key in ("file_uploadable", "file_download_target"):
        flag = node.get(key)
        if flag == "directory" or (flag is True and not isinstance(value, list)):
            return FileInput(path, "upload" if key == "file_uploadable" else "download",
                             "directory" if flag == "directory" else "file", value,
                             node.get("file_constraints") or {})
    return None


def walk_file_inputs(schema: dict, arguments: dict,
                     match: Callable[[tuple, dict, Any], FileInput | None] = _connector_input) -> list[FileInput]:
    """Every file argument in ``arguments``. ``match(path, node, value)`` recognises the schema dialect's marker."""
    remaining = 100_000

    def visit(node, value, path, depth) -> Iterator[FileInput]:
        nonlocal remaining
        if not isinstance(node, dict) or value is None:
            return
        remaining -= 1
        if depth > 64 or remaining < 0:
            raise ValueError("File schema exceeds traversal limits")
        node = resolve_local_schema_ref(node, schema)
        if "$ref" in node:
            raise ValueError("Unresolved file schema reference")
        if (found := match(path, node, value)) is not None:
            yield found
            return
        for branch in ("allOf", "anyOf", "oneOf"):
            for option in node.get(branch) or ():
                yield from visit(option, value, path, depth + 1)
        for segment, child, item in _children(node, value):
            yield from visit(child, item, (*path, segment), depth + 1)

    entries: dict[str, FileInput] = {}
    for item in visit(schema, arguments, (), 0):
        if not item.path or entries.setdefault(item.pointer, item) != item:
            raise ValueError("Ambiguous file input")
    return list(entries.values())


def _connector_hint(node: dict) -> str | None:
    flag = node.get("file_uploadable")
    if flag is True or flag == "directory":
        return f"Pass a local {'directory' if flag == 'directory' else 'file'} path."
    return None


def model_schema(node: Any, hint: Callable[[dict], str | None] = _connector_hint) -> Any:
    """The schema the model sees: a node ``hint`` recognises becomes a string parameter described by it."""
    if isinstance(node, list):
        return [model_schema(item, hint) for item in node]
    if not isinstance(node, dict):
        return node
    if text := hint(node):
        return {"type": "string", "description": f"{node.get('description') or ''} {text}".strip()}
    return {key: model_schema(value, hint) for key, value in node.items()}
