"""AST helpers shared by the HX checkers (``py_rules`` and its ``py_rules_*`` siblings).

A leaf module: it imports nothing from the engine, so every checker module can use it without a
cycle.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

_AST = ast.AST
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_FIELDS_CACHE: dict[type[ast.AST], tuple[str, ...]] = {}
_PROCESS_TYPE_NAMES = frozenset({"subprocess.Popen", "asyncio.subprocess.Process"})


def _node_fields(cls: type[ast.AST]) -> tuple[str, ...]:
    fields = _FIELDS_CACHE.get(cls)
    if fields is None:
        fields = cls._fields
        _FIELDS_CACHE[cls] = fields
    return fields


def _push_children(node: ast.AST, stack: list[ast.AST]) -> None:
    """Push direct AST children of ``node`` onto ``stack`` without ``ast.iter_fields`` overhead."""
    data = node.__dict__
    for name in _node_fields(type(node)):
        value = data.get(name)
        if type(value) is list:
            for item in value:
                if isinstance(item, _AST):
                    stack.append(item)
        elif isinstance(value, _AST):
            stack.append(value)


@dataclass
class Ctx:
    known_env: set[str] = field(default_factory=set)
    first_party: frozenset[str] = frozenset()


@dataclass
class TreeIndex:
    """Single-pass AST index shared by all HX checkers on one canonicalized module."""

    calls: list[ast.Call] = field(default_factory=list)
    calls_by_name: dict[str, list[ast.Call]] = field(default_factory=dict)
    call_leaves: set[str] = field(default_factory=set)
    imported_calls: list[ast.Call] = field(default_factory=list)
    subscripts: list[ast.Subscript] = field(default_factory=list)
    compares: list[ast.Compare] = field(default_factory=list)
    div_binops: list[ast.BinOp] = field(default_factory=list)
    str_constants: list[ast.Constant] = field(default_factory=list)
    prose_ids: set[int] = field(default_factory=set)
    str_stmts: list[ast.Expr] = field(default_factory=list)
    except_handlers: list[ast.ExceptHandler] = field(default_factory=list)
    ifs: list[ast.If] = field(default_factory=list)
    async_funcs: list[ast.AsyncFunctionDef] = field(default_factory=list)
    funcs: list[ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda] = field(default_factory=list)
    async_withs: list[ast.AsyncWith] = field(default_factory=list)
    imports: list[ast.Import] = field(default_factory=list)
    import_froms: list[ast.ImportFrom] = field(default_factory=list)
    has_process_annotation: bool = False


def _record_call(idx: TreeIndex, node: ast.Call) -> None:
    idx.calls.append(node)
    name = _call_name(node)
    if name:
        bucket = idx.calls_by_name.get(name)
        if bucket is None:
            idx.calls_by_name[name] = [node]
        else:
            bucket.append(node)
        idx.call_leaves.add(name.rsplit(".", 1)[-1] if "." in name else name)
    root = node.func
    while type(root) is ast.Attribute:
        root = root.value
    if getattr(root, "imported", False):
        idx.imported_calls.append(node)


def _record_arg(idx: TreeIndex, node: ast.arg) -> None:
    if idx.has_process_annotation or node.annotation is None:
        return
    ann = node.annotation
    if type(ann) is ast.Subscript:
        ann = ann.value
    if _dotted(ann) in _PROCESS_TYPE_NAMES:
        idx.has_process_annotation = True


def _record_expr(idx: TreeIndex, node: ast.Expr) -> None:
    if type(node.value) is ast.Constant:
        idx.prose_ids.add(id(node.value))
        if isinstance(node.value.value, str):
            idx.str_stmts.append(node)


def _record_const(idx: TreeIndex, node: ast.Constant) -> None:
    if isinstance(node.value, str):
        idx.str_constants.append(node)


def _record_binop(idx: TreeIndex, node: ast.BinOp) -> None:
    if type(node.op) is ast.Div:
        idx.div_binops.append(node)


def _record_except(idx: TreeIndex, node: ast.ExceptHandler) -> None:
    if node.type is not None:
        idx.except_handlers.append(node)


def _record_async_func(idx: TreeIndex, node: ast.AsyncFunctionDef) -> None:
    idx.async_funcs.append(node)
    idx.funcs.append(node)


_INDEX_HANDLERS: dict[type[ast.AST], Callable[[TreeIndex, Any], None]] = {
    ast.Call: _record_call,
    ast.Subscript: lambda idx, n: idx.subscripts.append(n),
    ast.Compare: lambda idx, n: idx.compares.append(n),
    ast.BinOp: _record_binop,
    ast.Constant: _record_const,
    ast.Expr: _record_expr,
    ast.ExceptHandler: _record_except,
    ast.If: lambda idx, n: idx.ifs.append(n),
    ast.AsyncFunctionDef: _record_async_func,
    ast.FunctionDef: lambda idx, n: idx.funcs.append(n),
    ast.Lambda: lambda idx, n: idx.funcs.append(n),
    ast.AsyncWith: lambda idx, n: idx.async_withs.append(n),
    ast.Import: lambda idx, n: idx.imports.append(n),
    ast.ImportFrom: lambda idx, n: idx.import_froms.append(n),
    ast.arg: _record_arg,
}


def tree_index(tree: ast.Module) -> TreeIndex:
    """Return (and cache on ``tree``) its single-pass ``TreeIndex``."""
    cached = getattr(tree, "_hx_index", None)
    if cached is not None:
        return cached
    idx = TreeIndex()
    handlers = _INDEX_HANDLERS
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        handler = handlers.get(type(node))
        if handler is not None:
            handler(idx, node)
        _push_children(node, stack)
    tree._hx_index = idx  # type: ignore[attr-defined]  # ty: ignore[unresolved-attribute]
    return idx


def _dotted(node: ast.AST) -> str:
    """``os.environ.get`` for an Attribute chain, ``""`` for anything else."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
        return f"{node.value.id}.{node.attr}"
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    if isinstance(node, ast.Call):
        inner = _dotted(node.func)
        return ".".join([f"{inner}()", *reversed(parts)]) if inner else ""
    return ""


def _call_name(call: ast.Call) -> str:
    return _dotted(call.func)


def _deferred_parts(node: ast.AST) -> list[ast.AST] | None:
    """For a node whose evaluation defers part of itself, the parts that run NOW; else None.

    A lambda/def runs only its defaults and decorators when evaluated; a generator expression
    runs only its first iterable (the element, conditions and later loops run on consumption).
    Comprehensions and class bodies run immediately, so they are not deferred.
    """
    if isinstance(node, ast.Lambda):
        return [d for d in (*node.args.defaults, *node.args.kw_defaults) if d is not None]
    if isinstance(node, _FUNCS):
        defaults = [d for d in (*node.args.defaults, *node.args.kw_defaults) if d is not None]
        return [*node.decorator_list, *defaults]
    if isinstance(node, ast.GeneratorExp):
        return [node.generators[0].iter]
    return None


def _eager(node: ast.AST) -> Iterator[ast.AST]:
    """Every node evaluated when ``node`` is evaluated (or a statement executes), root included."""
    stack = [node]
    while stack:
        current = stack.pop()
        parts = _deferred_parts(current)
        if parts is not None:
            stack.extend(parts)
            continue
        yield current
        _push_children(current, stack)
