"""Python structure: functions (qualname, length, nesting, body hash) and scope lookup.

Cyclomatic complexity comes from ruff (``ruff_runner``) so the number matches what
``ruff check --select C901`` prints; everything else is measured here from the AST.
"""

from __future__ import annotations

import ast
import hashlib
from bisect import bisect_right
from dataclasses import dataclass

from scripts.code_health.model import MODULE_SCOPE, FileMeasure, Unit
from scripts.code_health.py_ast import _node_fields, _push_children

_AST = ast.AST
_LOAD = ast.Load
_GLOBAL_NONLOCAL = (ast.Global, ast.Nonlocal)
_FUNCS = (ast.FunctionDef, ast.AsyncFunctionDef)
_UNIT_TYPES = frozenset((*_FUNCS, ast.ClassDef))
_BLOCKS = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.With, ast.AsyncWith, ast.Match)
_TRY_STAR = getattr(ast, "TryStar", None)
if _TRY_STAR is not None:
    _BLOCKS = (*_BLOCKS, _TRY_STAR)
_SCOPES_SET = frozenset((
    *_FUNCS, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
))
_NAME_BINDERS = frozenset(t for t in (
    *_FUNCS, ast.ClassDef, ast.ExceptHandler,
    getattr(ast, "MatchAs", None), getattr(ast, "MatchStar", None),
    getattr(ast, "TypeVar", None), getattr(ast, "ParamSpec", None), getattr(ast, "TypeVarTuple", None),
) if t is not None)
_MATCH_MAPPING = getattr(ast, "MatchMapping", None)


@dataclass
class Span:
    start: int
    end: int
    qualname: str


def _child_blocks(node: ast.AST):
    """Statement lists directly owned by a compound statement."""
    for name in ("body", "orelse", "finalbody"):
        yield getattr(node, name, None) or []
    for handler in getattr(node, "handlers", None) or []:
        yield handler.body
    for case in getattr(node, "cases", None) or []:
        yield case.body


def nesting_depth(stmts: list[ast.stmt], depth: int = 0) -> int:
    deepest = depth
    for stmt in stmts:
        if isinstance(stmt, (*_FUNCS, ast.ClassDef)) or not isinstance(stmt, _BLOCKS):
            continue
        for index, block in enumerate(_child_blocks(stmt)):
            # `elif` is an If alone in orelse that starts at its `if`'s column (the `elif`
            # keyword); `else:` + an indented `if` has the same AST but is nested.
            is_elif = (
                isinstance(stmt, ast.If)
                and index == 1
                and len(block) == 1
                and isinstance(block[0], ast.If)
                and block[0].col_offset == stmt.col_offset
            )
            deepest = max(deepest, nesting_depth(block, depth if is_elif else depth + 1))
    return deepest


def _binds_in_node(child: ast.AST, cls: type[ast.AST], name: str) -> bool:
    if isinstance(child, ast.Name):
        return type(child.ctx) is not _LOAD and child.id == name
    if isinstance(child, ast.arg):
        return child.arg == name
    if isinstance(child, ast.alias):
        bound = child.asname or child.name
        return (bound.split(".", 1)[0] if "." in bound else bound) == name
    if cls in _NAME_BINDERS:
        return getattr(child, "name", None) == name
    if isinstance(child, _GLOBAL_NONLOCAL):
        return name in child.names
    if cls is _MATCH_MAPPING:
        return getattr(child, "rest", None) == name
    return False


def _is_self_attr(child: ast.Attribute, name: str) -> bool:
    return (
        child.attr == name
        and type(child.ctx) is _LOAD
        and isinstance(child.value, ast.Name)
        and child.value.id in ("self", "cls")
    )


def _scan_scope(scope: ast.AST, name: str) -> tuple[bool, list[ast.Name | ast.Attribute], list[ast.AST]]:
    """One pass over ``scope``'s own nodes: ``(binds_name, self_refs, nested_scopes)``."""
    refs: list[ast.Name | ast.Attribute] = []
    nested: list[ast.AST] = []
    stack: list[ast.AST] = []
    _push_children(scope, stack)
    while stack:
        child = stack.pop()
        if isinstance(child, ast.Name):
            if type(child.ctx) is _LOAD:
                if child.id == name:
                    refs.append(child)
            elif child.id == name:
                return True, [], []
            continue
        cls = type(child)
        if _binds_in_node(child, cls, name):
            return True, [], []
        if isinstance(child, ast.Attribute) and _is_self_attr(child, name):
            refs.append(child)
        if cls in _SCOPES_SET:
            nested.append(child)
        else:
            _push_children(child, stack)
    return False, refs, nested


def _self_references(node: ast.AST, name: str) -> list[ast.Name | ast.Attribute]:
    """References in ``node`` to its own ``name``: ``name`` loads that no nested scope rebinds,
    and ``self.name`` / ``cls.name``."""
    refs: list[ast.Name | ast.Attribute] = []
    todo: list[ast.AST] = [node]
    while todo:
        bound, scope_refs, nested = _scan_scope(todo.pop(), name)
        if not bound:
            refs.extend(scope_refs)
            todo.extend(nested)
    return refs


def _hash_text(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


def _serialize_unit(
    node: ast.AST,
    out: list[str],
    *,
    is_root: bool,
    blank_ids: set[int] | None,
    unit_raw: dict[int, str] | None,
    active_names: dict[str, int] | None,
    ref_hits: set[str] | None,
) -> None:
    cls = type(node)
    if not is_root and cls in _UNIT_TYPES:
        cached = unit_raw.get(id(node)) if unit_raw is not None else None
        if cached is not None:
            out.append("#U:")
            out.append(cached)
            return
        sub_out: list[str] = []
        _serialize_unit(
            node, sub_out, is_root=True, blank_ids=blank_ids,
            unit_raw=unit_raw, active_names=active_names, ref_hits=ref_hits,
        )
        sub_body = _hash_text("".join(sub_out))
        out.append("#U:")
        out.append(_hash_text(f"{getattr(node, 'name', '')}\0{sub_body}"))
        return
    if isinstance(node, ast.Name):
        nid = node.id
        if active_names and ref_hits is not None and nid in active_names and type(node.ctx) is _LOAD:
            ref_hits.add(nid)
        spelled = "''" if (blank_ids and id(node) in blank_ids) else repr(nid)
        out.append(f"Name({spelled},{type(node.ctx).__name__})")
        return
    if isinstance(node, ast.Constant):
        out.append(f"Constant({node.value!r},{node.kind!r})")
        return
    if isinstance(node, ast.Attribute):
        attr = node.attr
        if active_names and ref_hits is not None and attr in active_names and _is_self_attr(node, attr):
            ref_hits.add(attr)
        spelled = "''" if (blank_ids and id(node) in blank_ids) else repr(attr)
        out.append("Attribute(")
        _serialize_unit(
            node.value, out, is_root=False, blank_ids=blank_ids,
            unit_raw=unit_raw, active_names=active_names, ref_hits=ref_hits,
        )
        out.append(f",{spelled},{type(node.ctx).__name__})")
        return
    out.append(cls.__name__)
    out.append("(")
    data = node.__dict__
    for field in _node_fields(cls):
        if is_root and field == "name":
            out.append("'',")
            continue
        _serialize_value(
            data.get(field), out, blank_ids=blank_ids,
            unit_raw=unit_raw, active_names=active_names, ref_hits=ref_hits,
        )
    out.append(")")


def _serialize_value(
    value: object,
    out: list[str],
    *,
    blank_ids: set[int] | None,
    unit_raw: dict[int, str] | None,
    active_names: dict[str, int] | None,
    ref_hits: set[str] | None,
) -> None:
    if type(value) is list:
        out.append("[")
        for item in value:
            if isinstance(item, _AST):
                _serialize_unit(
                    item, out, is_root=False, blank_ids=blank_ids,
                    unit_raw=unit_raw, active_names=active_names, ref_hits=ref_hits,
                )
            else:
                out.append(repr(item))
            out.append(",")
        out.append("],")
        return
    if isinstance(value, _AST):
        _serialize_unit(
            value, out, is_root=False, blank_ids=blank_ids,
            unit_raw=unit_raw, active_names=active_names, ref_hits=ref_hits,
        )
        out.append(",")
        return
    out.append(repr(value))
    out.append(",")


def body_hash(node: ast.AST) -> str:
    """Name-independent hash, so a function moved or renamed unchanged keeps its cap.

    The declared name is dropped, and so are the body's references to it (``name(...)``,
    ``self.name(...)``, ``cls.name(...)``), unless the function's own scope rebinds that name:
    a recursive function renamed together with its self-call is still the same code. A nested
    scope that binds the name (``def identity(legacy)``) only keeps its own reads.
    """
    name = getattr(node, "name", "")
    refs = _self_references(node, name) if name else []
    blank_ids = {id(ref) for ref in refs} if refs else None
    out: list[str] = []
    _serialize_unit(
        node, out, is_root=bool(name), blank_ids=blank_ids,
        unit_raw=None, active_names=None, ref_hits=None,
    )
    return _hash_text("".join(out))


def _first_line(node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
    """A def/class starts at its first decorator: decorator code belongs to it (and moves
    with it), not to the module."""
    return min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])


class _UnitCollector:
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.units: dict[str, Unit] = {}
        self.spans: list[Span] = []
        self.seen: set[str] = set()
        self.funcs: list[str] = []
        self.total_lines: dict[str, int] = {}
        self.unit_raw: dict[int, str] = {}
        self.active_names: dict[str, int] = {}
        self.ref_hits: set[str] = set()

    def _qualname(self, name: str) -> str:
        """Dotted path without ``<locals>``; a repeated name (property setter, conditional
        def) gets ``#2``, ``#3`` in source order."""
        base = ".".join([*self.stack, name])
        qual, n = base, 1
        while qual in self.seen:
            n += 1
            qual = f"{base}#{n}"
        self.seen.add(qual)
        return qual

    def _finish_unit_hash(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef, unit: Unit) -> None:
        out: list[str] = []
        _serialize_unit(
            node, out, is_root=True, blank_ids=None,
            unit_raw=self.unit_raw, active_names=self.active_names, ref_hits=self.ref_hits,
        )
        h_body = _hash_text("".join(out))
        self.unit_raw[id(node)] = _hash_text(f"{node.name}\0{h_body}")
        unit.body_hash = body_hash(node) if node.name in self.ref_hits else h_body

    def _enter_name(self, name: str) -> None:
        self.active_names[name] = self.active_names.get(name, 0) + 1

    def _leave_name(self, name: str) -> None:
        count = self.active_names[name] - 1
        if count <= 0:
            del self.active_names[name]
            self.ref_hits.discard(name)
        else:
            self.active_names[name] = count

    def visit(self, node: ast.AST) -> None:
        if isinstance(node, ast.ClassDef):
            self._visit_class(node)
            return
        if isinstance(node, _FUNCS):
            self._visit_func(node)
            return
        self._visit_children(node, type(node))

    def _visit_children(self, node: ast.AST, cls: type[ast.AST]) -> None:
        data = node.__dict__
        for field in _node_fields(cls):
            value = data.get(field)
            if type(value) is list:
                for item in value:
                    if isinstance(item, _AST):
                        self.visit(item)
            elif isinstance(value, _AST):
                self.visit(value)

    def _visit_class(self, node: ast.ClassDef) -> None:
        qual = self._qualname(node.name)
        # A class has no size metrics of its own, but it is a unit so that a renamed or moved
        # class keeps the violations in its body (decorators, attributes) one-to-one.
        unit = Unit(
            qualname=qual, line=node.lineno, metrics={},
            body_hash="", parent=self.funcs[-1] if self.funcs else None,
            end_line=node.end_lineno,
        )
        self.units[qual] = unit
        self.spans.append(Span(_first_line(node), node.end_lineno or node.lineno, qual))
        self.stack.append(qual.rsplit(".", 1)[-1])
        self._enter_name(node.name)
        self._visit_children(node, ast.ClassDef)
        self._finish_unit_hash(node, unit)
        self._leave_name(node.name)
        self.stack.pop()

    def _visit_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        qual = self._qualname(node.name)
        end = node.end_lineno or node.lineno
        first = _first_line(node)
        self.total_lines[qual] = end - first + 1
        unit = Unit(
            qualname=qual,
            line=node.lineno,
            metrics={"FUNC_LINES": end - first + 1, "NESTING": nesting_depth(node.body)},
            body_hash="",
            parent=self.funcs[-1] if self.funcs else None,
            end_line=end,
        )
        self.units[qual] = unit
        self.spans.append(Span(first, end, qual))
        self.stack.append(qual.rsplit(".", 1)[-1])
        self.funcs.append(qual)
        self._enter_name(node.name)
        self._visit_children(node, type(node))
        self._finish_unit_hash(node, unit)
        self._leave_name(node.name)
        self.funcs.pop()
        self.stack.pop()


class ScopeIndex:
    """Innermost enclosing def/class qualname for a line."""

    def __init__(self, spans: list[Span]) -> None:
        self.spans = sorted(spans, key=lambda s: (s.start, -s.end))
        self.starts = [s.start for s in self.spans]

    def scope(self, line: int) -> str:
        best = MODULE_SCOPE
        best_size = None
        for span in self.spans[: bisect_right(self.starts, line)]:
            if span.start <= line <= span.end:
                size = span.end - span.start
                if best_size is None or size <= best_size:
                    best, best_size = span.qualname, size
        return best


def measure_structure(fm: FileMeasure, tree: ast.Module) -> ScopeIndex:
    collector = _UnitCollector()
    collector.visit(tree)
    # FUNC_LINES is a function's OWN lines: a nested def is its own unit, so editing a closure
    # never counts against the function that encloses it.
    for unit in collector.units.values():
        if unit.parent is not None and unit.qualname in collector.total_lines:
            parent = collector.units[unit.parent]
            parent.metrics["FUNC_LINES"] -= collector.total_lines[unit.qualname]
    fm.units = collector.units
    fm.metrics["FILE_LINES"] = len(fm.lines)
    return ScopeIndex(collector.spans)
