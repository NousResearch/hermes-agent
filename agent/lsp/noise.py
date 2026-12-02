"""Findings a type checker reports on correct code, dropped before the agent sees them.

A ``FooMixin`` class uses ``self.x`` that the class it is mixed into defines, so a checker reading the
mixin alone reports every such access as a missing attribute.  In this repo that was about a tenth of
all LSP lines the agent received in a month.  Only Python files, only attribute-missing findings that
sit on a ``self.<attr>`` expression whose nearest enclosing class is a ``*Mixin``; everything else
passes through unchanged.
"""
from __future__ import annotations

import ast
from typing import Any, Optional

# Attribute-missing rule codes: ty, pyright/basedpyright, mypy/zuban.
_MISSING_ATTRIBUTE_CODES = frozenset({"missing-attribute", "unresolved-attribute", "reportAttributeAccessIssue",
                                      "attr-defined"})


class _MixinSelfAccesses(ast.NodeVisitor):
    """0-based (line, column) of every ``self.<attr>`` whose nearest enclosing class is a ``*Mixin``: the
    start of ``self`` (where ty reports) and of the attribute name (where pyright reports)."""

    def __init__(self) -> None:
        self.positions: set[tuple[int, int]] = set()
        self._classes: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._classes.append(node.name)
        self.generic_visit(node)
        self._classes.pop()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        value = node.value
        if (isinstance(value, ast.Name) and value.id == "self" and self._classes
                and self._classes[-1].endswith("Mixin")
                and node.end_lineno is not None and node.end_col_offset is not None):
            self.positions.add((node.lineno - 1, node.col_offset))
            self.positions.add((node.end_lineno - 1, node.end_col_offset - len(node.attr)))
        self.generic_visit(node)


def _mixin_self_positions(text: str) -> set[tuple[int, int]]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return set()
    visitor = _MixinSelfAccesses()
    visitor.visit(tree)
    return visitor.positions


def _missing_attribute_at(diag: dict[str, Any], positions: set[tuple[int, int]]) -> bool:
    start = (diag.get("range") or {}).get("start") or {}
    return (str(diag.get("code")) in _MISSING_ATTRIBUTE_CODES
            and (int(start.get("line", -1)), int(start.get("character", -1))) in positions)


def drop_mixin_self_attributes(path: str, text: Optional[str],
                               diagnostics: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """``diagnostics`` minus missing-attribute findings on ``self.<attr>`` owned by a ``*Mixin`` class.
    Columns compare as written, so on a non-ASCII line (UTF-16 vs byte offsets) the finding is kept."""
    if not diagnostics or text is None or not path.endswith((".py", ".pyi")):
        return diagnostics
    if not any(str(d.get("code")) in _MISSING_ATTRIBUTE_CODES for d in diagnostics):
        return diagnostics
    positions = _mixin_self_positions(text)
    return [d for d in diagnostics if not _missing_attribute_at(d, positions)]


__all__ = ["drop_mixin_self_attributes"]
