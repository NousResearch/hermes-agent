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

# Missing-attribute findings: rule code -> text its message carries for that finding (pyright's
# reportAttributeAccessIssue also covers deleting a property without a deleter or assigning a ClassVar
# through self, which are real errors with other messages).
_MISSING_ATTRIBUTE = {"missing-attribute": "has no attribute",             # ty
                      "reportAttributeAccessIssue": "is unknown",            # pyright / basedpyright
                      "attr-defined": "has no attribute"}                    # mypy / zuban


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
    """Positions on ASCII lines only: ``ast`` columns are UTF-8 byte offsets, LSP columns UTF-16 units."""
    try:
        tree = ast.parse(text)
        visitor = _MixinSelfAccesses()
        visitor.visit(tree)
    except (SyntaxError, ValueError, RecursionError):  # deep generated code: keep every finding
        return set()
    lines = text.splitlines()
    return {(line, col) for line, col in visitor.positions if line < len(lines) and lines[line].isascii()}


def _is_missing_attribute(diag: dict[str, Any]) -> bool:
    marker = _MISSING_ATTRIBUTE.get(str(diag.get("code")))
    return marker is not None and marker in str(diag.get("message") or "")


def _missing_attribute_at(diag: dict[str, Any], positions: set[tuple[int, int]]) -> bool:
    start = (diag.get("range") or {}).get("start") or {}
    return (_is_missing_attribute(diag)
            and (int(start.get("line", -1)), int(start.get("character", -1))) in positions)


def drop_mixin_self_attributes(path: str, text: Optional[str],
                               diagnostics: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """``diagnostics`` minus missing-attribute findings on ``self.<attr>`` owned by a ``*Mixin`` class;
    whenever the position or the kind of a finding is uncertain, it is kept."""
    if not diagnostics or text is None or not path.endswith((".py", ".pyi")):
        return diagnostics
    if not any(_is_missing_attribute(d) for d in diagnostics):
        return diagnostics
    positions = _mixin_self_positions(text)
    return [d for d in diagnostics if not _missing_attribute_at(d, positions)]


__all__ = ["drop_mixin_self_attributes"]
