"""Findings a type checker reports on correct code, dropped before the agent sees them.

A ``FooMixin`` class uses ``self.x`` that the class it is mixed into defines, so a checker reading the
mixin alone reports every such access as a missing attribute.  In this repo that was about a tenth of
all LSP lines the agent received in a month.  Only Python files, only attribute-missing findings on
``self`` inside a class whose name ends in ``Mixin``; everything else passes through unchanged.
"""
from __future__ import annotations

import ast
from typing import Any, Optional

# Attribute-missing rule codes: ty, pyright/basedpyright, mypy/zuban.
_MISSING_ATTRIBUTE_CODES = frozenset({"missing-attribute", "unresolved-attribute", "reportAttributeAccessIssue",
                                      "attr-defined"})
# How each checker names the receiver: ty ``Self@method``, pyright ``class "FooMixin*"``.
_SELF_MARKERS = ("Self@", "Mixin")


def _mixin_spans(text: str) -> list[tuple[int, int]]:
    """0-based (first, last) line of every ``*Mixin`` class body; [] when the text does not parse."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    return [(node.lineno - 1, (node.end_lineno or node.lineno) - 1) for node in ast.walk(tree)
            if isinstance(node, ast.ClassDef) and node.name.endswith("Mixin")]


def _self_attribute_miss(diag: dict[str, Any]) -> bool:
    message = str(diag.get("message") or "")
    return str(diag.get("code")) in _MISSING_ATTRIBUTE_CODES and any(m in message for m in _SELF_MARKERS)


def drop_mixin_self_attributes(path: str, text: Optional[str],
                               diagnostics: Optional[list[dict[str, Any]]]) -> Optional[list[dict[str, Any]]]:
    """``diagnostics`` minus missing-``self``-attribute findings inside ``*Mixin`` classes of ``text``."""
    if not diagnostics or text is None or not path.endswith((".py", ".pyi")):
        return diagnostics
    if not any(_self_attribute_miss(d) for d in diagnostics):
        return diagnostics
    spans = _mixin_spans(text)

    def in_mixin(diag: dict[str, Any]) -> bool:
        line = int(((diag.get("range") or {}).get("start") or {}).get("line", -1))
        return any(first <= line <= last for first, last in spans)

    return [d for d in diagnostics if not (_self_attribute_miss(d) and in_mixin(d))]


__all__ = ["drop_mixin_self_attributes"]
