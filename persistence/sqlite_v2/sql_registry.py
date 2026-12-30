"""The statement registry of the sqlite-v2 provider .

Every SQL statement a repository runs through the holder is declared once, in the module that runs it, with a name, a
class (hot write, hot read, user read, analytics, maintenance, admin) and, where its plan has a SCAN or a TEMP B-TREE, the
reason that makes it safe plus the access path that reason relies on (``expect``, a substring the plan must contain):

    _GET = sql_registry.declare("p1.get.core", "hot read", "SELECT ... WHERE s.id = ?", expect="...")
    conn.execute(_GET, (session_id,))

``declare`` returns the statement text exactly as registered, so the holder's runtime audit can recognise every execution
by its text. The plan gate (``tests/persistence_sqlite_v2/test_query_plans.py``) imports every module of the package and
plans each registered statement; the holder's statement observers report any executed statement that is not registered.
Repository modules declare their own statements; nothing outside this module edits the registry's code.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

__all__ = ["CLASSES", "Statement", "all_statements", "declare", "get", "is_registered"]

#: The statement classes of DESIGN.md section 6.
CLASSES: frozenset[str] = frozenset({"hot write", "hot read", "user read", "analytics", "maintenance", "admin"})


@dataclass(frozen=True, slots=True)
class Statement:
    """One registered statement: ``reason`` states why a SCAN or TEMP B-TREE in its plan is bounded, ``expect`` is a
    substring its plan must contain for that reason to hold, ``module`` is the declaring module."""

    name: str
    cls: str
    sql: str
    reason: Optional[str]
    expect: Optional[str]
    module: Optional[str]


_lock = threading.Lock()
_by_name: dict[str, Statement] = {}
_by_sql: dict[str, Statement] = {}


def declare(name: str, cls: str, sql: str, *, reason: Optional[str] = None, expect: Optional[str] = None) -> str:
    """Register ``sql`` under ``name`` and return its registered text (``sql`` without surrounding whitespace), the
    exact text to execute: the registry never rewrites a statement, so the audit and the plan gate see what runs.

    Declaring the same name again with the same statement returns it (a re-imported module); with a different statement,
    or the same statement under another name, raises ``ValueError``. ``cls`` must be one of :data:`CLASSES`."""
    if cls not in CLASSES:
        raise ValueError(f"unknown statement class {cls!r} for {name!r}")
    text = sql.strip()
    if not text:
        raise ValueError(f"empty statement for {name!r}")
    module = _caller_module()
    entry = Statement(name=name, cls=cls, sql=text, reason=reason, expect=expect, module=module)
    with _lock:
        known = _by_name.get(name)
        if known is not None:
            if known.sql != text or known.cls != cls or known.reason != reason or known.expect != expect:
                raise ValueError(f"statement {name!r} already declared differently (by {known.module})")
            return known.sql
        other = _by_sql.get(text)
        if other is not None:
            raise ValueError(f"statement {name!r} repeats {other.name!r} (declared by {other.module})")
        _by_name[name] = entry
        _by_sql[text] = entry
    return text


def _caller_module() -> Optional[str]:
    import sys

    frame = sys._getframe(2)
    return frame.f_globals.get("__name__") if frame is not None else None


def get(name: str) -> Statement:
    """The statement registered under ``name``; ``KeyError`` when none is."""
    with _lock:
        return _by_name[name]


def is_registered(sql: str) -> bool:
    """Whether ``sql`` (surrounding whitespace aside) is exactly the text of a registered statement."""
    with _lock:
        return sql.strip() in _by_sql


def all_statements() -> tuple[Statement, ...]:
    """Every registered statement, in declaration order."""
    with _lock:
        return tuple(_by_name.values())
