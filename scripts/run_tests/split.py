"""Split one slow test file into ``-k`` chunks the runner starts in parallel.

The runner is file-granular: a file is one pytest process, so its wall time is
the floor of any shard that holds it (tests/e2e/core/upgrade/git/test_hostile_commit.py
ran 15-22 min alone while the other workers of its shard sat idle). A file whose
committed slice weight exceeds ``--split-over`` is run as several processes
instead, each selecting part of the file with ``-k``.

Nothing can be lost to a wrong guess: chunks 1..n-1 each select a set of test
names, and the last chunk is the complement of all of them (``not (...)``), so
every test the file collects matches at least one chunk however the names
overlap and whatever the parser missed (a test built by a decorator, an
imported test). A name that matches more than its own test only moves that
test to an earlier chunk.

Tests that share a fixture scoped wider than a function (module, package,
session) and defined in the file stay in one chunk, so a journey that does its
work in a module fixture is set up once, not once per chunk. A file with an
autouse wide-scoped fixture, or whose tests all share one, is not split. A
test class is one unit (its class-scoped state stays together).

Stdlib only, like the runner.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass

__all__ = ["Chunk", "plan_chunks"]

_WIDE_SCOPES = frozenset({"module", "package", "session"})


@dataclass(frozen=True)
class Chunk:
    """One parallel unit of a split file: the ``-k`` expression that selects it."""

    index: int
    count: int
    keyword: str

    @property
    def label(self) -> str:
        return f"chunk {self.index}/{self.count} (-k {self.keyword})"


def _is_fixture(node: ast.expr) -> bool:
    """``@pytest.fixture``, ``@fixture`` or either one called."""
    target = node.func if isinstance(node, ast.Call) else node
    name = target.attr if isinstance(target, ast.Attribute) else getattr(target, "id", None)
    return name == "fixture"


def _constant(keywords: dict[str, ast.expr], key: str) -> object:
    value = keywords.get(key)
    return value.value if isinstance(value, ast.Constant) else None


def _wide_fixture(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[bool, bool]:
    """(is a fixture scoped wider than a function, is autouse) for one module-level def."""
    for deco in fn.decorator_list:
        if not _is_fixture(deco):
            continue
        if not isinstance(deco, ast.Call):
            return False, False
        kw = {k.arg: k.value for k in deco.keywords if k.arg}
        return _constant(kw, "scope") in _WIDE_SCOPES, bool(_constant(kw, "autouse"))
    return False, False


def _units(tree: ast.Module) -> list[tuple[str, frozenset[str]]] | None:
    """(name, wide fixtures it requests) per top-level test or test class; None = do not split."""
    wide: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            is_wide, autouse = _wide_fixture(node)
            if is_wide and autouse:
                return None
            if is_wide:
                wide.add(node.name)
    units: list[tuple[str, frozenset[str]]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test"):
            args = {a.arg for a in node.args.args + node.args.kwonlyargs}
            units.append((node.name, frozenset(args & wide)))
        elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
            units.append((node.name, frozenset()))
    return units


def _groups(units: list[tuple[str, frozenset[str]]]) -> list[list[str]]:
    """Merge units that share a wide fixture (transitively) into one group each."""
    groups: list[tuple[set[str], list[str]]] = []
    for name, fixtures in units:
        joined = [g for g in groups if fixtures and g[0] & fixtures]
        merged_fixtures, merged_names = set(fixtures), [name]
        for g in joined:
            merged_fixtures |= g[0]
            merged_names = g[1] + merged_names
            groups.remove(g)
        groups.append((merged_fixtures, merged_names))
    return [names for _f, names in groups]


def _merge_overlapping(groups: list[list[str]]) -> list[list[str]]:
    """Keep names one ``-k`` term would also select in one group.

    ``-k`` matches substrings, so ``-k test_alpha`` also runs ``test_alpha_beta``; two such
    names in different chunks would run that test twice."""
    merged: list[list[str]] = []
    for group in groups:
        hits = [other for other in merged
                if any(a in b or b in a for a in group for b in other)]
        joined = [name for other in hits for name in other] + list(group)
        merged = [other for other in merged if other not in hits] + [joined]
    return merged


def plan_chunks(source: str, weight: float, split_over: float) -> list[Chunk]:
    """The chunks to run a file of committed *weight* seconds in; [] runs it whole."""
    if split_over <= 0 or weight <= split_over:
        return []
    try:
        units = _units(ast.parse(source))
    except SyntaxError:
        return []
    if not units:
        return []
    groups = _merge_overlapping(_groups(units))
    count = min(math.ceil(weight / split_over), len(groups))
    if count < 2:
        return []
    buckets: list[list[str]] = [[] for _ in range(count)]
    for group in sorted(groups, key=len, reverse=True):
        min(buckets, key=len).extend(group)
    selected = [" or ".join(sorted(b)) for b in buckets[:-1]]
    chunks = [Chunk(i + 1, count, expr) for i, expr in enumerate(selected)]
    chunks.append(Chunk(count, count, "not (" + " or ".join(selected) + ")"))
    return chunks
