#!/usr/bin/env python3
"""Pick the test files a change can affect, or say the whole suite must run.

A test file is selected when it changed, when a ``conftest.py`` above it
changed, or when it reaches a changed module through imports, read from every
tracked ``.py`` file's AST:

* ``import`` / ``from ... import`` statements, relative ones resolved and old
  module names mapped through ``hermes_agent/compat``'s ``MOVES`` table (the
  finder the suite installs). Importing ``a.b.c`` runs ``a`` and ``a.b`` first.
* Dotted strings naming a repo module (``mock.patch("tools.foo.bar")``,
  ``monkeypatch.setattr("agent.x.y", ...)``), repo paths (``"scripts/ci/x.py"``)
  and ``"name.py"`` strings in tests; in product code, the dotted strings of a
  file that imports by name (``import_module`` tables, lazy forwards).
* A bare name the repo has no package for (a script imported after a
  ``sys.path`` insert) maps to the modules with that file name.
* A package ``__init__`` that lists its own modules (``pkgutil.iter_modules``)
  imports all of them.

Which edges count: every import in test code (fixtures and test bodies run),
module-level imports in product code transitively, and one hop of product
imports inside function bodies (a direct caller that imports the changed
module lazily). Following every lazy import selects nearly the whole suite:
almost every module reaches a hub that lazily imports the rest.

``conftest.py`` and ``tests/_fixtures/`` import much of the product for every
test under them. Their imports do not select every test: whatever they load
breaks every such test alike, so one test under them (a canary, when the
selection has none) proves it, and the tests that import the code judge how it
behaves. Test files that walk the repository tree (``rglob``/``os.walk``/``git
ls-files`` next to a repo-root reference) are selected for every non-test
change, since they read files no import names. A changed non-Python file maps
to the Python files naming it (its file name or an enclosing directory).

The whole suite runs (``FULL``) when the change touches the test harness (the
classifier's ``_PY_TEST_HARNESS``), dependency or pytest configuration, CI
configuration, this selector, or a non-Python file no Python file names.
Prose, frontend-only and catalog-entry files select nothing, as
``classify_changes`` keeps them off the Python lane. Pull requests and local
``scripts/run_tests.sh --affected`` runs use this; every push to main and the
nightly schedule run the whole suite.

Usage::

    scripts/ci/test_impact.py                                  # working tree vs merge-base with origin/main
    scripts/ci/test_impact.py --base <ref> --head <ref>        # two commits (CI)
    scripts/ci/test_impact.py --changed-from list.txt          # explicit changed paths ('-' = stdin)

Prints ``FULL <reason>`` or ``SELECTED <n> <suite size>`` on stdout and writes
the selected test files (one per line; none for FULL) to ``--output``.
"""

from __future__ import annotations

import argparse
import ast
import itertools
import os
import re
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from hermes_agent.compat.finder import current_name
from hermes_agent.compat.moves import MOVES
from scripts.ci.classify_changes import (
    _CI_CONFIG_FILES,
    _PY_TEST_HARNESS,
    _is_catalog_data,
    _py_irrelevant,
)
from scripts.run_tests_parallel import _DEFAULT_ROOTS, _discover_files

# Anything here changes how every test runs, so the whole suite runs.
_FULL_PREFIXES = (
    *_PY_TEST_HARNESS,
    *_CI_CONFIG_FILES,
    ".github/",
    "pyproject.toml",
    "uv.lock",
    "setup.py",
    "setup.cfg",
    "pytest.ini",
    "tox.ini",
    "conftest.py",
    "hermes_agent/compat/",
    "scripts/run-in-hermes-env",
    "scripts/_activation.sh",
    "scripts/ci/test_impact.py",
)
# Product code calling one of these imports by name, so its dotted strings are edges.
_DYNAMIC_IMPORT_CALL = re.compile(r"import|lazy|forward", re.IGNORECASE)
# A string handed to one of these names a module only when a test already imported it.
_LOOKUP_CALLS = {"get", "pop", "setdefault", "__contains__", "startswith", "endswith"}
_DISCOVERY_CALLS = {"iter_modules", "walk_packages"}
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_PY_PATH = re.compile(r"(?:[\w.-]+/)*[\w-]+\.py\b")
_TREE_WALK = re.compile(r"rglob\(|os\.walk\(|ls-files|\.glob\(|iterdir\(")
_REPO_ROOT_REF = re.compile(r"REPO_ROOT|PROJECT_ROOT|_ROOT\b|parents\[[1-4]\]|parent\.parent")
# Directory names too common to stand for one directory when mapping a data file.
_GENERIC_DIRS = {"tests", "fixtures", "data", "src", "scripts", "assets", "static", "templates", "lib"}


def module_name(path: str) -> str:
    parts = path[:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_harness(path: str) -> bool:
    return path.endswith("conftest.py") or path.startswith("tests/_fixtures/")


def _git(root: Path, *args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True, encoding="utf-8",
                         stdin=subprocess.DEVNULL, timeout=120)
    return [line for line in out.stdout.splitlines() if line.strip()]


def _import_refs(node: ast.AST, module: str, is_init: bool) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    base = node.module or ""
    if node.level:
        parts = module.split(".") if is_init else module.split(".")[:-1]
        prefix = ".".join(parts[: len(parts) - node.level + 1])
        base = f"{prefix}.{base}" if base and prefix else (base or prefix)
    return [base, *(f"{base}.{a.name}" if base else a.name for a in node.names if a.name != "*")]


def _string_refs(text: str) -> list[str]:
    refs = [text.strip()] if _DOTTED.fullmatch(text.strip()) else []
    return refs + ["py:" + m.group(0) for m in _PY_PATH.finditer(text)]


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _walk(tree: ast.AST):
    """Every node, with whether it sits in a function body (runs only when called)."""
    stack = [(tree, False)]
    while stack:
        node, lazy = stack.pop()
        yield node, lazy
        inner = lazy or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        stack.extend((child, inner) for child in ast.iter_child_nodes(node))


def scan(root: Path, path: str) -> tuple[str, set[str], set[str], bool, bool]:
    """``(path, refs, lazy refs, lists its package's modules, walks the repo tree)`` for one file.

    A lazy ref is an import in a product function body; every ref of test code is a plain one.
    """
    try:
        source = (root / path).read_text(encoding="utf-8-sig", errors="replace")
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        return path, set(), set(), False, False
    module, is_init, test_code = module_name(path), path.endswith("__init__.py"), path.startswith("tests/")
    refs: set[str] = set()
    lazy_refs: set[str] = set()
    strings: set[str] = set()
    patched: set[str] = set()  # strings passed straight to a call that is not a lookup
    calls: set[str] = set()
    for node, lazy in _walk(tree):
        (lazy_refs if lazy and not test_code else refs).update(_import_refs(node, module, is_init))
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 300:
            strings.add(node.value)
        elif isinstance(node, ast.Call):
            calls.add(name := _call_name(node))
            if name not in _LOOKUP_CALLS:
                patched.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
    if test_code:
        # The shared harness counts only patch targets: its sys.modules.get(...) resets touch a
        # module only when a test imported it, and that test is selected through its own import.
        refs.update(ref for s in (patched if _is_harness(path) else strings) for ref in _string_refs(s))
    elif any(_DYNAMIC_IMPORT_CALL.search(c) for c in calls):
        # Imported when the code that reads the name runs, so a lazy ref wherever the string sits.
        lazy_refs.update(ref for s in strings for ref in _string_refs(s))
    walker = test_code and bool(_TREE_WALK.search(source) and _REPO_ROOT_REF.search(source))
    return path, refs, lazy_refs, bool(calls & _DISCOVERY_CALLS), walker


class Graph:
    """Reverse import index over every tracked ``.py`` file."""

    def __init__(self, root: Path, files: list[str]) -> None:
        self.module_of = {f: module_name(f) for f in files}
        self.tops = {m.split(".")[0] for m in self.module_of.values()}
        self.by_basename: dict[str, set[str]] = defaultdict(set)
        for mod in self.module_of.values():
            self.by_basename[mod.rsplit(".", 1)[-1]].add(mod)
        # module name prefix -> files whose refs start with it
        self.eager: dict[str, set[str]] = defaultdict(set)
        self.lazy: dict[str, set[str]] = defaultdict(set)
        self.harness: dict[str, set[str]] = defaultdict(set)
        self.subtree: dict[str, set[str]] = defaultdict(set)  # package -> files that load all of it
        self.tree_walkers: set[str] = set()
        with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 2, 8)) as pool:
            for result in pool.map(scan, itertools.repeat(root), files, chunksize=128):
                self._add(*result)

    def _by_basename(self, name: str, path: str) -> set[str]:
        """Modules called ``name``: those under a directory ``path`` names (tests/pm/x.py -> pm/)
        first; a name many unrelated modules share (worker, main, cli) maps to none of them."""
        found = self.by_basename.get(name, set())
        near = {m for m in found if m.split(".")[0] in path.split("/")[:-1]}
        return near or (found if len(found) <= 3 else set())

    def _resolve(self, ref: str, path: str) -> set[str]:
        if ref.startswith("py:"):
            name = ref[3:]
            return {module_name(name)} if "/" in name else self._by_basename(name[:-3], path)
        ref = current_name(ref, MOVES) or ref
        if ref.split(".")[0] in self.tops:
            return {ref}
        if "." not in ref and ref not in sys.stdlib_module_names:
            return self._by_basename(ref, path)
        return set()

    def _index(self, index: dict[str, set[str]], path: str, refs: set[str]) -> None:
        for name in {name for ref in refs for name in self._resolve(ref, path)}:
            parts = name.split(".")
            for i in range(1, len(parts) + 1):
                index[".".join(parts[:i])].add(path)

    def _add(self, path: str, refs: set[str], lazy_refs: set[str], discovers: bool, walker: bool) -> None:
        module = self.module_of[path]
        if _is_harness(path):
            self._index(self.harness, path, refs | lazy_refs)
            return
        if "." in module:
            refs = {*refs, module.rsplit(".", 1)[0]}  # its package __init__ runs first
        self._index(self.eager, path, refs)
        self._index(self.lazy, path, lazy_refs)
        if discovers:
            self.subtree[module if path.endswith("__init__.py") else module.rpartition(".")[0]].add(path)
        if walker:
            self.tree_walkers.add(path)

    def importers(self, modules: set[str]) -> set[str]:
        """Files importing one of ``modules`` (lazily too), and every file that loads those."""
        seen, files = set(modules), set()
        queue = list(modules)
        while queue:
            mod = queue.pop()
            parts = mod.split(".")
            hits = self.eager.get(mod, set()) | (self.lazy.get(mod, set()) if mod in modules else set())
            for i in range(1, len(parts) + 1):
                hits |= self.subtree.get(".".join(parts[:i]), set())
            for path in hits - files:
                files.add(path)
                if self.module_of[path] not in seen:
                    seen.add(self.module_of[path])
                    queue.append(self.module_of[path])
        return files

    def canaries(self, modules: set[str], picked: set[str], universe: list[str]) -> set[str]:
        """One test under each conftest (or tests/_fixtures) that loads ``modules``, if none is picked."""
        chosen: set[str] = set()
        for harness in sorted({h for m in modules for h in self.harness.get(m, ())}):
            scope = harness.rsplit("/", 1)[0] + "/" if harness.endswith("conftest.py") else "tests/"
            under = [t for t in universe if t.startswith(scope)]
            if under and not any(t.startswith(scope) for t in picked | chosen):
                chosen.add(under[0])
        return chosen


def _data_file_readers(root: Path, path: str) -> set[str]:
    """Python files with a string literal naming ``path``: the path or its file name, or an
    enclosing directory (two levels deep or more, or the one top-level directory it sits in, as
    ``locales`` for ``locales/de.yaml``), since readers glob directories."""
    parts = path.split("/")
    dirs = {"/".join(parts[:i]) for i in range(len(parts) - 1, 0, -1) if i >= 2 or i == len(parts) - 1}
    dirs = {d for d in dirs if d.rsplit("/", 1)[-1] not in _GENERIC_DIRS}
    name = parts[-1]

    def names_it(literal: str) -> bool:
        literal = literal.strip("/")
        return literal in dirs or literal == name or literal.endswith(("/" + name, path))

    try:
        candidates = _git(root, "grep", "-l", "-F", *(a for t in (name, *dirs) for a in ("-e", t)), "--", "*.py")
    except subprocess.CalledProcessError:  # exit 1: no match
        return set()
    return {f for f in candidates if any(names_it(s) for s in _path_literals(root / f))}


def _path_literals(path: Path) -> list[str]:
    """String literals of a Python file that could be paths: a comment, a docstring or a message
    pointing a reader at a docs page (anything with whitespace) does not read it."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig", errors="replace"))
    except (OSError, SyntaxError, ValueError):
        return []
    prose = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr)}
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in prose and not any(c.isspace() for c in n.value)]


def select(changed: list[str], root: Path = ROOT) -> tuple[str | None, list[str], int]:
    """``(full-run reason or None, selected test files, suite size)``."""
    universe = [p.relative_to(root).as_posix() for p in _discover_files([root / r for r in _DEFAULT_ROOTS])]
    relevant = [f for f in dict.fromkeys(changed) if f and not (_py_irrelevant(f) or _is_catalog_data(f))]
    if full := next((f for f in relevant if f.startswith(_FULL_PREFIXES)), None):
        return f"{full} is test harness, dependency or CI configuration", universe, len(universe)
    changed_code: set[str] = set()  # changed .py files, and the ones naming a changed data file
    for f in relevant:
        readers = {f} if f.endswith(".py") else _data_file_readers(root, f)
        if not readers:
            return f"no Python file names {f}", universe, len(universe)
        changed_code |= readers
    seeds = {module_name(f) for f in changed_code}
    graph = Graph(root, _git(root, "ls-files", "*.py"))
    affected = graph.importers(seeds) | changed_code
    if any(not f.startswith("tests/") for f in relevant):
        affected |= graph.tree_walkers
    conftest_dirs = tuple(f[: -len("conftest.py")] for f in affected if f.endswith("conftest.py"))
    picked = {t for t in universe if t in affected or (conftest_dirs and t.startswith(conftest_dirs))}
    loaded = seeds | {graph.module_of[f] for f in affected if f in graph.module_of}
    return None, sorted(picked | graph.canaries(loaded, picked, universe)), len(universe)


def changed_paths(base: str, head: str | None, root: Path = ROOT) -> list[str]:
    """``base..head``; without ``head``, the working tree (untracked files too) vs the merge-base."""
    if head:
        return _git(root, "diff", "--name-only", "--no-renames", base, head)
    merge_base = _git(root, "merge-base", base, "HEAD")[0]
    return [*_git(root, "diff", "--name-only", "--no-renames", merge_base),
            *_git(root, "ls-files", "--others", "--exclude-standard")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/main", help="Base ref (default: origin/main).")
    parser.add_argument("--head", help="Head ref; omitted, the working tree (untracked files too) is compared.")
    parser.add_argument("--changed-from", help="Read changed paths from this file ('-' = stdin) instead of git.")
    parser.add_argument("--output", help="Write the selected test files here, one per line.")
    args = parser.parse_args(argv)
    try:
        if args.changed_from:
            text = sys.stdin.read() if args.changed_from == "-" else Path(args.changed_from).read_text(encoding="utf-8-sig")
            changed = [line.strip() for line in text.splitlines() if line.strip()]
        else:
            changed = changed_paths(args.base, args.head)
    except (OSError, subprocess.CalledProcessError, IndexError) as exc:
        reason, tests, total = f"cannot compute the diff ({exc})", [], 0
    else:
        reason, tests, total = select(changed)
    if args.output:
        Path(args.output).write_text("".join(f"{t}\n" for t in ([] if reason else tests)), encoding="utf-8")
    print(f"FULL {reason}" if reason else f"SELECTED {len(tests)} {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
