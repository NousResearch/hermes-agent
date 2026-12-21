#!/usr/bin/env python3
"""Pick the test files a change can affect, or say the whole suite must run.

The selection is used only when it is complete by construction; anything the selector cannot
trace runs the whole suite (``FULL``) or is always selected. A test file is selected when:

* it changed, or a ``conftest.py`` above it reaches the change (a conftest's imports and fixtures
  run for every test under it, so its subtree depends on everything it loads);
* it reaches a changed module through imports, read from every tracked ``.py`` file's AST:
  ``import`` / ``from ... import`` (relative ones resolved, old names mapped through
  ``hermes_agent/compat``'s ``MOVES`` table and the names its finder derives from it; importing
  ``a.b.c`` runs ``a`` and ``a.b`` first); dotted strings naming a repo module
  (``mock.patch("tools.foo.bar")``), repo paths (``"scripts/ci/x.py"``) and ``"name.py"`` strings
  in tests; in product code, the dotted strings of a file that imports by name;
* it loads code by a name or path computed at run time (``importlib.import_module(x)``,
  ``__import__``, ``spec_from_file_location``, ``runpy``, ``exec``, ``pkgutil`` walks, or such a
  call spelled inside a string it runs): it is ALWAYS selected, and so is every test importing
  such a helper or under such a conftest. A computed name with a literal package prefix
  (``f"tools.{name}"``) loads only that package, and counts as importing all of it; so does a
  package ``__init__`` listing its own modules with ``pkgutil.iter_modules``;
* it walks the repository tree (``rglob``/``os.walk``/``git ls-files`` next to a repo-root
  reference), for every non-test change.

Product edges: module-level imports transitively, and one hop of imports inside function bodies (a
direct caller that imports the changed module lazily). Following every lazy import selects nearly
the whole suite: almost every module reaches a hub that lazily imports the rest. A changed
non-Python file maps to the Python files naming it (its file name or an enclosing directory).

``FULL`` when the change touches the test harness (the classifier's ``_PY_TEST_HARNESS``),
dependency or pytest configuration, CI configuration, this selector, deletes or renames a ``.py``
file (imports of a name that no longer exists cannot be traced), touches ``plugins/`` (plugins load
from the filesystem by a path built from parts, so no import or string names them), or a non-Python
file no Python file names. Prose, frontend-only and catalog-entry files select nothing, as ``classify_changes``
keeps them off the Python lane. Pull requests (one selection job; every test slice runs its share)
and local ``scripts/run_tests.sh --affected`` runs use this; every push to main and the nightly
schedule run the whole suite.

Usage::

    scripts/ci/test_impact.py                                  # working tree vs merge-base with origin/main
    scripts/ci/test_impact.py --base <ref> --head <ref>        # two commits (CI)
    scripts/ci/test_impact.py --changed-from list.txt          # explicit changed paths ('-' = stdin)

Prints ``FULL <reason>`` or ``SELECTED <n> <suite size>`` on stdout and writes the selected test
files (one per line; none for FULL) to ``--output``. A nonzero exit means the selection failed:
callers run the whole suite.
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
from hermes_agent.compat.finder import _child_names, current_name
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
# Loaders taking a module name (first argument), and loaders of a path or a package walk.
_NAME_LOADERS = {"import_module", "__import__", "run_module"}
_PATH_LOADERS = {"spec_from_file_location", "spec_from_loader", "SourceFileLoader", "load_source", "load_module",
                 "run_path", *_DISCOVERY_CALLS}
# A loader spelled inside a string: code a test hands to a subprocess or exec.
_LOADER_TEXT = re.compile(r"\b(?:import_module|__import__|run_module|spec_from_file_location|SourceFileLoader"
                          r"|load_source|run_path|exec_module|iter_modules|walk_packages)\b")
_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+")
_PY_PATH = re.compile(r"(?:[\w.-]+/)*[\w-]+\.py\b")
_TREE_WALK = re.compile(r"rglob\(|os\.walk\(|ls-files|\.glob\(|iterdir\(")
_REPO_ROOT_REF = re.compile(r"REPO_ROOT|PROJECT_ROOT|_ROOT\b|parents\[[1-4]\]|parent\.parent")
# Directory names too common to stand for one directory when mapping a data file.
_GENERIC_DIRS = {"tests", "fixtures", "data", "src", "scripts", "assets", "static", "templates", "lib"}
_CHILD_NAMES = _child_names(MOVES)


def module_name(path: str) -> str:
    parts = path[:-3].split("/")
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _is_conftest(path: str) -> bool:
    return path.rsplit("/", 1)[-1] == "conftest.py"


def _is_harness(path: str) -> bool:
    return _is_conftest(path) or path.startswith("tests/_fixtures/")


def _git(root: Path, *args: str) -> list[str]:
    out = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True, encoding="utf-8",
                         stdin=subprocess.DEVNULL, timeout=120)
    return [line for line in out.stdout.splitlines() if line.strip()]


def _grep(root: Path, needles: set[str], pathspec: str, local: bool) -> list[str]:
    """Files under ``pathspec`` containing one of ``needles`` (untracked ones too for a local run)."""
    try:
        return _git(root, "grep", "-l", "-F", *(["--untracked"] if local else []),
                    *(a for t in sorted(needles) for a in ("-e", t)), "--", pathspec)
    except subprocess.CalledProcessError:  # exit 1: no match
        return []


def _import_refs(node: ast.AST, module: str, is_init: bool) -> list[str]:
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not isinstance(node, ast.ImportFrom):
        return []
    base = node.module or ""
    if node.level:
        parts = module.split(".") if is_init else module.split(".")[:-1]
        prefix = ".".join(parts[: max(0, len(parts) - node.level + 1)])
        base = f"{prefix}.{base}" if base and prefix else (base or prefix)
    return [base, *(f"{base}.{a.name}" if base else a.name for a in node.names if a.name != "*")]


def _string_refs(text: str) -> list[str]:
    refs = [text.strip()] if _DOTTED.fullmatch(text.strip()) else []
    return refs + ["py:" + m.group(0) for m in _PY_PATH.finditer(text)]


def _call_name(node: ast.Call) -> str:
    func = node.func
    return func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""


def _name_prefix(arg: ast.AST) -> str:
    """The literal package a computed module name stays inside (``f"tools.{x}"`` -> ``tools``), or ''."""
    while isinstance(arg, ast.BinOp):
        arg = arg.left
    if isinstance(arg, ast.JoinedStr) and arg.values:
        arg = arg.values[0]
    text = arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else ""
    package = text.rpartition(".")[0]
    return package if _DOTTED.fullmatch(package) or package.isidentifier() else ""


def _walk(tree: ast.AST):
    """Every node, with whether it sits in a function body (runs only when called)."""
    stack = [(tree, False)]
    while stack:
        node, lazy = stack.pop()
        yield node, lazy
        inner = lazy or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
        stack.extend((child, inner) for child in ast.iter_child_nodes(node))


def scan(root: Path, path: str) -> tuple[str, set[str], set[str], set[str], bool, bool]:
    """``(path, refs, lazy refs, packages it loads whole, walks the repo tree, loads untraceable code)``.

    A lazy ref is an import in a product function body; every ref of test code is a plain one.
    """
    try:
        source = (root / path).read_text(encoding="utf-8-sig", errors="replace")
        tree = ast.parse(source)
    except (OSError, SyntaxError, ValueError):
        # Unreadable test code could load anything; unreadable product code is a failing import anyway.
        return path, set(), set(), set(), False, path.startswith("tests/")
    module, is_init, test_code = module_name(path), path.endswith("__init__.py"), path.startswith("tests/")
    refs: set[str] = set()
    lazy_refs: set[str] = set()
    strings: set[str] = set()
    patched: set[str] = set()  # strings passed straight to a call that is not a lookup
    calls: set[str] = set()
    packages: set[str] = set()
    untraceable = False
    for node, lazy in _walk(tree):
        (lazy_refs if lazy and not test_code else refs).update(_import_refs(node, module, is_init))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            untraceable |= test_code and bool(_LOADER_TEXT.search(node.value))
            if len(node.value) < 300:
                strings.add(node.value)
        elif isinstance(node, ast.Call):
            calls.add(name := _call_name(node))
            if name not in _LOOKUP_CALLS:
                patched.update(a.value for a in node.args if isinstance(a, ast.Constant) and isinstance(a.value, str))
            arg = node.args[0] if node.args else None
            if name in _NAME_LOADERS and arg is not None and not (isinstance(arg, ast.Constant)
                                                                  and isinstance(arg.value, str)):
                if package := _name_prefix(arg):
                    packages.add(package)
                untraceable |= test_code and not package
            elif name in _PATH_LOADERS or (name == "exec" and isinstance(node.func, ast.Name)):
                untraceable |= test_code
    if test_code:
        # The shared harness counts only patch targets: its sys.modules.get(...) resets touch a
        # module only when a test imported it, and that test is selected through its own import.
        refs.update(ref for s in (patched if _is_harness(path) else strings) for ref in _string_refs(s))
    elif any(_DYNAMIC_IMPORT_CALL.search(c) for c in calls):
        # Imported when the code that reads the name runs, so a lazy ref wherever the string sits.
        lazy_refs.update(ref for s in strings for ref in _string_refs(s))
    if calls & _DISCOVERY_CALLS and not test_code:
        packages.add(module if is_init else module.rpartition(".")[0])
    walker = test_code and bool(_TREE_WALK.search(source) and _REPO_ROOT_REF.search(source))
    return path, refs, lazy_refs, packages, walker, untraceable


class Graph:
    """Reverse import index over every tracked ``.py`` file."""

    def __init__(self, root: Path, files: list[str]) -> None:
        self.module_of = {f: module_name(f) for f in files}
        self.modules = set(self.module_of.values())
        self.tops = {m.split(".")[0] for m in self.modules}
        self.by_basename: dict[str, set[str]] = defaultdict(set)
        for mod in self.modules:
            self.by_basename[mod.rsplit(".", 1)[-1]].add(mod)
        # module name prefix -> files whose refs start with it
        self.eager: dict[str, set[str]] = defaultdict(set)
        self.lazy: dict[str, set[str]] = defaultdict(set)
        self.subtree: dict[str, set[str]] = defaultdict(set)  # package -> files that load all of it
        self.tree_walkers: set[str] = set()
        self.untraceable: set[str] = set()  # test-tree files loading code by a computed name or path
        with ProcessPoolExecutor(max_workers=min(os.cpu_count() or 2, 8)) as pool:
            for result in pool.map(scan, itertools.repeat(root), files, chunksize=128):
                self._add(*result)

    def _by_basename(self, name: str, path: str) -> set[str]:
        """Modules called ``name``: those under a directory ``path`` names (tests/pm/x.py -> pm/)
        first; a name many unrelated modules share (worker, main, cli) maps to none of them."""
        found = self.by_basename.get(name, set())
        near = {m for m in found if m.split(".")[0] in path.split("/")[:-1]}
        return near or (found if len(found) <= 3 else set())

    def _current(self, ref: str) -> str:
        """``ref`` under its current name: the ``MOVES`` table, then the child names the compat
        finder derives from it (a module really at the derived name wins, as in the finder)."""
        if new := current_name(ref, MOVES):
            return new
        parts = ref.split(".")
        for size in range(len(parts), 1, -1):
            old = ".".join(parts[:size])
            if old in _CHILD_NAMES and old not in self.modules:
                return _CHILD_NAMES[old] + ref[len(old):]
        return ref

    def _resolve(self, ref: str, path: str) -> set[str]:
        if ref.startswith("py:"):
            name = ref[3:]
            return {module_name(name)} if "/" in name else self._by_basename(name[:-3], path)
        ref = self._current(ref)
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

    def _add(self, path: str, refs: set[str], lazy_refs: set[str], packages: set[str], walker: bool,
             untraceable: bool) -> None:
        module = self.module_of[path]
        if "." in module:
            refs = {*refs, module.rsplit(".", 1)[0]}  # its package __init__ runs first
        self._index(self.eager, path, refs)
        self._index(self.lazy, path, lazy_refs)
        for package in packages:
            self.subtree[self._current(package)].add(path)
        if walker:
            self.tree_walkers.add(path)
        if untraceable:
            self.untraceable.add(path)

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


def _data_file_readers(root: Path, path: str, local: bool) -> set[str]:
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

    candidates = _grep(root, {name, *dirs}, "*.py", local)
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


def select(changed: list[str], root: Path = ROOT, local: bool = False) -> tuple[str | None, list[str], int]:
    """``(full-run reason or None, selected test files, suite size)``. ``local`` counts untracked files."""
    universe = [p.relative_to(root).as_posix() for p in _discover_files([root / r for r in _DEFAULT_ROOTS])]
    relevant = [f for f in dict.fromkeys(changed) if f and not (_py_irrelevant(f) or _is_catalog_data(f))]
    if full := next((f for f in relevant if f.startswith(_FULL_PREFIXES)), None):
        return f"{full} is test harness, dependency or CI configuration", universe, len(universe)
    if gone := next((f for f in relevant if f.endswith(".py") and not (root / f).is_file()), None):
        return f"{gone} was deleted or renamed", universe, len(universe)
    if plugin := next((f for f in relevant if f.startswith("plugins/")), None):
        return f"{plugin} is a plugin, loaded by path where no import names it", universe, len(universe)
    if not relevant:
        return None, [], len(universe)
    changed_code: set[str] = set()  # changed .py files, and the ones naming a changed data file
    for f in relevant:
        readers = {f} if f.endswith(".py") else _data_file_readers(root, f, local)
        if not readers:
            return f"no Python file names {f}", universe, len(universe)
        changed_code |= readers
    graph = Graph(root, _git(root, "ls-files", *(("--cached", "--others", "--exclude-standard") if local else ()),
                             "*.py"))
    # Code loaded by a computed name or path may be the change: such files always count as reached.
    changed_code |= graph.untraceable
    affected = graph.importers({module_name(f) for f in changed_code}) | changed_code
    if any(not f.startswith("tests/") for f in relevant):
        affected |= graph.tree_walkers
    conftest_dirs = tuple(f[: -len("conftest.py")] for f in affected if _is_conftest(f))
    return None, sorted(t for t in universe if t in affected or t.startswith(conftest_dirs)), len(universe)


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
        reason, tests, total = select(changed, local=not (args.head or args.changed_from))
    if args.output:
        Path(args.output).write_text("".join(f"{t}\n" for t in ([] if reason else tests)), encoding="utf-8")
    print(f"FULL {reason}" if reason else f"SELECTED {len(tests)} {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
