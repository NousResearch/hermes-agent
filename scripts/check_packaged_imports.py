#!/usr/bin/env python3
"""Fail when packaged code imports a regular package that the wheel would not ship.

Root single-file modules reach the wheel through ``setup.py::_root_py_modules``; packages reach
it only through ``[tool.setuptools.packages.find] include`` in ``pyproject.toml``. A module
turned into a folder (``toolsets.py`` -> ``toolsets/``, ``acp_adapter/server.py`` ->
``acp_adapter/server/``) leaves the first list, and unless the include patterns match the new
package, the installed wheel raises ``ModuleNotFoundError`` while a checkout keeps working.

Usage: python3 scripts/check_packaged_imports.py
"""
from __future__ import annotations

import ast
import subprocess
import sys
import tomllib
import unicodedata
from collections.abc import Iterable
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent


def _tracked_py(root: Path) -> list[str]:
    listed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=root, capture_output=True, text=True, check=True, timeout=60,
    ).stdout
    return [rel for rel in listed.split("\0") if rel]


def shipped_packages(root: Path, tracked: list[str]) -> set[str]:
    """Dotted names pyproject's ``packages.find`` ships: it defaults to ``namespaces = true``, so
    every directory holding tracked Python (``__init__.py`` or not) that an include pattern
    matches. Git paths are POSIX on every host."""
    include = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8-sig"))[
        "tool"]["setuptools"]["packages"]["find"]["include"]
    dirs = {PurePosixPath(rel).parent.parts for rel in tracked} - {()}
    packages = {".".join(parts[:i]) for parts in dirs for i in range(1, len(parts) + 1)}
    return {p for p in packages if any(fnmatchcase(p, pattern) for pattern in include)}


_IMPORT_ERRORS = {"ImportError", "ModuleNotFoundError"}


def _name(node: ast.expr | None) -> str | None:
    return getattr(node, "id", getattr(node, "attr", None))


def _same_scope(root: ast.AST):
    """``root`` and its descendants, minus the bodies of the functions it defines: those run when
    called, outside the guard."""
    stack = [root]
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            stack.extend(ast.iter_child_nodes(node))


def _guards_imports(node: ast.AST) -> bool:
    """``try`` with an ``except ImportError``/``ModuleNotFoundError`` handler that never re-raises,
    or ``if TYPE_CHECKING:``."""
    if isinstance(node, ast.Try | ast.TryStar):
        handlers = [h for h in node.handlers if any(
            _name(t) in _IMPORT_ERRORS
            for t in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type]))]
        return bool(handlers) and not any(isinstance(n, ast.Raise)
                                          for h in handlers for n in _same_scope(h))
    return isinstance(node, ast.If) and _name(node.test) == "TYPE_CHECKING"


def _optional_imports(tree: ast.AST) -> set[ast.AST]:
    """Nodes in the body of an import guard, which cannot fail an installed wheel's import: the
    handler catches the missing module, and ``TYPE_CHECKING`` is false at run time. The handlers,
    ``else`` and ``finally`` stay checked, and so do the functions a ``try`` body defines."""
    return {n for node in ast.walk(tree) if _guards_imports(node)
            for stmt in node.body
            for n in (ast.walk if isinstance(node, ast.If) else _same_scope)(stmt)}


def _raw_imports(tree: ast.AST, package: tuple[str, ...]) -> list[tuple[ast.AST, tuple[str, ...]]]:
    entries: list[tuple[ast.AST, tuple[str, ...]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            entries.append((node, tuple(alias.name for alias in node.names)))
        elif isinstance(node, ast.ImportFrom):
            base = package[: len(package) - node.level + 1] if node.level else ()
            module = ".".join((*base, *(node.module.split(".") if node.module else ()))).strip(".")
            if module:
                names = (module, *(f"{module}.{alias.name}" for alias in node.names if alias.name != "*"))
                entries.append((node, names))
    return entries


def imported_names(path: Path, package: tuple[str, ...], *, tree: ast.Module | None = None) -> set[str]:
    """Absolute module names a file imports. ``from x import y`` yields ``x`` and ``x.y``, since
    ``y`` may be a submodule; relative imports resolve against ``package``. Optional imports
    (``_optional_imports``) are left out."""
    if tree is None:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    entries = _raw_imports(tree, package)
    if not entries:
        return set()
    optional = _optional_imports(tree)
    names: set[str] = set()
    for node, node_names in entries:
        if node not in optional:
            names.update(node_names)
    return names


def _unshipped_hits(name: str, unshipped: set[str]) -> set[str]:
    parts = name.split(".")
    return {".".join(parts[:i]) for i in range(1, len(parts) + 1) if ".".join(parts[:i]) in unshipped}


def unshipped_imports(
    root: Path,
    *,
    tracked: list[str] | None = None,
    only_files: Iterable[str] | None = None,
    read_text=None,
    parse_ast=None,
) -> list[str]:
    tracked = list(tracked) if tracked is not None else _tracked_py(root)
    shipped = shipped_packages(root, tracked)
    shipped_files = [rel for rel in tracked
                     if ("/" not in rel and rel != "setup.py")
                     or ".".join(PurePosixPath(rel).parent.parts) in shipped]
    if only_files is not None:
        wanted = {rel.replace("\\", "/") for rel in only_files}
        shipped_files = [rel for rel in shipped_files if rel in wanted]
    regular = {PurePosixPath(rel).parent.parts for rel in tracked
               if PurePosixPath(rel).name == "__init__.py"} - {()}
    # The outermost regular package on each chain that the wheel lacks; its parents are shipped or
    # namespace directories. Only an import naming one of these can fail in the wheel.
    unshipped = {next(".".join(parts[:i]) for i in range(1, len(parts) + 1)
                      if ".".join(parts[:i]) not in shipped and parts[:i] in regular)
                 for parts in regular
                 if ".".join(parts) not in shipped and all(p.isidentifier() for p in parts)}
    leaf_needles = tuple({
        leaf if leaf.isascii() else unicodedata.normalize("NFKD", leaf)
        for name in unshipped
        for leaf in (name.rsplit(".", 1)[-1],)
    })
    missing: set[str] = set()
    for rel in shipped_files:
        full = root / rel
        pkg = PurePosixPath(rel).parent.parts
        text = read_text(full) if read_text is not None else full.read_text(encoding="utf-8-sig")
        # Parse unconditionally so malformed shipped files fail identically to the strict guard.
        tree = parse_ast(full) if parse_ast is not None else ast.parse(text, filename=str(full))
        if not unshipped:
            continue
        # Python normalizes identifiers via NFKC; matching NFKD-normalized needles against an
        # NFKD-normalized haystack keeps the prefilter active and conservative on non-ASCII files.
        haystack = text if text.isascii() else unicodedata.normalize("NFKD", text)
        if "import" not in haystack:
            continue
        parent_unshipped = any(".".join(pkg[:i]) in unshipped for i in range(1, len(pkg) + 1))
        if not parent_unshipped and not any(needle in haystack for needle in leaf_needles):
            continue
        candidates = [
            (node, hits)
            for node, node_names in _raw_imports(tree, pkg)
            if (hits := {h for n in node_names for h in _unshipped_hits(n, unshipped)})
        ]
        if not candidates:
            continue
        optional = _optional_imports(tree)
        for node, hits in candidates:
            if node not in optional:
                missing.update(hits)
    return sorted(missing)


def run_check(
    root: Path = ROOT,
    *,
    tracked: list[str] | None = None,
    only_files: Iterable[str] | None = None,
    read_text=None,
    parse_ast=None,
) -> tuple[int, str]:
    missing = unshipped_imports(
        root, tracked=tracked, only_files=only_files, read_text=read_text, parse_ast=parse_ast
    )
    if missing:
        lines = [
            "Packaged code imports packages the wheel would not ship; add each to"
            " [tool.setuptools.packages.find] include in pyproject.toml:",
            *(f"  {name}" for name in missing),
        ]
        return 1, "\n".join(lines)
    return 0, "check_packaged_imports: OK"


def main() -> int:
    rc, output = run_check(ROOT)
    print(output, file=sys.stderr if rc != 0 else sys.stdout)
    return rc


if __name__ == "__main__":
    sys.exit(main())
