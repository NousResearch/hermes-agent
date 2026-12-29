#!/usr/bin/env python3
"""Fail when a function the CodeQL setup trusts has changed since it was last reviewed.

The local CodeQL queries and model pack stop reporting data that has passed through a few
named functions: validators such as ``get_profile_dir`` and masking helpers such as
``mask_secret``. CodeQL trusts them by name. If one is renamed, the scan gets noisy and
someone notices. If one is weakened (a validator that stops validating), the scan stays quiet
and nobody does. This check closes that gap: ``.github/codeql/trusted-functions.json`` records
a hash of each trusted function, and a change to one fails here until the hash is updated.
The pin file is under ``.github/``, so updating it needs a code-owner review, which is the
point: someone confirms the function still does what the queries assume.

    python scripts/ci/check_codeql_trusted_functions.py            # check
    python scripts/ci/check_codeql_trusted_functions.py --update   # re-pin after review

The hash covers the code only. Comments, blank lines and the docstring can change freely.

The credential queries match their masking helpers by bare name in any module. Entries marked
``"trusted_by_name": true`` therefore also fail when another scanned file defines, assigns or
renames an import to the same name: that lookalike would be trusted without review.

Exit codes: 0 = all pinned code unchanged, 1 = something changed or is missing, 2 = bad pin file.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import os
import sys
import tokenize
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PIN_FILE = ".github/codeql/trusted-functions.json"
# codeql.yml's paths-ignore for Python, plus dependency and cache dirs: a lookalike there is never scanned.
_UNSCANNED_PATHS = frozenset({"tests", "tests-js", "evals", "contributors", ".github/codeql/canaries"})
_UNSCANNED_DIRS = frozenset({"__tests__", "node_modules", "__pycache__"})


# Module-level statements whose bodies still run at module level: a rebinding inside one counts.
_BLOCK_FIELDS = ("body", "orelse", "finalbody", "handlers", "cases")
_NEW_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


def _target_names(target: ast.expr | None) -> set[str]:
    """Names an assignment target binds: ``a``, ``a, *b``, ``[a, b]``; never ``a.x`` or ``a[i]``, which bind nothing."""
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, ast.Starred):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        return set().union(*(_target_names(element) for element in target.elts))
    return set()


def _own_expressions(node: ast.AST) -> list[ast.AST]:
    """The expressions of one statement, without its nested statement blocks or new scopes."""
    found: list[ast.AST] = []
    pending = [value for field, value in ast.iter_fields(node) if field not in _BLOCK_FIELDS]
    while pending:
        value = pending.pop()
        if isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, ast.AST) and not isinstance(value, (ast.stmt, *_NEW_SCOPES)):
            found.append(value)
            pending.extend(ast.iter_child_nodes(value))
    return found


def _binds(node: ast.AST, name: str) -> bool:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return node.name == name
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return any((alias.asname or alias.name.split(".")[0]) == name for alias in node.names)
    names: set[str] = set()
    if isinstance(node, ast.Assign):
        names = set().union(*(_target_names(target) for target in node.targets))
    elif isinstance(node, ast.AnnAssign):
        names = _target_names(node.target) if node.value is not None else set()  # a bare ``x: T`` binds nothing
    elif isinstance(node, (ast.AugAssign, ast.For, ast.AsyncFor)):
        names = _target_names(node.target)
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        names = set().union(*(_target_names(item.optional_vars) for item in node.items))
    for expr in _own_expressions(node):  # walrus targets; ``case x:`` captures
        if isinstance(expr, ast.NamedExpr):
            names |= _target_names(expr.target)
        elif isinstance(expr, (ast.MatchAs, ast.MatchStar)) and expr.name:
            names.add(expr.name)
        elif isinstance(expr, ast.MatchMapping) and expr.rest:
            names.add(expr.rest)
    return name in names


def _bindings(tree: ast.Module, name: str) -> list[ast.AST]:
    """Every module-level statement that binds ``name``, including ones nested in if/try/with/for/match blocks.

    A second binding (a later ``def`` or assignment, an import over it) replaces the reviewed code at
    import time while the first one still hashes clean, so the check counts them all.
    """
    found: list[ast.AST] = []
    pending: list[ast.AST] = list(tree.body)
    while pending:
        node = pending.pop(0)
        if _binds(node, name):
            found.append(node)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in _BLOCK_FIELDS:
            pending.extend(getattr(node, field, None) or [])
    return found


def _find(tree: ast.Module, name: str) -> ast.stmt | None:
    """The one module-level function, class or assignment called ``name``; None when absent or bound twice."""
    found = _bindings(tree, name)
    node = found[0] if len(found) == 1 else None
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)):
        return node
    return None


def _char_col(line: str, byte_col: int) -> int:
    """The character index of an AST column, which counts UTF-8 bytes."""
    return len(line.encode("utf-8")[:byte_col].decode("utf-8", errors="ignore"))


def code_hash(source: str, name: str) -> str | None:
    """sha256 of ``name``'s code in ``source``: no docstring, comments or blank lines.

    Works on source lines, not on an AST dump, so the hash is the same on every Python version.
    """
    node = _find(ast.parse(source), name)
    if node is None:
        return None
    first = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
    body = getattr(node, "body", None)
    doc = body[0] if isinstance(body, list) and body and isinstance(body[0], ast.Expr) \
        and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str) else None
    comment_at = {
        token.start[0]: token.start[1]
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
    }
    kept = []
    # Split only where the parser ends a line: str.splitlines() also breaks on \f, \x85 and \u2028,
    # which would shift every later line number off the AST's.
    lines = io.StringIO(source, newline=None).read().split("\n")
    for number, line in enumerate(lines[first - 1:node.end_lineno], start=first):
        text = line[:comment_at[number]] if number in comment_at else line
        if doc is not None and doc.lineno <= number <= (doc.end_lineno or doc.lineno):
            # Drop only the docstring's own span: code sharing its first or last line
            # (``"""doc"""; return value``) still runs, so it stays in the hash.
            start = _char_col(line, doc.col_offset) if number == doc.lineno else 0
            end = _char_col(line, doc.end_col_offset or 0) if number == doc.end_lineno else len(line)
            text = text[:start] + text[end:]
        if not text.strip():
            continue
        kept.append(text.rstrip())
    return hashlib.sha256("\n".join(kept).encode("utf-8")).hexdigest()


def _scanned_python_files(root: Path):
    """The Python files the CodeQL scan reads: the tree minus codeql.yml's paths-ignore and tool/VCS dirs."""
    for directory, subdirs, files in os.walk(root):
        rel = Path(directory).relative_to(root).as_posix()
        subdirs[:] = [
            d for d in subdirs
            if d not in _UNSCANNED_DIRS and f"{rel}/{d}".removeprefix("./") not in _UNSCANNED_PATHS
            and not (d.startswith(".") and d != ".github")
        ]
        yield from (Path(directory) / f for f in files if f.endswith(".py"))


def _is_first_party(node: ast.ImportFrom, root: Path) -> bool:
    """A relative import, or one whose top-level package is in this tree (and so is scanned itself)."""
    if node.level or not node.module:
        return bool(node.level)
    top = node.module.split(".", 1)[0]
    return (root / top).is_dir() or (root / f"{top}.py").is_file()


def _lookalike_bindings(tree: ast.Module, name: str, root: Path) -> list[int]:
    """Lines that bind ``name`` to something other than the pinned helper.

    Any store of the name counts: a def or class, an assignment of any shape, a parameter
    (``def f(mask_secret=identity)``), a loop, ``with``, ``except`` or ``match`` target, an attribute
    of that name (``self.mask_secret = ...``), an import renamed to it, or an import of it from a
    third-party package. Importing it from this tree is fine: that module is scanned too, so a
    lookalike there is caught where it is defined. Not caught: a third-party object whose own method
    is called ``mask_secret``; the query trusts ``x.mask_secret(...)`` on any ``x``.
    """
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            third_party = isinstance(node, ast.ImportFrom) and not _is_first_party(node, root)
            binds = any(
                (alias.asname or alias.name.split(".")[0]) == name
                and (third_party or alias.name.rsplit(".", 1)[-1] != name)
                for alias in node.names
            )
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            binds = node.name == name
        elif isinstance(node, ast.Name):
            binds = node.id == name and isinstance(node.ctx, ast.Store)
        elif isinstance(node, ast.Attribute):
            binds = node.attr == name and isinstance(node.ctx, ast.Store)
        elif isinstance(node, ast.arg):
            binds = node.arg == name
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            binds = node.name == name
        elif isinstance(node, ast.MatchMapping):
            binds = node.rest == name
        else:
            continue
        if binds:
            lines.append(node.lineno)
    return lines


def lookalikes(root: Path, entries: list[dict]) -> list[str]:
    """Same-named definitions outside the pinned file for names the queries trust in any module.

    The credential queries match these helpers by bare name, so a second function with the same
    name elsewhere is trusted too while the pin still hashes the reviewed one clean.
    """
    by_name = {entry["name"]: entry["file"] for entry in entries if entry.get("trusted_by_name") is True}
    problems: list[str] = []
    if not by_name:
        return problems
    for path in _scanned_python_files(root):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        names = [name for name, pinned in by_name.items() if name in text and rel != pinned]
        if not names:
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue  # CodeQL cannot extract it either
        for name in names:
            problems.extend(
                f"{by_name[name]}::{name}: also bound at {rel}:{line}; the CodeQL queries trust "
                f"this name in any module, so rename it there"
                for line in _lookalike_bindings(tree, name, root)
            )
    return problems


def check(root: Path, entries: list[dict]) -> list[str]:
    problems: list[str] = []
    for entry in entries:
        label = f"{entry['file']}::{entry['name']}"
        path = root / entry["file"]
        if not path.is_file():
            problems.append(f"{label}: file not found")
            continue
        source = path.read_text(encoding="utf-8-sig")
        bound = len(_bindings(ast.parse(source), entry["name"]))
        actual = code_hash(source, entry["name"])
        if bound > 1:
            problems.append(f"{label}: bound {bound} times at module level; the pin covers one definition")
        elif bound == 1 and actual is None:
            problems.append(f"{label}: not found (bound here by an import or statement the pin cannot hash; "
                            "pin the definition in the module that defines it)")
        elif actual is None:
            problems.append(f"{label}: not found (renamed or removed?)")
        elif actual != entry.get("sha256"):
            problems.append(f"{label}: code changed")
        entry["_actual"] = actual
    return problems + lookalikes(root, entries)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--update", action="store_true", help="record the current hashes")
    parser.add_argument("--root", type=Path, default=REPO, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    pin_path = args.root / PIN_FILE
    try:
        pins = json.loads(pin_path.read_text(encoding="utf-8-sig"))
        entries = pins["trusted"]
        for entry in entries:
            if not all(isinstance(entry.get(key), str) for key in ("file", "name", "trusted_for")):
                raise ValueError(f"entry needs file, name and trusted_for: {entry!r}")
            if not isinstance(entry.get("trusted_by_name", False), bool):
                raise ValueError(f"trusted_by_name must be true or false: {entry!r}")
        by_name = [entry["name"] for entry in entries if entry.get("trusted_by_name")]
        if len(by_name) != len(set(by_name)):
            raise ValueError(f"trusted_by_name entries must have distinct names: {sorted(by_name)!r}")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"::error::{PIN_FILE}: unreadable or malformed ({exc!r})")
        return 2
    if not entries:
        print(f"::error::{PIN_FILE}: lists no trusted functions")
        return 2

    problems = check(args.root, entries)
    if args.update:
        missing = [p for p in problems if "not found" in p or "bound " in p]
        if missing:
            for problem in missing:
                print(f"::error::CodeQL trusted function {problem}")
            return 1
        for entry in entries:
            entry["sha256"] = entry.pop("_actual")
        pin_path.write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {PIN_FILE}: {len(entries)} entries, {len(problems)} changed.")
        return 0

    for problem in problems:
        print(f"::error::CodeQL trusted function {problem}")
    if problems:
        print(
            "\nThe CodeQL queries treat data that has passed through these functions as safe.\n"
            "Each entry's `trusted_for` in the pin file says what the queries assume.\n"
            "  1. Confirm the function still guarantees that. If it no longer does, change the\n"
            "     query or model under .github/codeql/ that trusts it, in this PR.\n"
            "  2. Run: python scripts/ci/check_codeql_trusted_functions.py --update\n"
            f"  3. Commit {PIN_FILE}. A code owner reviews it."
        )
        return 1
    print(f"CodeQL trusted functions: {len(entries)} pinned, all unchanged.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
