#!/usr/bin/env python3
"""Fail when tracked production code imports the tools.lazy_deps stub.

``tools/lazy_deps.py`` survives only as an old-updater stub that raises or
stops for relaunch; pm.extras (available / ensure_import / ensure_and_bind)
is the only lazy-install surface. A production import of the stub never
gets its dependencies, so this guard blocks the migration from silently
re-opening.

- **Tracked inventory.** The file list comes from ``git ls-files``, so
  ignored worktree/build debris is never walked. The check never passes
  by scanning nothing: an inventory that cannot be built (not a repo,
  git failure) or that contains no ``*.py`` files at all FAILS (exit 2).
- **AST import analysis.** Matches real import statements only:
  ``import tools.lazy_deps`` and dotted variants, ``from tools import
  lazy_deps``, ``from tools.lazy_deps...`` and the relative forms
  (``from . import lazy_deps``, ``from .lazy_deps import ...``) resolved
  inside the tracked ``tools/`` package. Comments, docstrings, and other
  prose mentions are ignored by construction.
- **Errors are failures.** A tracked file that cannot be read, decoded,
  or parsed is reported and fails the run (exit 2), not skipped.

tests/ files are out of scope: tests may reference the stub module to
assert its behaviour.

Exit codes: 0 = clean, 1 = offenders found (exact ``path:line`` sites on
stdout), 2 = inventory/analysis error.

Usage:
    python scripts/ci/check_lazy_deps_imports.py [repo_root]

Wired unconditionally into .github/workflows/repo-guards.yml
(blocking step); the contract tests driving this CLI against fixture
repos live in tests/pm/test_no_lazy_deps.py.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path, PurePosixPath

_STUB_MODULE = "tools.lazy_deps"
_DELETED_PARENT = "tools"
# The move gives every top-level package one new name under this package; the stub is caught under
# both, including in a tree whose MOVES does not list it yet.
_MOVED_UNDER = "hermes_agent."


def _old_name(module: str) -> str:
    return module.removeprefix(_MOVED_UNDER)


def _tracked_python_files(root: Path) -> list[str]:
    """Tracked ``*.py`` paths (repo-relative, POSIX separators) minus tests/."""
    proc = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-z", "--", "*.py"],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(
            f"inventory failed: git ls-files exited {proc.returncode}: "
            f"{proc.stderr.decode(errors='replace').strip()}\n"
        )
        raise SystemExit(2)
    names = proc.stdout.decode(errors="replace").split("\0")
    deleted = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--deleted", "-z", "--", "*.py"],
        capture_output=True, check=True,
    )
    removed = set(deleted.stdout.decode(errors="replace").split("\0"))
    files = sorted(
        n.replace("\\", "/")
        for n in names
        if n.endswith(".py") and n not in removed
        and not n.replace("\\", "/").startswith("tests/")
    )
    if not files:
        sys.stderr.write(
            "inventory failed: no tracked *.py files under "
            f"{root} — refusing to pass an empty inventory\n"
        )
        raise SystemExit(2)
    return files


def _relative_target(relpath: str, node: ast.ImportFrom) -> str | None:
    """Absolute module a relative from-import resolves to for *relpath*.

    ``level`` 1 is the file's own package; each further level climbs one
    package. Returns None when the import escapes the repo root (never a
    real module, so never the stub).
    """
    parts = PurePosixPath(relpath).with_suffix("").parts[:-1]
    up = node.level - 1
    if up > len(parts):
        return None
    base = parts[: len(parts) - up] if up else parts
    mod = node.module.split(".") if node.module else []
    return ".".join([*base, *mod])


def _import_nodes(tree: ast.AST) -> Iterator[ast.Import | ast.ImportFrom]:
    """Imports are statements. Follow suites, exception handlers and match cases only."""
    pending = [tree]
    while pending:
        node = pending.pop()
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            yield node
        else:
            for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                pending.extend(getattr(node, field, ()))


def _import_sites(tree: ast.AST, relpath: str) -> list[str]:
    """``relpath:line: <description>`` for every tools.lazy_deps import, under its old or new name."""
    sites: list[str] = []
    for node in _import_nodes(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if _old_name(alias.name) == _STUB_MODULE or _old_name(alias.name).startswith(
                    _STUB_MODULE + "."
                ):
                    sites.append(
                        f"{relpath}:{node.lineno}: import of stub module "
                        f"'{alias.name}'"
                    )
        else:
            names = ", ".join(a.name for a in node.names)
            kind: str | None = None
            if node.level == 0:
                module = node.module and _old_name(node.module)
                if module == _STUB_MODULE or (
                    module and module.startswith(_STUB_MODULE + ".")
                ) or module == _DELETED_PARENT and any(
                    a.name == "lazy_deps" for a in node.names
                ):
                    kind = f"'{node.module} ({names})'"
            else:
                resolved = _relative_target(relpath, node)
                module = resolved and _old_name(resolved)
                if module == _DELETED_PARENT and any(
                    a.name == "lazy_deps" for a in node.names
                ) or module == _STUB_MODULE or (
                    module and module.startswith(_STUB_MODULE + ".")
                ):
                    kind = f"'{resolved} ({names})' (relative)"
            if kind is not None:
                sites.append(
                    f"{relpath}:{node.lineno}: from-import of stub module {kind}"
                )
    return sites


def _scan_files(
    root: Path,
    *,
    paths: Iterable[str] | None = None,
    read_text=None,
    parse_ast=None,
) -> tuple[list[str], list[str]]:
    if paths is not None:
        relpaths = [
            rel
            for raw in sorted({p.replace("\\", "/") for p in paths})
            if (rel := raw).endswith(".py")
            and not (PurePosixPath(rel).parts and PurePosixPath(rel).parts[0] == "tests")
            and (root / rel).is_file()
        ]
    else:
        relpaths = _tracked_python_files(root)

    offenders: list[str] = []
    errors: list[str] = []
    for relpath in relpaths:
        path = root / relpath
        try:
            if parse_ast is not None:
                tree = parse_ast(path)
            else:
                source = read_text(path) if read_text is not None else path.read_bytes()
                tree = ast.parse(source, filename=str(path))
        except (OSError, UnicodeDecodeError, SyntaxError, ValueError) as exc:
            errors.append(f"{relpath}: inventory/read/parse failed: {exc}")
            continue
        offenders.extend(_import_sites(tree, relpath))
    return offenders, errors


def _format_summary(offenders: list[str], errors: list[str]) -> tuple[int, str, str]:
    """Return ``(exit_code, stdout_text, stderr_text)`` for CLI and in-process callers."""
    if errors:
        err_lines = [
            *(f"inventory error: {err}" for err in errors),
            f"{len(errors)} tracked file(s) could not be analyzed — "
            "failing the check rather than scanning a partial inventory",
        ]
        return 2, "", "\n".join(err_lines)
    if offenders:
        out_text = "\n".join(sorted(offenders))
        err_text = (
            f"{len(offenders)} import(s) of '{_STUB_MODULE}' (old-updater stub — "
            "it never provides dependencies). Migrate to pm.extras "
            "(available / ensure_import / ensure_and_bind)."
        )
        return 1, out_text, err_text
    return 0, "", ""


def run_check(
    root: Path,
    *,
    paths: Iterable[str] | None = None,
    read_text=None,
    parse_ast=None,
) -> tuple[int, str]:
    if not root.is_dir():
        return 2, f"no such directory: {root}"
    offenders, errors = _scan_files(root, paths=paths, read_text=read_text, parse_ast=parse_ast)
    rc, out_text, err_text = _format_summary(offenders, errors)
    combined = "\n".join(part for part in (out_text, err_text) if part)
    return rc, combined


def main(argv: list[str]) -> int:
    root = Path(argv[1]) if len(argv) > 1 else Path.cwd()
    if not root.is_dir():
        print(f"no such directory: {root}", file=sys.stderr)
        return 2
    offenders, errors = _scan_files(root)
    rc, out_text, err_text = _format_summary(offenders, errors)
    if out_text:
        print(out_text)
    if err_text:
        print(err_text, file=sys.stderr)
    return rc


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
