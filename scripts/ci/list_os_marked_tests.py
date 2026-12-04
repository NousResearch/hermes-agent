#!/usr/bin/env python3
"""List the test files that carry a platforms() gate for a given platform.

Used by the OS lanes of ``.github/workflows/tests-os.yml`` to scope what
the macOS and Windows lanes import.

Why scope at all, when ``pytest -m platforms`` already selects correctly?
Because ``-m`` filters AFTER collection, and collection IMPORTS every test
module under ``tests/``. On the Linux lane that is fine (it runs them all
anyway), but on the macOS lane it would drag ~900 unrelated modules through
import on a host they were never expected to import on — one unrelated
ImportError would fail a job whose actual subject passed. Narrowing the
paths keeps each lane's failure signal about its own tests.

``-m platforms`` (plus the conftest's per-test host skips) remains the
authoritative selector: this script only decides which files get imported,
never which tests run. Over-selecting here is harmless (the skips drop the
extras); the failure mode to care about is UNDER-selecting, which is why
the workflow fails the job when zero tests end up selected.

A file matches when a quoted spec inside a ``mark.platforms(...)`` call
COVERS the platform, resolved the way the conftest gate resolves it:
``"posix"`` covers linux and macOS, ``"any"`` covers every lane, and a
negated spec (``"not macos"``) lists on every lane since it admits all the
others (and the named one keeps its import, harmlessly). Matching the
literal word only would drop every ``platforms("posix")`` file from the
macOS lane. The match is anchored inside the string literal so bare
identifiers (a variable named ``windows``) don't produce false positives.

Usage:
    python scripts/ci/list_os_marked_tests.py [--skip-integration-modules] macos [tests_root]

``--skip-integration-modules`` drops files whose module-level ``pytestmark``
carries ``mark.integration``. A lane selecting ``not integration`` (tests-os)
deselects every test in such a file, so listing it only pays its import.
A per-test ``integration`` mark keeps its file, and so does any ``pytestmark``
binding the scan does not fully model (see ``module_marked_integration``).

Prints one path per line (POSIX separators, repo-relative), sorted. Exits
non-zero when no file matches (a renamed spec or broken selection would
otherwise report a green lane that ran nothing).
"""

from __future__ import annotations

import ast
import os
import re
import sys
from pathlib import Path

_VALID_PLATFORMS = ("linux", "macos", "windows")

# Mirrors tests/_fixtures/platform_gating.py::_PLATFORM_ALIASES, keyed by lane name rather than
# sys.platform value: this side never runs on the host it is asking about.
_SPEC_HOSTS = {
    "linux": frozenset({"linux"}),
    "macos": frozenset({"macos"}),
    "windows": frozenset({"windows"}),
    "posix": frozenset({"linux", "macos"}),
    "any": frozenset(_VALID_PLATFORMS),
}
_SKIP_INTEGRATION_FLAG = "--skip-integration-modules"
_PYTESTMARK = "pytestmark"
_PLATFORMS_CALL = re.compile(r"mark\.platforms\(([^)]*)\)")
_QUOTED = re.compile(r"""["']([^"']*)["']""")


def gated_specs(text: str) -> set[str]:
    """Every quoted spec inside the ``mark.platforms(...)`` calls of a test file.

    Keyword values (``arch="arm64"``) come along; they resolve to no host below,
    so they can never select a lane.
    """
    return {
        spec.strip().lower()
        for call in _PLATFORMS_CALL.finditer(text)
        for spec in _QUOTED.findall(call.group(1))
    }


def spec_hosts(spec: str) -> frozenset[str]:
    """Lane names a spec admits; ``not X`` admits every lane but X's; unknown → none."""
    leaf = spec.removeprefix("not ").strip()
    hosts = _SPEC_HOSTS.get(leaf, frozenset())
    return _SPEC_HOSTS["any"] - hosts if spec.startswith("not ") else hosts


def file_gates_on(text: str, platform: str) -> bool:
    """True when some spec covers *platform* — or is negated (see module docstring)."""
    return any(
        platform in spec_hosts(spec) or spec.startswith("not ") for spec in gated_specs(text)
    )


def _is_integration_mark(node: ast.expr) -> bool:
    """``pytest.mark.integration`` / ``mark.integration``, called or not."""
    if isinstance(node, ast.Call):
        node = node.func
    if not (isinstance(node, ast.Attribute) and node.attr == "integration"):
        return False
    owner = node.value
    return (isinstance(owner, ast.Attribute) and owner.attr == "mark") or (
        isinstance(owner, ast.Name) and owner.id == "mark"
    )


def _marks_integration(value: ast.expr) -> bool:
    """A ``pytestmark`` value that unconditionally applies the integration mark.

    Only the mark itself or a list/tuple holding it counts: a conditional
    expression may resolve without it, and then the file's tests could run.
    """
    if isinstance(value, (ast.List, ast.Tuple)):
        return any(_is_integration_mark(elt) for elt in value.elts)
    return _is_integration_mark(value)


def _plain_binding_targets(node: ast.stmt) -> list[ast.expr]:
    """Targets of a top-level ``pytestmark =`` / ``+=`` / ``: T =`` the scan models; else []."""
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, ast.AugAssign) or (isinstance(node, ast.AnnAssign) and node.value):
        targets = [node.target]
    else:
        return []
    if not all(isinstance(t, ast.Name) for t in targets):
        return []
    return targets if any(t.id == _PYTESTMARK for t in targets) else []


def _touches_pytestmark(node: ast.AST) -> bool:
    """Whether *node* may bind, rebind or delete ``pytestmark`` (over-approximated).

    Catches stores inside compound statements, functions and classes (``global``
    included), tuple and starred targets, ``del``, imports, attribute stores
    (``module.pytestmark``) and the string ``"pytestmark"`` (``globals()[...]``,
    ``setattr``).
    """
    if isinstance(node, ast.Name):
        return node.id == _PYTESTMARK and not isinstance(node.ctx, ast.Load)
    if isinstance(node, ast.Attribute):
        return node.attr == _PYTESTMARK
    if isinstance(node, ast.Constant):
        return node.value == _PYTESTMARK
    if isinstance(node, ast.alias):
        return _PYTESTMARK in (node.asname, node.name.rpartition(".")[2])
    if isinstance(node, ast.MatchMapping):
        return node.rest == _PYTESTMARK
    # def / class / ``except ... as`` / ``case ... as`` / ``case [*name]``.
    return getattr(node, "name", None) == _PYTESTMARK


def module_marked_integration(text: str) -> bool:
    """True only when every test of the module certainly carries ``mark.integration``.

    Fail-open: the file is dropped only if every binding of ``pytestmark``
    anywhere in it is a plain top-level statement modelled here, and the
    last ``=`` (or a later ``+=``) applies the mark unconditionally. A plain
    ``=`` replaces the marks, ``+=`` only adds, and marks never come off a
    test. Anything else touching the name (a rebinding under ``if``/``try``,
    a tuple target, ``globals()``...) keeps the file listed, as does an
    unparseable file (its pytest run reports the error).
    """
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False
    plain = [node for node in tree.body if _plain_binding_targets(node)]
    modelled = {id(t) for node in plain for t in _plain_binding_targets(node)}
    if any(_touches_pytestmark(n) and id(n) not in modelled for n in ast.walk(tree)):
        return False
    marked = False
    for node in plain:
        added = _marks_integration(node.value)
        marked = (marked or added) if isinstance(node, ast.AugAssign) else added
    return marked


def find_marked_files(
    platform: str, root: Path, *, skip_integration_modules: bool = False
) -> list[Path]:
    """Return every ``test_*.py`` under *root* gating on *platform*."""
    hits: list[Path] = []
    # os.walk, not Path.rglob: rglob raises FileNotFoundError when a directory
    # (a sibling job's __pycache__) vanishes mid-scan; os.walk skips it.
    for dirpath, _dirnames, filenames in os.walk(root):
        for fname in filenames:
            if not (fname.startswith("test_") and fname.endswith(".py")):
                continue
            path = Path(dirpath) / fname
            try:
                text = path.read_text(encoding="utf-8-sig", errors="replace")
            except OSError:
                continue
            if not file_gates_on(text, platform):
                continue
            if skip_integration_modules and module_marked_integration(text):
                continue
            hits.append(path)
    return sorted(hits)


def main(argv: list[str]) -> int:
    skip_integration_modules = _SKIP_INTEGRATION_FLAG in argv
    argv = [arg for arg in argv if arg != _SKIP_INTEGRATION_FLAG]
    if len(argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    platform = argv[1]
    if platform not in _VALID_PLATFORMS:
        print(
            f"unknown platform {platform!r}; valid: {', '.join(_VALID_PLATFORMS)}",
            file=sys.stderr,
        )
        return 2
    tests_root = Path(argv[2]) if len(argv) > 2 else Path("tests")
    if not tests_root.is_dir():
        print(f"no such directory: {tests_root}", file=sys.stderr)
        return 2
    hits = find_marked_files(
        platform, tests_root, skip_integration_modules=skip_integration_modules
    )
    for path in hits:
        print(path.as_posix())
    if not hits:
        print(
            f"no test files gate on {platform!r} under {tests_root} — "
            "either the spec vocabulary changed or selection is broken",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
