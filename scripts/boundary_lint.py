#!/usr/bin/env -S bash -c 'exec "$BASH" "$(dirname "$0")/run-in-hermes-env" python3 "$0" "$@"'
"""Report-only import lint for the core/module boundary, in both directions.

* **module -> core internals**: a bundled module imports a Hermes module or name that is not on the
  published plugin API (``hermes_cli/data/plugin_api.json``), e.g. ``gateway.run``. The rule is the one
  ``hermes plugins validate`` warns with (``plugin_validate_private_imports.private_import_findings``),
  so the lint and the plugin-author warning cannot drift.
* **core -> module**: core code imports a specific module (``plugins.platforms.discord.adapter``)
  instead of reaching it through discovery and the plugin contracts.

A *module* is a directory under ``plugins/`` with a ``plugin.yaml`` manifest, or a ``plugins/<name>/``
with a ``dashboard/manifest.json``. Everything else under ``plugins/`` (``plugin_loader``,
``plugin_utils``, ``plugins/memory/__init__.py`` discovery, ...) is core plugin plumbing. *Core* is
every other file of the shipped packages (pyproject ``packages.find``) and the root ``*.py`` modules;
tests, scripts, docs and skills are neither.

The same core files are also scanned for Blindfold Wiring, code that guesses a runtime contract
instead of reading a declared one (rules and gates: ``scripts/blindfold_lint.py``).

Existing violations never fail anything. ``scripts/boundary_lint_baseline.json`` counts each site by
file and target (``<file> <target>``); ``--check`` (and ``tests/scripts/test_boundary_lint.py``) fails
only when a key's count rises above it, and names that key. Run ``--update`` to record an intended site,
or to drop the entries a change removed.

**Gate 1, decision purity**, has no baseline: every module under ``agent/turn/decide/`` imports only
the computation-only standard library (``DECIDE_STDLIB``) and its own package, and calls no I/O
builtin (``DECIDE_IO_CALLS``); ``--check`` fails on any site. Imports under ``TYPE_CHECKING`` are types,
so they are allowed.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "scripts" / "boundary_lint_baseline.json"
DIRECTIONS = ("module_to_core", "core_to_module")
FIX_HINT = ("Import the published plugin API (hermes_cli/data/plugin_api.json) or reach the module through"
            " discovery; if the import is intended, run `python scripts/boundary_lint.py --update` and say why"
            " in the PR.")
_SKIP_PARTS = {"tests", "__pycache__", "node_modules", "dist", ".venv", "venv"}
DECIDE = "agent/turn/decide"
DECIDE_PACKAGE = DECIDE.replace("/", ".")
DECIDE_STDLIB = frozenset({
    "__future__", "abc", "bisect", "collections", "dataclasses", "decimal", "enum", "fractions",
    "functools", "heapq", "itertools", "math", "numbers", "operator", "re", "statistics", "string",
    "types", "typing",
})
DECIDE_IO_CALLS = frozenset({"open", "print", "input", "exec", "eval", "compile", "__import__", "breakpoint"})

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hermes_agent.compat.paths import original_module, original_path, tree_moves
from hermes_cli.plugin_validate_private_imports import (
    _hermes_packages,
    _imported,
    _type_checking_nodes,
    private_import_findings,
)
from scripts import blindfold_lint

RULES = (*DIRECTIONS, *blindfold_lint.RULES)


def module_dirs(root: Path = ROOT) -> list[Path]:
    """Every bundled module directory under ``plugins/``."""
    plugins = root / tree_moves(root).current("plugins")
    if not plugins.is_dir():
        blindfold_lint.nothing_to_scan(f"{plugins} does not exist")
    dirs = {p.parent for p in plugins.rglob("plugin.yaml") if not _SKIP_PARTS.intersection(p.relative_to(plugins).parts)}
    dirs |= {p.parent.parent for p in plugins.glob("*/dashboard/manifest.json")}
    return sorted(dirs)


def module_to_core(root: Path = ROOT, modules: list[Path] | None = None) -> list[str]:
    """``["plugins/<module>/<rel>:<line> <target>", ...]`` for every module import of a core internal.
    An in-tree module's full-path import of itself (``plugins.web.exa.provider``) or of another module
    is not a core import, so it is left out."""
    modules = module_dirs(root) if modules is None else modules
    hits = [(d, *hit.split(" ", 1)) for d in modules for hit in private_import_findings(d)]
    return [f"{d.relative_to(root).as_posix()}/{loc} {original_module(target)}" for d, loc, target in hits
            if not _in_module(target, root, modules)]


def _core_files(root: Path, modules: list[Path]):
    seen: set[Path] = set()
    for top in sorted(_hermes_packages()):
        package = root / tree_moves(root).current(top)
        paths = sorted(package.rglob("*.py")) if package.is_dir() else [root / tree_moves(root).current(f"{top}.py")]
        for path in paths:
            rel = path.relative_to(root)
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            if _SKIP_PARTS.intersection(rel.parts[:-1]) or path.name.startswith("test_"):
                continue
            if any(path.is_relative_to(d) for d in modules):
                continue
            yield path, rel
    if not seen:
        blindfold_lint.nothing_to_scan(f"no core file under {root}")


def _absolute(rel: Path, node: ast.ImportFrom) -> str:
    """The dotted module a relative ``from . import x`` in ``rel`` names."""
    package = list(rel.with_suffix("").parts[:-1])
    base = package[: len(package) - (node.level - 1)] if node.level > 1 else package
    return ".".join(base + ([node.module] if node.module else []))


def _targets(rel: Path, node: ast.AST) -> list[list[str]]:
    """Per imported alias, the dotted spellings it could name (``pkg.name`` and ``pkg`` for a from-import)."""
    if isinstance(node, ast.ImportFrom) and node.level:
        module = _absolute(rel, node)
        return [[f"{module}.{alias.name}", module] for alias in node.names]
    return [[f"{m}.{n}", m] if n else [m] for m, n in _imported(node)]


def _in_module(target: str, root: Path, modules: list[Path]) -> bool:
    """Whether the dotted ``target`` (a module, or a name in one) is a file or package inside a module."""
    parts = original_module(target).split(".")
    if parts[0] != "plugins":
        return False
    for end in range(len(parts), 1, -1):
        path = root / tree_moves(root).current("/".join(parts[:end]))
        for candidate in (path, path.with_suffix(".py")):
            if candidate.exists():
                return any(candidate.is_relative_to(d) for d in modules)
    return False


def _module_imports(rel: Path, tree: ast.Module, root: Path, modules: list[Path]) -> set[tuple[str, int, str]]:
    """``(rel, line, module path)`` for every import in one core file that names a specific module."""
    found: set[tuple[str, int, str]] = set()
    skipped = _type_checking_nodes(tree)
    for node in ast.walk(tree):
        if id(node) in skipped:
            continue
        for spellings in _targets(rel, node):
            # Collapse the spellings of one alias to one target; distinct aliases count separately.
            if hits := [t for t in spellings if _in_module(t, root, modules)]:
                found.add((rel.as_posix(), getattr(node, "lineno", 0), min(hits, key=len)))
    return found


def _scan_core(root: Path, modules: list[Path]) -> tuple[list[str], blindfold_lint.Sites]:
    """One read and parse per core file for both core scans: its imports of a specific module and its
    Blindfold Wiring sites (move shims re-export, so only the import scan reads them)."""
    imports: set[tuple[str, int, str]] = set()
    probes = blindfold_lint.Sites()
    for path, rel in _core_files(root, modules):
        if (parsed := blindfold_lint.parse(path)) is None:
            continue
        tree, shim = parsed
        imports |= _module_imports(rel, tree, root, modules)
        if not shim:
            probes.add(tree, original_path(rel.as_posix()))
    return [f"{rel}:{line} {original_module(target)}" for rel, line, target in sorted(imports)], probes


def core_to_module(root: Path = ROOT) -> list[str]:
    """``["<rel>:<line> <module path>", ...]`` for every core import that names a specific module."""
    return _scan_core(root, module_dirs(root))[0]


def blindfold(root: Path = ROOT) -> dict[str, list[str]]:
    """``{rule: ["<rel>:<line> <kind>", ...]}`` for every Blindfold Wiring site in the core files (paths pre-move)."""
    return _scan_core(root, module_dirs(root))[1].result()


def _decide_import_allowed(module: str) -> bool:
    return module.split(".", 1)[0] in DECIDE_STDLIB or module == DECIDE_PACKAGE or module.startswith(f"{DECIDE_PACKAGE}.")


def decide_purity(root: Path = ROOT) -> list[str]:
    """``["<rel>:<line> <import or call>", ...]`` for every site that makes an ``agent/turn/decide``
    module impure (Gate 1): an import outside ``DECIDE_STDLIB`` and the package, or an I/O builtin call."""
    decide = root / tree_moves(root).current(DECIDE)
    if not decide.is_dir():
        blindfold_lint.nothing_to_scan(f"{decide} does not exist")
    found: list[str] = []
    for path in sorted(decide.rglob("*.py")):
        rel = path.relative_to(root)
        if (parsed := blindfold_lint.parse(path)) is None:
            found.append(f"{rel.as_posix()}:0 unparsable")  # fail closed: an unread module is not proven pure
            continue
        tree = parsed[0]
        skipped = _type_checking_nodes(tree)
        for node in ast.walk(tree):
            if id(node) in skipped:
                continue
            if isinstance(node, ast.ImportFrom):
                modules = [_absolute(rel, node) if node.level else node.module or ""]
            elif isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in DECIDE_IO_CALLS:
                modules = [f"{node.func.id}()"]
            else:
                continue
            found += [f"{rel.as_posix()}:{node.lineno} {m}" for m in modules if not _decide_import_allowed(m)]
    return found


def collect(root: Path = ROOT) -> dict[str, list[str]]:
    modules = module_dirs(root)
    imports, probes = _scan_core(root, modules)
    return {"module_to_core": module_to_core(root, modules), "core_to_module": imports, **probes.result()}


def _key(site: str, rule: str) -> str:
    """What a site couples: ``<file> <target>`` (repo-relative path, line dropped). Two branches that add
    the same target from different files add two different keys; a file that has one target twice counts
    2 under one key. Import targets are module paths and follow module moves; probe targets are kept."""
    loc, target = site.split(" ", 1)
    return f"{original_path(loc.rsplit(':', 1)[0])} {original_module(target) if rule in DIRECTIONS else target}"


def tally(found: dict[str, list[str]]) -> dict[str, dict[str, int]]:
    """Per rule, ``{key: count}`` with the keys of ``_key``."""
    return {rule: dict(sorted(Counter(_key(site, rule) for site in sites).items())) for rule, sites in found.items()}


def read_baseline(path: Path = BASELINE) -> dict[str, dict[str, int]]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def regressions(current: dict[str, dict[str, int]], baseline: dict[str, dict[str, int]]) -> list[str]:
    """One line per key whose count rose above the baseline: a swap still fails, and the line names
    the new site."""
    return [f"{rule}: {key} ({n}, baseline {baseline.get(rule, {}).get(key, 0)})" for rule in RULES
            for key, n in current.get(rule, {}).items() if n > baseline.get(rule, {}).get(key, 0)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--list", action="store_true", help="print every violation site")
    parser.add_argument("--check", action="store_true", help="exit 1 when a count rises above the baseline")
    parser.add_argument("--update", action="store_true", help="rewrite the baseline with the current sites")
    args = parser.parse_args(argv)
    found = collect()
    current = tally(found)
    for rule in RULES:
        print(f"{rule}: {len(found[rule])}")
        if args.list:
            print("".join(f"  {site}\n" for site in found[rule]), end="")
    impure = decide_purity()
    print(f"decide_purity: {len(impure)}")
    if args.check and impure:
        print(f"impure {DECIDE} sites (Gate 1: stdlib computation only, no I/O):\n  " + "\n  ".join(impure),
              file=sys.stderr)
        return 1
    if args.update:
        BASELINE.write_text(json.dumps(current, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {BASELINE.relative_to(ROOT)}")
        return 0
    if args.check and (rises := regressions(current, read_baseline())):
        hints = {FIX_HINT if rise.split(":", 1)[0] in DIRECTIONS else blindfold_lint.FIX_HINT for rise in rises}
        print("new boundary sites:\n  " + "\n  ".join(rises) + "\n" + "\n".join(sorted(hints)), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
