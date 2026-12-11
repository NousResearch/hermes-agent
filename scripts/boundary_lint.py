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
or to drop the entries a change removed; ``--dead`` lists the dead probes.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "scripts" / "boundary_lint_baseline.json"
DIRECTIONS = ("module_to_core", "core_to_module")
FIX_HINT = ("Import the published plugin API (hermes_cli/data/plugin_api.json) or reach the module through"
            " discovery; if the import is intended, run `python scripts/boundary_lint.py --update` and say why"
            " in the PR.")
_SKIP_PARTS = {"tests", "__pycache__", "node_modules", "dist", ".venv", "venv"}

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

RULES = DIRECTIONS + blindfold_lint.RULES


def _nothing_to_scan(what: str) -> NoReturn:
    print(f"{what}: a scan root that moved would be skipped in silence", file=sys.stderr)
    raise SystemExit(2)


def module_dirs(root: Path = ROOT) -> list[Path]:
    """Every bundled module directory under ``plugins/``."""
    plugins = root / tree_moves(root).current("plugins")
    if not plugins.is_dir():
        _nothing_to_scan(f"{plugins} does not exist")
    dirs = {p.parent for p in plugins.rglob("plugin.yaml") if not _SKIP_PARTS.intersection(p.relative_to(plugins).parts)}
    dirs |= {p.parent.parent for p in plugins.glob("*/dashboard/manifest.json")}
    return sorted(dirs)


def module_to_core(root: Path = ROOT) -> list[str]:
    """``["plugins/<module>/<rel>:<line> <target>", ...]`` for every module import of a core internal.
    An in-tree module's full-path import of itself (``plugins.web.exa.provider``) or of another module
    is not a core import, so it is left out."""
    modules = module_dirs(root)
    hits = [(d, *hit.split(" ", 1)) for d in modules for hit in private_import_findings(d)]
    return [f"{d.relative_to(root).as_posix()}/{loc} {original_module(target)}" for d, loc, target in hits
            if not _in_module(target, root, modules)]


def _core_files(root: Path, modules: list[Path]):
    module_parts = {d.relative_to(root).parts for d in modules}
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
            if any(rel.parts[:end] in module_parts for end in range(1, len(rel.parts))):
                continue
            yield path, rel
    if not seen:
        _nothing_to_scan(f"no core file under {root}")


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


def core_to_module(root: Path = ROOT, parsed: dict[Path, ast.Module | None] | None = None) -> list[str]:
    """``["<rel>:<line> <module path>", ...]`` for every core import that names a specific module."""
    modules = module_dirs(root)
    found: set[tuple[str, int, str]] = set()
    for path, rel in _core_files(root, modules):
        try:
            text = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(text)
        except (OSError, SyntaxError, ValueError):
            if parsed is not None:
                parsed[path] = None
            continue
        if parsed is not None:
            is_shim = blindfold_lint._SHIM_MARKER in "".join(text.splitlines(keepends=True)[:3])
            parsed[path] = None if is_shim else tree
        skipped = _type_checking_nodes(tree)
        for node in ast.walk(tree):
            if id(node) in skipped:
                continue
            for spellings in _targets(rel, node):
                # Collapse the spellings of one alias to one target; distinct aliases count separately.
                if hits := [t for t in spellings if _in_module(t, root, modules)]:
                    found.add((rel.as_posix(), getattr(node, "lineno", 0), min(hits, key=len)))
    return [f"{rel}:{line} {original_module(target)}" for rel, line, target in sorted(found)]


def blindfold(root: Path = ROOT, parsed: dict[Path, ast.Module | None] | None = None) -> dict[str, list[str]]:
    """``{rule: ["<rel>:<line> <target>", ...]}`` for every Blindfold Wiring site in the core files
    (paths pre-move); names and signature helpers are indexed over every shipped file, modules included."""
    modules = module_dirs(root)
    core = ((path, Path(original_path(rel.as_posix()))) for path, rel in _core_files(root, modules))
    shipped = _core_files(root, [])
    catalog = root / tree_moves(root).current(blindfold_lint.PROVIDER_CATALOG)
    return blindfold_lint.blindfold(core, shipped, frozenset(_hermes_packages()), catalog, original_module, parsed)


def collect(root: Path = ROOT) -> dict[str, list[str]]:
    parsed: dict[Path, ast.Module | None] = {}
    return {
        "module_to_core": module_to_core(root),
        "core_to_module": core_to_module(root, parsed),
        **blindfold(root, parsed),
    }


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
    parser.add_argument("--dead", action="store_true", help="print every dead probe (a name nothing defines)")
    args = parser.parse_args(argv)
    found = collect()
    current = tally(found)
    for rule in RULES:
        print(f"{rule}: {len(found[rule])}")
        if args.list or (args.dead and rule == "dead_probe"):
            print("".join(f"  {site}\n" for site in found[rule]), end="")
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
