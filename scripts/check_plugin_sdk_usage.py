#!/usr/bin/env python3
"""Keep hermes_sdk stdlib-only and require the SDK in new bundled Python plugins.

Without arguments, judge the working tree against the checked-in legacy list. With
--base, only plugins already present at that revision can be grandfathered, even
if the change edits the baseline. Use --plugin-dir to check an external plugin.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections.abc import Callable, Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.code_health import gitio

_BASELINE = Path("scripts/plugin_sdk_baseline.json")
_MANIFESTS = {"plugin.yaml", "plugin.yml", "plugin.json"}


def _paths(root: Path, tree: str | None) -> list[Path]:
    """Repo-relative paths in the selected git tree or on disk (including untracked files)."""
    if tree:
        names = gitio.git(root, "ls-tree", "-r", "--name-only", "-z", tree, "--",
                          "plugins", "hermes_sdk", _BASELINE.as_posix())
        return [Path(name) for name in names.split("\0") if name]
    paths = [p.relative_to(root) for name in ("plugins", "hermes_sdk")
             for p in (root / name).rglob("*") if p.is_file()]
    if (root / _BASELINE).is_file():
        paths.append(_BASELINE)
    return paths


def _plugins(paths: Iterable[Path]) -> set[Path]:
    """Match native, portable, dashboard, and manifest-less category plugins, not discovery packages."""
    from hermes_cli.plugin_validate_sdk import HOOK_MANIFESTS

    dirs = set()
    hook_dirs = set()
    category_roots = {
        "memory", "context_engine", "cron_providers", "computer_use",
        "platforms", "image_gen", "video_gen", "web", "browser",
        "tts", "transcription", "delegation", "secret_sources",
        "terminal_env", "model-providers", "config_backends",
    }
    for path in paths:
        if path.parts[0] != "plugins" or len(path.parts) < 3:
            continue
        if any(p.startswith(".") or p in {"test", "tests", "node_modules", "venv"} for p in path.parts[:-1]):
            continue
        if path.name in HOOK_MANIFESTS:
            hook_dirs.add(path.parent)
        elif path.name in _MANIFESTS:
            dirs.add(path.parent)
        elif path.match("plugins/*/dashboard/manifest.json"):
            dirs.add(path.parent.parent)
        elif (
            len(path.parts) == 4
            and path.parts[1] in category_roots
            and not path.parts[2].startswith("_")
            and path.name == "__init__.py"
        ):
            dirs.add(path.parent)
    # Nested HOOK files belong to the enclosing plugin, including grandfathered ones.
    return dirs | {d for d in hook_dirs if dirs.isdisjoint(d.parents)}


def _purity(path: Path, read: Callable[[Path], str]) -> list[str]:
    from hermes_cli.plugin_validate_sdk import references

    issues = []
    try:
        tree = ast.parse(read(path))
        for line, kind, target in references(tree, runtime_only=False):
            if kind != "import":
                continue
            top = target.partition(".")[0]
            if top in sys.stdlib_module_names or top == "hermes_sdk":
                continue
            if target.startswith(".") and len(target) - len(target.lstrip(".")) < len(path.parts):
                continue
            issues.append(f"{path.as_posix()}:{line} {target}: hermes_sdk may only import itself and the stdlib")
    except (OSError, SyntaxError, ValueError, RecursionError) as exc:
        issues.append(f"{path.as_posix()}:{getattr(exc, 'lineno', None) or 1} cannot inspect Python: {exc}")
    return issues


def _check_tree(root: Path, base: str | None, head: str | None) -> list[str]:
    def read(path: Path) -> str:
        if not head:
            return (root / path).read_text(encoding="utf-8-sig")
        text = gitio.read_file(root, head, path.as_posix())
        if text is None:
            raise OSError(f"cannot read {head}:{path}")
        return text

    paths = _paths(root, head)
    legacy = {Path(name) for name in json.loads(read(_BASELINE))} if _BASELINE in paths else set()
    if base:
        legacy.intersection_update(_plugins(_paths(root, base)))
    issues = []
    python = sorted(p for p in paths if p.suffix == ".py")
    for path in python:
        if path.parts[0] == "hermes_sdk":
            issues.extend(_purity(path, read))
    for plugin in sorted(_plugins(paths) - legacy):
        from hermes_cli.plugin_validate_sdk import scan_plugin

        files = [p for p in paths if p.is_relative_to(plugin)]
        scan = scan_plugin(plugin, paths=files, read=read)
        issues.extend(f"{plugin.as_posix()}/{issue}" for issue in scan.violations)
    return issues


def main(argv: list[str] | None = None, *, root: Path = ROOT) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plugin-dir", type=Path, help="strictly check this plugin outside the baseline")
    mode.add_argument("--update-baseline", action="store_true", help="record current bundled plugin paths")
    mode.add_argument("--base", help="only allow legacy exceptions already present at this revision")
    parser.add_argument("--head", help="check this git revision instead of the working tree")
    args = parser.parse_args(argv)
    if args.head and (args.update_baseline or args.plugin_dir):
        parser.error("--head requires a repository check")
    try:
        if args.update_baseline:
            dirs = sorted(p.as_posix() for p in _plugins(_paths(root, None)))
            (root / _BASELINE).write_text(json.dumps(dirs, indent=2) + "\n", encoding="utf-8")
            print(f"Recorded {len(dirs)} legacy plugin paths in {_BASELINE}")
            return 0
        if args.plugin_dir:
            from hermes_cli.plugin_validate_sdk import scan_plugin

            if not args.plugin_dir.is_dir():
                parser.error(f"not a plugin directory: {args.plugin_dir}")
            issues = scan_plugin(args.plugin_dir.resolve()).violations
        else:
            issues = _check_tree(root, args.base, args.head)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"plugin-sdk: {exc}", file=sys.stderr)
        return 2
    if issues:
        print("\n".join(issues), file=sys.stderr)
        print("Use public hermes_sdk imports and public ctx methods for Python plugins.", file=sys.stderr)
        return 1
    print("plugin-sdk: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
