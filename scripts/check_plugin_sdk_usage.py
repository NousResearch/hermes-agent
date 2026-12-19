"""Check SDK compatibility against a base revision or inspect an external plugin without importing it.

Kept 100% stdlib-only (no ``ruamel.yaml`` / ``hermes_yaml`` dependency).
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermes_cli.plugin_sdk.admission import (
    HOOK_MANIFESTS,
    declares_sdk,
    hook_manifest_issues,
    sdk_applicable,
    sdk_exports,
    sdk_issues,
)
from scripts.ci.check_public_surface import public_methods
from scripts.code_health import gitio

ROOT = Path(__file__).resolve().parents[1]
_PUBLIC = "hermes_cli/data/plugin_api.json"
_MANIFESTS = frozenset({"plugin.yaml", "plugin.yml", "plugin.json"})
_SKIP_PARTS = frozenset({"test", "tests", "node_modules", "venv", ".venv", "__pycache__"})
_CATEGORY_ROOTS = frozenset({
    "memory",
    "context_engine",
    "cron_providers",
    "computer_use",
    "platforms",
    "image_gen",
    "video_gen",
    "web",
    "browser",
    "tts",
    "transcription",
    "delegation",
    "secret_sources",
    "terminal_env",
    "model-providers",
    "config_backends",
})
# Keep in sync with hermes_cli/plugin_sdk/admission.py (no runtime import of hermes_sdk).
DEPRECATED_HOOKS = frozenset({
    "kanban_task_claimed",
    "kanban_task_completed",
    "kanban_task_blocked",
    "on_kanban_dispatch_tick",
    "on_kanban_task_updated",
    "on_kanban_worker_exited",
    "on_kanban_worker_spawned",
    "on_kanban_worker_stale_claim",
    "on_stream_start",
    "on_stream_delta",
    "on_stream_end",
})


def _modules(tree: str | None) -> set[str]:
    body = gitio.read_file(ROOT, tree, _PUBLIC)
    if body is None:
        raise ValueError(f"Missing {_PUBLIC} in {tree or 'checkout'}")
    return {
        name
        for group in json.loads(body)["groups"]
        for name in group["entries"]
        if name == "hermes_sdk" or name.startswith("hermes_sdk.")
    }


def _module_source(module: str, tree: str | None) -> tuple[str, str | None]:
    if module == "hermes_sdk":
        path = "hermes_sdk/__init__.py"
        return path, gitio.read_file(ROOT, tree, path)
    base = module.replace(".", "/")
    for path in (f"{base}.py", f"{base}/__init__.py"):
        source = gitio.read_file(ROOT, tree, path)
        if source is not None:
            return path, source
    return f"{base}.py", None


def _published(module: str, tree: str | None) -> set[str]:
    path, source = _module_source(module, tree)
    if source is None:
        raise ValueError(f"Public SDK module missing: {path}")
    return sdk_exports(source, path)


def _string_collection(node: ast.expr) -> set[str]:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in ("frozenset", "set", "tuple", "list")
        and len(node.args) == 1
    ):
        node = node.args[0]
    if isinstance(node, (ast.Set, ast.List, ast.Tuple)):
        return {
            elt.value
            for elt in node.elts
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
        }
    return set()


def _experimental_exports(module: str, tree: str | None) -> set[str]:
    """Read ``_EXPERIMENTAL_EXPORTS`` via AST from a ``hermes_sdk`` module."""
    path, source = _module_source(module, tree)
    if source is None:
        return set()
    try:
        body = ast.parse(source, filename=path).body
    except (SyntaxError, ValueError):
        return set()
    names: set[str] = set()
    for node in body:
        is_assign = isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "_EXPERIMENTAL_EXPORTS" for t in node.targets
        )
        is_ann_assign = (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "_EXPERIMENTAL_EXPORTS"
            and node.value is not None
        )
        if (is_assign or is_ann_assign) and node.value is not None:
            names.update(_string_collection(node.value))
    return names


def _packages(names: str) -> set[Path]:
    """Match native plugins, manifest-less category plugins, and standalone HOOK bundles."""
    paths = {Path(name) for name in names.split("\0") if name}
    dirs: set[Path] = set()
    enclosing: set[Path] = set()
    hook_dirs: set[Path] = set()
    for path in paths:
        if path.parts[0] != "plugins" or len(path.parts) < 3:
            continue
        if any(p.startswith(".") or p in _SKIP_PARTS for p in path.parts[:-1]):
            continue
        if path.name in _MANIFESTS:
            enclosing.add(path.parent)
            if path.name != "plugin.json" and path.with_name("__init__.py") in paths:
                dirs.add(path.parent)
        elif path.name in HOOK_MANIFESTS:
            hook_dirs.add(path.parent)
        elif (
            len(path.parts) == 4
            and path.parts[1] in _CATEGORY_ROOTS
            and not path.parts[2].startswith("_")
            and path.name == "__init__.py"
        ):
            dirs.add(path.parent)
    owned = dirs | enclosing
    return dirs | {d for d in hook_dirs if owned.isdisjoint(d.parents)}


def _base_declares_sdk(base: str, package: Path, root_resolved: Path) -> bool:
    def _read_base(path: Path) -> str:
        rel = (
            path.relative_to(root_resolved)
            if path.is_relative_to(root_resolved)
            else path.relative_to(ROOT)
        )
        text = gitio.read_file(ROOT, base, rel.as_posix())
        if text is None:
            raise FileNotFoundError(rel.as_posix())
        return text

    return declares_sdk(ROOT / package, read=_read_base)


def check(base: str) -> list[str]:
    errors: list[str] = []
    prior, current = _modules(base), _modules(None)
    for module in sorted(prior - current):
        errors.append(f"Removed public SDK module: {module}")
    for module in sorted(current):
        names = _published(module, None)
        if module in prior:
            allowed = (
                DEPRECATED_HOOKS
                | {"kanban"}
                | _experimental_exports(module, base)
                | _experimental_exports(module, None)
            )
            errors.extend(
                f"Removed public SDK name: {module}.{name}"
                for name in sorted(_published(module, base) - names - allowed)
            )
    if "hermes_sdk" in prior:
        path = "hermes_sdk/plugin.py"
        old = public_methods(gitio.read_file(ROOT, base, path) or "")
        live = public_methods(gitio.read_file(ROOT, None, path) or "")
        errors.extend(
            f"Removed SDK method: {method}"
            for method in sorted(old - live)
            if method.startswith("Plugin.") and not method.startswith("Plugin._")
        )
    previous = _packages(
        gitio.git(ROOT, "ls-tree", "-r", "--name-only", "-z", base, "--", "plugins")
    )
    packages = _packages(gitio.git(ROOT, "ls-files", "-z", "--", "plugins"))
    changed_out = gitio.git(ROOT, "diff", "--name-only", "-z", base, "--", "plugins")
    changed_paths = {Path(p) for p in changed_out.split("\0") if p}
    root_resolved = ROOT.resolve()
    for package in sorted(packages):
        pkg_dir = ROOT / package
        if package in previous and not declares_sdk(pkg_dir):
            pkg_changed = any(p == package or package in p.parents for p in changed_paths)
            if not pkg_changed or not _base_declares_sdk(base, package, root_resolved):
                continue
        errors.extend(
            f"{package.as_posix()}: {issue}"
            for issue in sdk_issues(pkg_dir, require_manifest=False)
        )
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--base", help="Merge base or parent revision")
    target.add_argument(
        "--plugin-dir", type=Path, help="Check one native Python plugin"
    )
    args = parser.parse_args()
    if args.plugin_dir is not None:
        if not sdk_applicable(args.plugin_dir) and not hook_manifest_issues(args.plugin_dir):
            parser.error(
                "Expected a plugin directory with __init__.py and plugin.yaml or plugin.yml"
            )
        errors = sdk_issues(args.plugin_dir, require_manifest=False)
    else:
        errors = check(gitio.resolve_rev(ROOT, args.base))
    for message in errors:
        print(message)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
