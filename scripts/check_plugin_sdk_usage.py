"""Check SDK compatibility against a base revision or inspect an external plugin without importing it."""

import argparse
import ast
import json
import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hermes_cli.plugin_validate_sdk import sdk_applicable, sdk_issues
from scripts.ci.check_public_surface import public_methods
from scripts.code_health import gitio

ROOT = Path(__file__).resolve().parents[1]
_PUBLIC = "hermes_cli/data/plugin_api.json"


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


def _published(module: str, tree: str | None) -> set[str]:
    path = (
        "hermes_sdk/__init__.py"
        if module == "hermes_sdk"
        else module.replace(".", "/") + ".py"
    )
    source = gitio.read_file(ROOT, tree, path)
    if source is None:
        raise ValueError(f"Public SDK module missing: {path}")
    body = ast.parse(source, filename=path).body
    for node in body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
    names = set()
    for node in body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(t.id for t in node.targets if isinstance(t, ast.Name))
    return {name for name in names if not name.startswith("_")}


def _packages(names: str) -> set[Path]:
    paths = {Path(name) for name in names.split("\0") if name}
    return {
        p.parent
        for p in paths
        if p.name in {"plugin.yaml", "plugin.yml"}
        and p.with_name("__init__.py") in paths
    }


def check(base: str) -> list[str]:
    errors = []
    prior, current = _modules(base), _modules(None)
    for module in sorted(prior - current):
        errors.append(f"Removed public SDK module: {module}")
    for module in sorted(current):
        names = _published(module, None)
        if module in prior:
            errors.extend(
                f"Removed public SDK name: {module}.{name}"
                for name in sorted(_published(module, base) - names)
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
    for package in sorted(packages - previous):
        errors.extend(f"{package.as_posix()}: {issue}" for issue in sdk_issues(ROOT / package))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--base", help="Merge base or parent revision")
    target.add_argument("--plugin-dir", type=Path, help="Check one native Python plugin")
    args = parser.parse_args()
    if args.plugin_dir is not None:
        if not sdk_applicable(args.plugin_dir):
            parser.error("Expected a plugin directory with __init__.py and plugin.yaml or plugin.yml")
        errors = sdk_issues(args.plugin_dir)
    else:
        errors = check(gitio.resolve_rev(ROOT, args.base))
    for message in errors:
        print(message)
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
