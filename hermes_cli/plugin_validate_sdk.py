"""Inspect SDK declarations without importing a plugin, including on unsupported hosts."""

import ast
from collections.abc import Iterator
from pathlib import Path

from hermes_cli.plugin_validate_private_imports import private_attribute_findings, private_import_findings


def sdk_applicable(plugin_dir: Path) -> bool:
    """Only native packages with a Python entry point participate in SDK registration."""
    return (plugin_dir / "__init__.py").is_file() and any(
        (plugin_dir / name).is_file() for name in ("plugin.yaml", "plugin.yml")
    )


def _bindings(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    if isinstance(target, ast.Name):
        yield target.id, value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        for item, expr in zip(target.elts, value.elts):
            yield from _bindings(item, expr)


def _relative_module(node: ast.ImportFrom, path: Path, root: Path) -> Path | None:
    if not node.module or not node.level or node.level > len(path.relative_to(root).parts):
        return None
    target = path.parents[node.level - 1].joinpath(*node.module.split("."))
    for source in (target / "__init__.py", target.with_suffix(".py")):
        if source.is_file() and source.resolve().is_relative_to(root):
            return source
    return None


def _exports_plugin(tree: ast.Module, name: str, path: Path, root: Path, seen: set[Path]) -> bool:
    """Recognize a Plugin() binding or a relative re-export, not a token import in a helper."""
    constructors = set()
    declarations = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            constructors.update(f"{a.asname or a.name}.Plugin" for a in node.names if a.name == "hermes_sdk")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                if not node.level and node.module == "hermes_sdk" and alias.name == "Plugin":
                    constructors.add(local)
                elif node.level and local == name:
                    source = _relative_module(node, path, root)
                    if source and source not in seen:
                        child = ast.parse(source.read_text(encoding="utf-8-sig"))
                        if _exports_plugin(child, alias.name, source, root, seen | {source}):
                            declarations.add(local)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            for target in node.targets if isinstance(node, ast.Assign) else [node.target]:
                for local, value in _bindings(target, node.value):
                    if (isinstance(value, ast.Name) and value.id in declarations) or (
                        isinstance(value, ast.Call) and ast.unparse(value.func) in constructors
                    ):
                        declarations.add(local)
                    else:
                        declarations.discard(local)
    return name in declarations


def _legacy_register(tree: ast.Module) -> int | None:
    # The host allows an SDK callback named register. Leave ownership of decorated or
    # explicitly passed callbacks to the capability probe.
    if any(isinstance(n, ast.Name) and n.id == "register" and isinstance(n.ctx, ast.Load) for n in ast.walk(tree)):
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "register" and not node.decorator_list:
                return node.lineno
        elif isinstance(node, ast.ImportFrom):
            if any((alias.asname or alias.name) == "register" for alias in node.names):
                return node.lineno
        elif isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "register" for t in node.targets):
            return node.lineno
    return None


def sdk_issues(plugin_dir: Path) -> list[str]:
    """Return source findings. The capability probe checks the actual object and manifest."""
    if not sdk_applicable(plugin_dir):
        return []
    issues = []
    root = plugin_dir.resolve()
    path = root / "__init__.py"
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"))
        if not _exports_plugin(tree, "plugin", path, root, {path}):
            issues.append("__init__.py:1 export plugin = hermes_sdk.Plugin() instead of legacy register(ctx)")
        elif line := _legacy_register(tree):
            issues.append(f"__init__.py:{line} legacy register(ctx) overrides the hermes_sdk declaration")
        issues.extend(f"private Hermes import: {site}" for site in private_import_findings(root))
        issues.extend(f"private Hermes attribute: {site}" for site in private_attribute_findings(root))
    except (OSError, SyntaxError, ValueError, RecursionError) as exc:
        issues.append(f"cannot inspect Python SDK declaration: {exc}")
    return issues