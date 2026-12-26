"""Inspect SDK declarations without importing a plugin, including on unsupported hosts."""

import ast
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from hermes_cli._startup_fast import project_root_str
from hermes_cli.plugin_validate_core_override import _python_files
from hermes_cli.plugin_validate_private_imports import (
    _hermes_packages, _is_hermes_import, _local_modules, _public_api, private_attributes)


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


def _module_statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    """Statements that bind module names, including those nested in if, try, with and loops."""
    for node in body:
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for field in ("body", "orelse", "finalbody"):
                yield from _module_statements(getattr(node, field, []))
            for branch in (*getattr(node, "handlers", ()), *getattr(node, "cases", ())):
                yield from _module_statements(branch.body)


def _legacy_register(tree: ast.Module) -> int | None:
    # The host allows an SDK callback named register. Leave ownership of decorated or
    # explicitly passed callbacks to the capability probe.
    if any(isinstance(n, ast.Name) and n.id == "register" and isinstance(n.ctx, ast.Load) for n in ast.walk(tree)):
        return None
    for node in _module_statements(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "register" and not node.decorator_list:
                return node.lineno
        elif isinstance(node, ast.ImportFrom):
            if any((alias.asname or alias.name) == "register" for alias in node.names):
                return node.lineno
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(isinstance(n, ast.Name) and n.id == "register" for t in targets for n in ast.walk(t)):
                return node.lineno
    return None


def sdk_exports(source: str, path: str) -> set[str]:
    """Read the same symbol contract for package admission and release compatibility."""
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


@lru_cache(maxsize=1)
def _sdk_surface() -> dict[str, set[str]]:
    root = Path(project_root_str())
    modules = {m for m in _public_api() if m == "hermes_sdk" or m.startswith("hermes_sdk.")}
    surface = {}
    for module in modules:
        path = root.joinpath(*module.split("."))
        source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        surface[module] = sdk_exports(source.read_text(encoding="utf-8-sig"), str(source))
    for module in modules - {"hermes_sdk"}:
        parent, _, name = module.rpartition(".")
        surface[parent].add(name)
    return surface


def _module_name(arg: ast.expr, constants: dict[str, str]) -> str:
    if isinstance(arg, ast.Name):
        return constants.get(arg.id, "")
    if isinstance(arg, ast.JoinedStr) and arg.values:
        head = arg.values[0]
        if isinstance(head, ast.Constant) and "." in str(head.value):
            return f"{head.value}{{…}}"
    return arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else ""


def _imports(tree: ast.Module, rel: Path) -> Iterator[tuple[int, str, str]]:
    constants = {
        target.id: node.value.value
        for node in tree.body if isinstance(node, ast.Assign)
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)
        for target in node.targets if isinstance(target, ast.Name)
    }
    loaders = {"__import__", "import_module", "importlib.import_module"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "importlib" and alias.asname:
                    loaders.add(f"{alias.asname}.import_module")
                yield node.lineno, alias.name, ""
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parents = rel.parts[:-node.level]
                base = ".".join((*parents, module)).strip(".")
                for alias in node.names:
                    yield node.lineno, "." + base, alias.name
                continue
            for alias in node.names:
                if module == "importlib" and alias.name == "import_module":
                    loaders.add(alias.asname or alias.name)
                yield node.lineno, module, alias.name
    for call in ast.walk(tree):
        if not isinstance(call, ast.Call) or not isinstance(call.func, (ast.Name, ast.Attribute)):
            continue
        if ast.unparse(call.func) not in loaders:
            continue
        args = call.args[:1] or [kw.value for kw in call.keywords if kw.arg == "name"]
        for arg in args:
            if module := _module_name(arg, constants):
                yield call.lineno, module, ""


def _sdk_dependencies(root: Path) -> Iterator[str]:
    surface = _sdk_surface()
    core = _hermes_packages() | {"hermes_plugins", "hermes_sdk"}
    dashboard = Path("dashboard/plugin_api.py")
    files: dict[Path, ast.Module] = {}
    for path, rel in _python_files(root):
        if any(part.startswith(".") for part in rel.parts[:-1]):
            continue
        files[rel] = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(rel))
    # The plugin's own modules are not Hermes core imports just because a core package shares
    # their top-level name: `from tools import helper` beside a plugin-local tools.py is local.
    # Same subtraction the private-import check applies through `_is_hermes_import`.
    local = _local_modules(rel for rel in files)
    violations: set[tuple[Path, int, str]] = set()
    standalone = True
    for rel, tree in files.items():
        for line, module, name in _imports(tree, rel):
            target = f"{module}.{name}" if name else module
            if rel != dashboard and "dashboard.plugin_api" in (module.lstrip("."), target.lstrip(".")):
                standalone = False
            if not _is_hermes_import(module, name, core, local):
                continue
            if module not in surface or (name and name != "*" and name not in surface[module]):
                violations.add((rel, line, target))
    # The dashboard host loads this entry point separately. Shared helpers stay SDK-only.
    if standalone:
        files.pop(dashboard, None)
    for rel, line, target in sorted(violations):
        if rel in files:
            yield f"{rel.as_posix()}:{line} {target}: only public hermes_sdk imports are allowed"
    for site in private_attributes(list(files.items())):
        yield f"private Hermes attribute: {site}"


def declares_sdk(plugin_dir: Path) -> bool:
    """Recognize packages already on the SDK without opting legacy entries into migration."""
    root = plugin_dir.resolve()
    path = root / "__init__.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    return _legacy_register(tree) is None and _exports_plugin(tree, "plugin", path, root, {path})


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
        issues.extend(_sdk_dependencies(root))
    except (OSError, SyntaxError, ValueError, RecursionError) as exc:
        issues.append(f"cannot inspect Python SDK declaration: {exc}")
    return issues