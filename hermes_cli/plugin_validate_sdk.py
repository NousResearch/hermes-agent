"""Static Python SDK admission. Never import the plugin or the SDK to inspect them."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from importlib.util import resolve_name
from pathlib import Path
from typing import TYPE_CHECKING

from hermes_cli.plugin_validate_core_override import _is_test_file, _SKIP_DIRS
from hermes_cli.plugin_validate_private_imports import _hermes_packages

if TYPE_CHECKING:
    from hermes_cli.plugin_validate import ValidationReport


_VENDOR = {"vendor", "vendored", "_vendor", "_vendored", "third_party", "third-party"}
_GUIDANCE = "Import the public hermes_sdk API and use public ctx methods instead of Hermes internals."


def runtime_python_file(rel: Path) -> bool:
    return (rel.suffix == ".py" and not _is_test_file(rel)
            and not any(p.startswith(".") or p in _SKIP_DIRS or p in _VENDOR for p in rel.parts[:-1]))


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Resolve conventional aliases for literal dynamic imports and typing guards."""
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname and alias.name in {"typing", "importlib", "builtins"}:
                    aliases[alias.asname] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module in {"typing", "importlib", "builtins"}:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _name(expr: ast.expr, aliases: dict[str, str]) -> str:
    if isinstance(expr, ast.Name):
        return aliases.get(expr.id, expr.id)
    if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name):
        return f"{aliases.get(expr.value.id, expr.value.id)}.{expr.attr}"
    return ""


def _argument(node: ast.Call, index: int, name: str) -> ast.expr | None:
    if len(node.args) > index:
        return node.args[index]
    return next((kw.value for kw in node.keywords if kw.arg == name), None)


def _literal(arg: ast.expr | None) -> str:
    return arg.value if isinstance(arg, ast.Constant) and isinstance(arg.value, str) else ""


def _dynamic(node: ast.Call, aliases: dict[str, str]) -> list[str]:
    func = _name(node.func, aliases)
    if func not in {"importlib.import_module", "import_module", "__import__", "builtins.__import__"}:
        return []
    module = _literal(_argument(node, 0, "name"))
    if not module:
        return []
    if func.endswith("__import__"):
        names = _argument(node, 3, "fromlist")
        if isinstance(names, (ast.Tuple, ast.List)):
            return [f"{module}.{name}" for item in names.elts if (name := _literal(item))] or [module]
    elif module.startswith(".") and (package := _literal(_argument(node, 1, "package"))):
        try:
            return [resolve_name(module, package)]
        except ImportError:
            return [module]  # invalid relative level, diagnosed by the package boundary check
    return [module]


def _type_only(tree: ast.AST, aliases: dict[str, str]) -> set[ast.AST]:
    skipped = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.If) and _name(node.test, aliases) in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
            skipped.update(child for stmt in node.body for child in ast.walk(stmt))
    return skipped


def references(tree: ast.AST, *, runtime_only: bool) -> Iterator[tuple[int, str, str]]:
    """Yield (line, kind, target) for each imported name and private ctx access."""
    aliases = _aliases(tree)
    skipped = _type_only(tree, aliases) if runtime_only else set()
    for node in ast.walk(tree):
        if node in skipped:
            continue
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.lineno, "import", alias.name
        elif isinstance(node, ast.ImportFrom):
            prefix = "." * node.level + (f"{node.module}." if node.module else "")
            for alias in node.names:
                yield alias.lineno, "import", prefix + alias.name
        elif isinstance(node, ast.Call):
            for target in _dynamic(node, aliases):
                yield node.lineno, "import", target
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            if node.value.id == "ctx" and node.attr.startswith("_"):
                yield node.lineno, "attribute", f"ctx.{node.attr}"


def _package(plugin_dir: Path) -> str:
    # The whole path matters: plugins.platforms.foo is not plugins.web.foo.
    for parent in plugin_dir.parents:
        if parent.name == "plugins":
            return ".".join(plugin_dir.relative_to(parent.parent).parts)
    return f"plugins.{plugin_dir.name}"


@dataclass
class SDKScan:
    uses_sdk: bool = False
    private_sdk: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def record(self, loc: str, kind: str, target: str, package: str, depth: int) -> None:
        top = target.partition(".")[0]
        if kind == "attribute":
            self.violations.append(f"{loc} private context access: {target}")
        elif top == "hermes_sdk":
            if any(part.startswith("_") for part in target.split(".")[1:]):
                self.private_sdk.append(f"{loc} {target}")
            else:
                self.uses_sdk = True
        elif target.startswith("."):
            if len(target) - len(target.lstrip(".")) > depth:
                self.violations.append(f"{loc} import outside the plugin: {target}")
        elif top in _hermes_packages() and target != package and not target.startswith(package + "."):
            self.violations.append(f"{loc} Hermes core import: {target}")


def read_python(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def scan_plugin(plugin_dir: Path, *, paths: Iterable[Path] | None = None,
                read: Callable[[Path], str] = read_python) -> SDKScan:
    """Check one plugin as a unit. A git-backed caller can supply paths and a blob reader."""
    package = _package(plugin_dir)
    scan = SDKScan()
    first = ""
    for path in sorted(plugin_dir.rglob("*.py") if paths is None else paths):
        rel = path.relative_to(plugin_dir)
        if not runtime_python_file(rel):
            continue
        first = first or rel.as_posix()
        try:
            tree = ast.parse(read(path))
            for line, kind, target in references(tree, runtime_only=True):
                scan.record(f"{rel.as_posix()}:{line}", kind, target, package, len(rel.parts))
        except (OSError, SyntaxError, ValueError, RecursionError) as exc:
            line = getattr(exc, "lineno", None) or 1
            scan.violations.append(f"{rel.as_posix()}:{line} cannot inspect Python: {exc}")
    if first and not scan.uses_sdk:
        scan.violations.insert(0, f"{first}:1 no runtime import of hermes_sdk in this Python plugin")
    scan.violations.extend(f"{site} is private" for site in scan.private_sdk)
    return scan


def check_sdk_compliance(report: ValidationReport, plugin_dir: Path, *, require_sdk: bool = False) -> None:
    """Preserve legacy admission by default. Non-Python packages have no SDK obligation."""
    scan = scan_plugin(plugin_dir)
    if require_sdk:
        for issue in scan.violations:
            report.add("Python SDK", False, f"{issue}. {_GUIDANCE}")
        if scan.uses_sdk and not scan.violations:
            report.add("Python SDK", True, "uses public hermes_sdk")
    elif scan.violations:
        report.warn("Python SDK: " + "; ".join(scan.violations[:10]) + f". {_GUIDANCE}")
