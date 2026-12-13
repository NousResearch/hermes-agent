"""Static Python SDK admission. Never import the plugin or the SDK to inspect them."""

from __future__ import annotations

import ast
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from importlib.util import resolve_name
from pathlib import Path
from typing import TYPE_CHECKING

from hermes_cli.plugin_validate_core_override import _is_test_file, _SKIP_DIRS
from hermes_cli.plugin_validate_private_imports import _hermes_packages, is_public_import

if TYPE_CHECKING:
    from hermes_cli.plugin_validate import ValidationReport


_GUIDANCE = "Import the public hermes_sdk API and use public ctx methods instead of Hermes internals."
# Admission policy only: installed plugins still receive these PLG-08 events.
_DEPRECATED_HOOKS = frozenset({
    "kanban_task_claimed", "kanban_task_completed", "kanban_task_blocked",
    "on_kanban_dispatch_tick", "on_kanban_task_updated", "on_kanban_worker_exited",
    "on_kanban_worker_spawned", "on_kanban_worker_stale_claim",
    "on_stream_start", "on_stream_delta", "on_stream_end",
})
DEPRECATED_HOOKS = _DEPRECATED_HOOKS
HOOK_MANIFESTS = frozenset({"HOOK.yaml", "HOOK.yml"})
_VENDOR = frozenset({"vendor", "vendored", "_vendor", "third_party", "third-party"})
_TRANSITIONAL_KINDS = frozenset({
    "platform", "model-provider", "model_provider", "context_engine", "secret_source",
    "web_search", "web", "image_gen", "video_gen", "cron_providers", "computer_use",
})


def runtime_python_file(rel: Path) -> bool:
    return (rel.suffix == ".py" and not _is_test_file(rel)
            and not any(p.startswith(".") or p in _SKIP_DIRS or p in _VENDOR for p in rel.parts[:-1]))


def _aliases(tree: ast.AST) -> dict[str, str]:
    """Resolve conventional aliases for dynamic imports, typing guards and SDK hooks."""
    modules = {"typing", "typing_extensions", "importlib", "builtins", "hermes_sdk"}
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in modules or alias.name == "hermes_sdk.hooks":
                    aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module in modules:
            for alias in node.names:
                aliases[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return aliases


def _assigned_names(nodes: Iterable[ast.AST]) -> set[str]:
    """Names bound by assignment in the given AST nodes (excluding nested function bodies)."""
    bound: set[str] = set()
    stack = list(nodes)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Assign):
            for target in node.targets:
                _collect_target_names(target, bound)
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign, ast.NamedExpr)):
            _collect_target_names(node.target, bound)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_target_names(node.target, bound)
            stack.extend(node.body)
            stack.extend(node.orelse)
            continue
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            continue
        stack.extend(ast.iter_child_nodes(node))
    return bound


def _collect_target_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for item in target.elts:
            _collect_target_names(item, out)
    elif isinstance(target, ast.Starred):
        _collect_target_names(target.value, out)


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
    """Skip ``if TYPE_CHECKING:`` only when genuinely imported from typing and never reassigned."""
    reassigned = _assigned_names(getattr(tree, "body", ()))
    valid_guard_targets = {"typing.TYPE_CHECKING", "typing_extensions.TYPE_CHECKING"}
    skipped: set[ast.AST] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if isinstance(test, ast.Name):
            if test.id in reassigned or aliases.get(test.id) not in valid_guard_targets:
                continue
        elif isinstance(test, ast.Attribute) and isinstance(test.value, ast.Name):
            if test.value.id in reassigned or _name(test, aliases) not in valid_guard_targets:
                continue
        else:
            continue
        skipped.update(child for stmt in node.body for child in ast.walk(stmt))
    return skipped


def _is_context_parameter(param: ast.arg) -> bool:
    ann = param.annotation
    if ann is None:
        return param.arg == "ctx"
    # Include quoted forward references and qualified or optional context types.
    text = _literal(ann) or ast.unparse(ann)
    if re.search(r"\b(?:PluginContext|Services)\b", text):
        return True
    return param.arg == "ctx" and text in {
        "Any", "typing.Any", "typing_extensions.Any", "object", "builtins.object",
    }


def _private_context_accesses(tree: ast.AST, skipped: set[ast.AST]) -> Iterator[tuple[int, str]]:
    """Yield ``(line, target)`` for private attribute access on plugin context objects only."""
    body = getattr(tree, "body", ())
    top_assigned = _assigned_names(body)
    module_statements = set(body)

    def _walk_scope(nodes: Iterable[ast.AST], ctx_names: set[str]) -> Iterator[tuple[int, str]]:
        stack = list(nodes)
        while stack:
            node = stack.pop()
            if node in skipped:
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                params = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
                # Parameters shadow inherited names, including the implicit module-level ctx.
                child_ctx = ctx_names.difference(p.arg for p in params)
                if node in module_statements and node.name == "register" and params:
                    child_ctx.add(params[0].arg)
                child_ctx.update(p.arg for p in params if _is_context_parameter(p))
                child_ctx -= _assigned_names(node.body)
                yield from _walk_scope(node.body, child_ctx)
                continue
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in ctx_names and node.attr.startswith("_"):
                    yield node.lineno, f"{node.value.id}.{node.attr}"
            stack.extend(ast.iter_child_nodes(node))

    root_ctx = set() if "ctx" in top_assigned else {"ctx"}
    yield from _walk_scope(body, root_ctx)


def _hook_arguments(node: ast.Call) -> Iterator[str]:
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"register_hook", "on"}:
        return
    if node.args:
        yield _literal(node.args[0])
    for kw in node.keywords:
        if kw.arg in {"hook_name", "event"}:
            yield _literal(kw.value)


def references(tree: ast.AST, *, runtime_only: bool) -> Iterator[tuple[int, str, str]]:
    """Yield (line, kind, target) for imports, hook references and private context accesses."""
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
            for hook in _hook_arguments(node):
                yield node.lineno, "hook", hook
        elif isinstance(node, ast.Attribute) and _name(node.value, aliases) == "hermes_sdk.hooks":
            yield node.lineno, "hook", node.attr
    for line, target in _private_context_accesses(tree, skipped):
        yield line, "attribute", target


def _package(plugin_dir: Path) -> str:
    # The whole path matters: plugins.platforms.foo is not plugins.web.foo.
    for parent in plugin_dir.parents:
        if parent.name == "plugins":
            return ".".join(plugin_dir.relative_to(parent.parent).parts)
    return f"plugins.{plugin_dir.name}"


def _scan_manifest(plugin_dir: Path, read: Callable[[Path], str], scan: SDKScan) -> None:
    import hermes_yaml

    for name in ("plugin.yaml", "plugin.yml"):
        try:
            manifest = hermes_yaml.safe_load(read(plugin_dir / name))
        except OSError:
            continue
        except Exception:  # health: allow BLE001 -- validate_plugin_dir reports decoding and YAML errors
            return
        if not isinstance(manifest, dict):
            return
        hooks = manifest.get("provides_hooks")
        if isinstance(hooks, list):
            for hook in hooks:
                scan.record_hook(f"{name}:1", hook)
        for key in ("kind", "sdk_provider_role"):
            kind = str(manifest.get(key) or "").strip().lower()
            if kind in _TRANSITIONAL_KINDS:
                scan.transitional_kind = kind
                break
        return


def _resolve_local_import(rel: Path, target: str, all_files: dict[Path, Path]) -> list[Path]:
    """Resolve a relative or local module import to any skipped file inside ``plugin_dir``."""
    candidates: list[Path] = []
    if target.startswith("."):
        dots = len(target) - len(target.lstrip("."))
        tail = target[dots:]
        base_parts = list(rel.parts[:-1])
        if dots > len(base_parts) + 1:
            return []
        parent = Path(*base_parts[: len(base_parts) - (dots - 1)]) if dots > 1 else Path(*base_parts)
        parts = [p for p in tail.split(".") if p]
    else:
        parent = Path()
        parts = [p for p in target.split(".") if p]
    for end in range(len(parts), 0, -1):
        sub = parent.joinpath(*parts[:end])
        for cand in (sub.with_suffix(".py"), sub / "__init__.py"):
            if cand in all_files:
                candidates.append(cand)
    return candidates


@dataclass
class SDKScan:
    uses_sdk: bool = False
    private_sdk: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    transitional_kind: str = ""

    def record_hook(self, loc: str, hook: object) -> None:
        if isinstance(hook, str) and hook in _DEPRECATED_HOOKS:
            self.violations.append(f"{loc} deprecated hook '{hook}' cannot be used by new plugins")

    def _allow_transitional_public(self, target: str) -> bool:
        if not self.transitional_kind or target == "gateway.hooks" or target.startswith("gateway.hooks."):
            return False
        mod, _, attr = target.rpartition(".")
        return is_public_import(target, "") or (bool(mod) and is_public_import(mod, attr))

    def record(
        self, loc: str, kind: str, target: str, package: str, depth: int,
    ) -> None:
        top = target.partition(".")[0]
        if kind == "attribute":
            self.violations.append(f"{loc} private context access: {target}")
        elif kind == "hook":
            self.record_hook(loc, target)
        elif top == "hermes_sdk":
            module, _, name = target.rpartition(".")
            if module in {"hermes_sdk", "hermes_sdk.hooks"}:
                self.record_hook(loc, name)
            if any(part.startswith("_") for part in target.split(".")[1:]):
                self.private_sdk.append(f"{loc} {target}")
            else:
                self.uses_sdk = True
        elif target.startswith("."):
            if len(target) - len(target.lstrip(".")) > depth:
                self.violations.append(f"{loc} import outside the plugin: {target}")
        elif top in _hermes_packages() and target != package and not target.startswith(package + "."):
            if not self._allow_transitional_public(target):
                self.violations.append(f"{loc} Hermes core import: {target}")


def read_python(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def _scan_files(plugin_dir: Path, paths: Iterable[Path] | None, scan: SDKScan) -> dict[Path, Path]:
    python = {}
    for path in plugin_dir.rglob("*") if paths is None else paths:
        if path.suffix != ".py" and path.name not in HOOK_MANIFESTS:
            continue
        if paths is None and not path.is_file():
            continue
        rel = path.relative_to(plugin_dir)
        if path.suffix == ".py":
            python[rel] = path
        elif not any(p.startswith(".") or p in {"tests", "test"} for p in rel.parts[:-1]):
            scan.violations.append(
                f"{rel.as_posix()}:1 legacy HOOK.yaml is retired for new plugins; use @plugin.on(hooks.*) instead"
            )
    return python


def scan_plugin(plugin_dir: Path, *, paths: Iterable[Path] | None = None,
                read: Callable[[Path], str] = read_python) -> SDKScan:
    """Check one plugin as a unit. A git-backed caller can supply paths and a blob reader."""
    package = _package(plugin_dir)
    scan = SDKScan()
    _scan_manifest(plugin_dir, read, scan)
    all_files = _scan_files(plugin_dir, paths, scan)
    queue = [rel for rel in sorted(all_files) if runtime_python_file(rel)]
    root_entrypoints = [rel for rel in queue if len(rel.parts) == 1]
    scanned: set[Path] = set()
    while queue:
        rel = queue.pop(0)
        if rel in scanned:
            continue
        scanned.add(rel)
        path = all_files[rel]
        try:
            tree = ast.parse(read(path))
            for line, kind, target in references(tree, runtime_only=True):
                scan.record(
                    f"{rel.as_posix()}:{line}", kind, target, package, len(rel.parts),
                )
                if kind == "import":
                    for linked in _resolve_local_import(rel, target, all_files):
                        if linked not in scanned:
                            queue.append(linked)
        except (OSError, SyntaxError, ValueError, RecursionError) as exc:
            line = getattr(exc, "lineno", None) or 1
            scan.violations.append(f"{rel.as_posix()}:{line} cannot inspect Python: {exc}")
    if root_entrypoints and not scan.uses_sdk and not scan.transitional_kind:
        scan.violations.insert(0, f"{root_entrypoints[0].as_posix()}:1 no runtime import of hermes_sdk in this Python plugin")
    scan.violations.extend(f"{site} is private" for site in scan.private_sdk)
    return scan


def check_sdk_compliance(report: ValidationReport, plugin_dir: Path, *, require_sdk: bool = False) -> None:
    """Preserve legacy admission by default. Non-Python packages have no SDK obligation."""
    scan = scan_plugin(plugin_dir)
    if require_sdk:
        for issue in scan.violations:
            report.add("Python SDK", False, f"{issue}. {_GUIDANCE}")
        if not scan.violations:
            if scan.transitional_kind:
                detail = f"transitional kind '{scan.transitional_kind}' uses documented public API"
            elif scan.uses_sdk:
                detail = "uses public hermes_sdk"
            else:
                detail = "no Python plugin entrypoint requiring hermes_sdk"
            report.add("Python SDK", True, detail)
    elif scan.violations:
        report.warn("Python SDK: " + "; ".join(scan.violations[:10]) + f". {_GUIDANCE}")
