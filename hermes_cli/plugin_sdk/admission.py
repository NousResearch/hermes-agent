"""Inspect SDK declarations without importing a plugin, including on unsupported hosts.

Kept 100% stdlib-only at import time (and when ``hermes_yaml`` is unavailable at runtime)
so ``scripts/check_plugin_sdk_usage.py`` runs in minimal CI environments without extras.
"""

from __future__ import annotations

import ast
import json
import re
import tomllib
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from functools import lru_cache
from importlib.util import resolve_name
from pathlib import Path

from hermes_cli._startup_fast import project_root_str
from hermes_cli.plugin_validate_core_override import _SKIP_DIRS, _is_test_file
from hermes_cli.plugin_validate_private_imports import (
    _hermes_packages,
    _is_hermes_import,
    _public_api,
    is_public_import,
)

# Admission policy only: existing installed plugins still receive these PLG-08 events.
# Keep in sync with scripts/check_plugin_sdk_usage.py (no runtime import of hermes_sdk).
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
HOOK_MANIFESTS = frozenset({"HOOK.yaml", "HOOK.yml"})

_MANIFEST_FILES = ("plugin.yaml", "plugin.yml")
_MANIFEST_LIST_KEYS = frozenset({
    "provides_hooks",
    "hooks",
    "python_dependencies",
    "pip_dependencies",
    "provides_model_providers",
})
_VENDOR_DIRS = frozenset({"vendor", "vendored", "_vendor", "third_party", "third-party"})
_ALWAYS_SKIP_DIRS = frozenset({".git", "__pycache__"})
_BANNED_IMPORT_PREFIXES = ("gateway.hooks", "hermes_cli.plugin_sdk")
_FORBIDDEN_PACKAGES = frozenset({"nous-hermes-plugin-sdk"})
_DEPRECATED_STREAM_ATTRS = frozenset({"start", "started", "delta", "end", "ended"})
_CONTEXT_NAMES = frozenset({"ctx"})
_GENERIC_ANNOTATIONS = frozenset({
    "Any",
    "typing.Any",
    "typing_extensions.Any",
    "object",
    "builtins.object",
})
_CONTEXT_TYPE_RE = re.compile(
    r"\b(?:PluginContext|Services|ModelServices|SetupContext|HookContext|ToolCall|"
    r"CommandContext|CliContext|MiddlewareContext|RpcContext|SettingsService|"
    r"SecretsService|StateService|LlmService|RedactionService|PolicyService|"
    r"OAuthService|SessionService|PluginState)\b"
)
_PLUGIN_TYPE_RE = re.compile(r"\bPlugin\b")
_SDK_CONTEXT_DECORATORS = frozenset({
    "setup",
    "on",
    "middleware",
    "command",
    "cli_command",
    "rpc",
})
_KEY_LINE_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)\s*:(.*)$")
_LIST_ITEM_RE = re.compile(r"^\s*-\s+(.*)$")
_PEP508_SPLIT_RE = re.compile(r"[\s\[<>=!~;@]")
_PEP503_NORM_RE = re.compile(r"[-_.]+")
_DASHBOARD_ENTRY = Path("dashboard/plugin_api.py")
_COMPOUND_ATTRS = ("body", "orelse", "finalbody")


@dataclass(frozen=True)
class _ManifestInfo:
    filename: str
    hooks: tuple[str, ...] = ()
    dependencies: tuple[str, ...] = ()
    companions: tuple[str, ...] = ()
    error: str = ""


@dataclass
class _ScopeEnv:
    ctx_names: set[str]
    plugin_names: set[str]
    plugin_ctors: set[str]
    sdk_modules: dict[str, str]
    hook_namespaces: dict[str, str]
    constants: dict[str, str]
    in_class: bool = False

    def copy(self, *, in_class: bool | None = None) -> _ScopeEnv:
        return _ScopeEnv(
            ctx_names=set(self.ctx_names),
            plugin_names=set(self.plugin_names),
            plugin_ctors=self.plugin_ctors,
            sdk_modules=dict(self.sdk_modules),
            hook_namespaces=dict(self.hook_namespaces),
            constants=self.constants,
            in_class=self.in_class if in_class is None else in_class,
        )


def _strip_yaml_comment(value: str) -> str:
    quote = ""
    escaped = False
    for idx, ch in enumerate(value):
        if escaped:
            escaped = False
            continue
        if quote == '"' and ch == "\\":
            escaped = True
        elif quote:
            if ch == quote:
                quote = ""
        elif ch in ("'", '"'):
            quote = ch
        elif ch == "#" and (idx == 0 or value[idx - 1].isspace()):
            return value[:idx].rstrip()
    return value.rstrip()


def _unquote_yaml_scalar(value: str) -> str:
    item = value.strip()
    if len(item) >= 2 and item[0] == item[-1] and item[0] in ("'", '"'):
        return item[1:-1]
    if not item or item in ("null", "~") or item[0] in ("{", "["):
        return ""
    return item


def _split_flow_items(inner: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    quote = ""
    depth = 0
    for ch in inner:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = ""
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in ("{", "["):
            depth += 1
            buf.append(ch)
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            item = _unquote_yaml_scalar("".join(buf))
            if item:
                parts.append(item)
            buf.clear()
        else:
            buf.append(ch)
    item = _unquote_yaml_scalar("".join(buf))
    if item:
        parts.append(item)
    return parts


def _parse_yaml_flow_mapping(stripped: str) -> dict[str, object]:
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    data: dict[str, object] = {}
    for key in _MANIFEST_LIST_KEYS:
        match = re.search(rf'(?:^|[{{\s,])["\']?{key}["\']?\s*:\s*\[([^\]]*)\]', stripped)
        if match:
            data[key] = _split_flow_items(match.group(1))
    return data


def _is_zero_indent_list_item(cleaned: str) -> bool:
    return cleaned.startswith("-") and (len(cleaned) == 1 or cleaned[1].isspace())


def _is_private_attr(attr: str) -> bool:
    return attr.startswith("_") and not (
        len(attr) > 4 and attr.startswith("__") and attr.endswith("__")
    )


def _hook_namespace_alias(value: ast.expr, env: _ScopeEnv) -> str | None:
    if isinstance(value, ast.Name):
        return env.hook_namespaces.get(value.id)
    if (
        isinstance(value, ast.Attribute)
        and value.attr in ("kanban", "stream")
        and isinstance(value.value, ast.Name)
        and env.sdk_modules.get(value.value.id) in ("hermes_sdk", "hermes_sdk.hooks")
    ):
        return value.attr
    return None


def _parse_yaml_lists_stdlib(text: str) -> dict[str, object]:
    stripped = text.strip()
    if not stripped:
        return {}
    if stripped.startswith("{"):
        return _parse_yaml_flow_mapping(stripped)
    data: dict[str, list[str]] = {}
    active_key: str | None = None
    flow_key: str | None = None
    flow_buf: list[str] = []
    for raw_line in text.splitlines():
        if flow_key is not None:
            chunk = _strip_yaml_comment(raw_line)
            if "]" in chunk:
                flow_buf.append(chunk.split("]", 1)[0])
                data[flow_key] = _split_flow_items(" ".join(flow_buf))
                flow_key, flow_buf = None, []
            else:
                flow_buf.append(chunk)
            continue
        cleaned = _strip_yaml_comment(raw_line)
        if not cleaned.strip():
            continue
        if not raw_line[0].isspace() and not _is_zero_indent_list_item(cleaned):
            key_match = _KEY_LINE_RE.match(cleaned)
            active_key = None
            if not key_match or key_match.group(1) not in _MANIFEST_LIST_KEYS:
                continue
            key, rest = key_match.group(1), key_match.group(2).strip()
            if rest.startswith("["):
                if rest.endswith("]"):
                    data[key] = _split_flow_items(rest[1:-1])
                else:
                    flow_key, flow_buf = key, [rest[1:]]
            elif not rest:
                active_key = key
                data[key] = []
        elif active_key is not None:
            item_match = _LIST_ITEM_RE.match(cleaned)
            if item_match:
                item = _unquote_yaml_scalar(item_match.group(1))
                if item:
                    data[active_key].append(item)
    return dict(data)


def _load_yaml_mapping(text: str) -> dict[str, object]:
    try:
        import hermes_yaml
    except ImportError:
        return _parse_yaml_lists_stdlib(text)
    try:
        parsed = hermes_yaml.safe_load(text)
    except (hermes_yaml.YAMLError, ValueError) as exc:
        raise ValueError(str(exc)) from exc
    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ValueError("manifest must be a YAML mapping")
    return parsed


def _string_items(mapping: dict[str, object], *keys: str) -> tuple[str, ...]:
    items: list[str] = []
    for key in keys:
        raw = mapping.get(key)
        if isinstance(raw, list):
            items.extend(entry for entry in raw if isinstance(entry, str) and entry.strip())
    return tuple(items)


def _read_manifest(root: Path) -> _ManifestInfo | None:
    for name in _MANIFEST_FILES:
        path = root / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8-sig")
            mapping = _load_yaml_mapping(text)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            return _ManifestInfo(name, error=f"cannot parse manifest: {exc}")
        return _ManifestInfo(
            filename=name,
            hooks=_string_items(mapping, "provides_hooks", "hooks"),
            dependencies=_string_items(mapping, "python_dependencies", "pip_dependencies"),
            companions=_string_items(mapping, "provides_model_providers"),
        )
    return None


def _normalized_package_name(spec: str) -> str:
    head = _PEP508_SPLIT_RE.split(spec.strip(), maxsplit=1)[0]
    return _PEP503_NORM_RE.sub("-", head).lower()


def _pyproject_dependencies(root: Path) -> list[str]:
    pyproject = root / "pyproject.toml"
    if not pyproject.is_file():
        return []
    try:
        doc = tomllib.loads(pyproject.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeDecodeError, ValueError):
        return []
    project = doc.get("project")
    if not isinstance(project, dict):
        return []
    specs: list[str] = []
    raw_deps = project.get("dependencies")
    if isinstance(raw_deps, list):
        specs.extend(s for s in raw_deps if isinstance(s, str))
    optional = project.get("optional-dependencies")
    if isinstance(optional, dict):
        for group in optional.values():
            if isinstance(group, list):
                specs.extend(s for s in group if isinstance(s, str))
    return specs


def _companion_dirs(root: Path, info: _ManifestInfo | None) -> list[str]:
    if info is None:
        return []
    names: list[str] = []
    for raw in info.companions:
        name = raw.strip()
        if (
            not name
            or name.startswith((".", "_"))
            or "/" in name
            or "\\" in name
            or Path(name).drive
            or name in names
        ):
            continue
        folder = root / name
        if folder.is_symlink() or not (folder / "__init__.py").is_file():
            continue
        try:
            if not folder.resolve().is_relative_to(root):
                continue
        except OSError:
            continue
        names.append(name)
    return names


def hook_manifest_issues(plugin_dir: Path, *, skip_dirs: frozenset[str] = frozenset()) -> list[str]:
    """Return violations for any legacy ``HOOK.yaml`` / ``HOOK.yml`` outside hidden/test dirs."""
    root = plugin_dir.resolve()
    issues: list[str] = []
    try:
        entries = sorted(root.rglob("*"))
    except OSError:
        return issues
    for path in entries:
        if path.name not in HOOK_MANIFESTS or not path.is_file():
            continue
        rel = path.relative_to(root)
        parents = rel.parts[:-1]
        if parents and parents[0] in skip_dirs:
            continue
        if any(p.startswith(".") or p in _SKIP_DIRS or p in _ALWAYS_SKIP_DIRS for p in parents):
            continue
        issues.append(
            f"{rel.as_posix()}:1 legacy HOOK.yaml is retired for new plugins; "
            "use @plugin.on(...) instead"
        )
    return issues


def _manifest_issues(root: Path, info: _ManifestInfo | None) -> list[str]:
    issues: list[str] = []
    if info is not None:
        if info.error:
            issues.append(f"{info.filename}:1 {info.error}")
        for hook in info.hooks:
            if hook in DEPRECATED_HOOKS:
                issues.append(
                    f"{info.filename}:1 deprecated hook '{hook}' cannot be used by new plugins"
                )
        for spec in info.dependencies:
            if _normalized_package_name(spec) in _FORBIDDEN_PACKAGES:
                issues.append(
                    f"{info.filename}:1 forbidden dependency '{spec}': "
                    "Hermes owns the plugin SDK runtime"
                )
    for spec in _pyproject_dependencies(root):
        if _normalized_package_name(spec) in _FORBIDDEN_PACKAGES:
            issues.append(
                f"pyproject.toml:1 forbidden dependency '{spec}': "
                "Hermes owns the plugin SDK runtime"
            )
    return issues


def manifest_and_hook_issues(plugin_dir: Path) -> list[str]:
    """Check manifest metadata and legacy ``HOOK.yaml`` files even without ``__init__.py``."""
    root = plugin_dir.resolve()
    info = _read_manifest(root)
    return [*_manifest_issues(root, info), *hook_manifest_issues(root)]


def sdk_applicable(plugin_dir: Path) -> bool:
    """Native packages with a Python entry point, companion model provider, or HOOK manifest."""
    if not any((plugin_dir / name).is_file() for name in _MANIFEST_FILES):
        return False
    if (plugin_dir / "__init__.py").is_file():
        return True
    root = plugin_dir.resolve()
    return bool(_companion_dirs(root, _read_manifest(root)) or hook_manifest_issues(root))


def _bindings(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    if isinstance(target, ast.Name):
        yield target.id, value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        for item, expr in zip(target.elts, value.elts):
            yield from _bindings(item, expr)


def _target_names(targets: Iterable[ast.AST]) -> set[str]:
    names: set[str] = set()
    stack = list(targets)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, (ast.Tuple, ast.List)):
            stack.extend(node.elts)
        elif isinstance(node, ast.Starred):
            stack.append(node.value)
    return names


def _relative_module(
    node: ast.ImportFrom,
    path: Path,
    root: Path,
    *,
    read: Callable[[Path], str] | None = None,
) -> tuple[Path, str] | None:
    if not node.module or not node.level:
        return None
    try:
        rel_parts = path.relative_to(root).parts
    except ValueError:
        return None
    if node.level > len(rel_parts):
        return None
    target = path.parents[node.level - 1].joinpath(*node.module.split("."))
    for source in (target / "__init__.py", target.with_suffix(".py")):
        if read is not None:
            if not source.is_relative_to(root):
                continue
            try:
                return source, read(source)
            except (OSError, KeyError):
                continue
        if source.is_file() and source.resolve().is_relative_to(root):
            return source, source.read_text(encoding="utf-8-sig")
    return None


def _exports_plugin(
    tree: ast.Module,
    name: str,
    path: Path,
    root: Path,
    seen: set[Path],
    *,
    read: Callable[[Path], str] | None = None,
) -> bool:
    """Recognize a Plugin() binding or a relative re-export, not a token import in a helper."""
    constructors: set[str] = set()
    declarations: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            constructors.update(
                f"{a.asname or a.name}.Plugin" for a in node.names if a.name == "hermes_sdk"
            )
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                local = alias.asname or alias.name
                if not node.level and node.module == "hermes_sdk" and alias.name == "Plugin":
                    constructors.add(local)
                elif node.level and local == name:
                    resolved = _relative_module(node, path, root, read=read)
                    if resolved and resolved[0] not in seen:
                        source, text = resolved
                        child = ast.parse(text, filename=str(source))
                        if _exports_plugin(
                            child, alias.name, source, root, seen | {source}, read=read
                        ):
                            declarations.add(local)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in targets:
                for local, value in _bindings(target, node.value):
                    if (isinstance(value, ast.Name) and value.id in declarations) or (
                        isinstance(value, ast.Call) and _dotted(value.func) in constructors
                    ):
                        declarations.add(local)
                    else:
                        declarations.discard(local)
    return name in declarations


def _child_blocks(node: ast.stmt) -> list[list[ast.stmt]]:
    blocks: list[list[ast.stmt]] = []
    for attr in _COMPOUND_ATTRS:
        block = getattr(node, attr, None)
        if isinstance(block, list) and block:
            blocks.append(block)
    for handler in getattr(node, "handlers", ()) or ():
        if handler.body:
            blocks.append(handler.body)
    for case in getattr(node, "cases", ()) or ():
        if case.body:
            blocks.append(case.body)
    return blocks


def _legacy_register(tree: ast.Module) -> int | None:
    """Detect any module-level binding of ``register`` (including decorated, annotated, and None)."""
    stack: list[ast.stmt] = list(reversed(tree.body))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == "register":
                return node.lineno
            continue
        if isinstance(node, ast.ImportFrom):
            if any((alias.asname or alias.name) == "register" for alias in node.names):
                return node.lineno
        elif isinstance(node, ast.Import):
            if any(
                (alias.asname or alias.name.split(".", 1)[0]) == "register"
                for alias in node.names
            ):
                return node.lineno
        elif isinstance(node, ast.Assign):
            if "register" in _target_names(node.targets):
                return node.lineno
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None and "register" in _target_names((node.target,)):
                return node.lineno
        else:
            for block in reversed(_child_blocks(node)):
                stack.extend(reversed(block))
    return None


def sdk_exports(source: str, path: str) -> set[str]:
    """Read the same symbol contract for package admission and release compatibility."""
    body = ast.parse(source, filename=path).body
    for node in body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets
        ):
            return set(ast.literal_eval(node.value))
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "__all__"
            and node.value is not None
        ):
            return set(ast.literal_eval(node.value))
    names: set[str] = set()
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
    surface: dict[str, set[str]] = {}
    for module in modules:
        path = root.joinpath(*module.split("."))
        source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        surface[module] = sdk_exports(source.read_text(encoding="utf-8-sig"), str(source))
    for module in modules - {"hermes_sdk"}:
        parent, _, name = module.rpartition(".")
        if parent in surface:
            surface[parent].add(name)
    return surface


def _dotted(expr: ast.AST) -> str:
    parts: list[str] = []
    cur = expr
    while isinstance(cur, ast.Attribute):
        parts.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        parts.append(cur.id)
        return ".".join(reversed(parts))
    return ""


def _unroll_attr(node: ast.Attribute) -> tuple[ast.expr, list[str]]:
    attrs: list[str] = []
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    attrs.reverse()
    return cur, attrs


def _call_arg(node: ast.Call, index: int, name: str) -> ast.expr | None:
    if len(node.args) > index:
        return node.args[index]
    return next((kw.value for kw in node.keywords if kw.arg == name), None)


def _eval_str(arg: ast.expr | None, constants: dict[str, str]) -> str | None:
    if arg is None:
        return None
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    if isinstance(arg, ast.Name):
        return constants.get(arg.id)
    if isinstance(arg, ast.BinOp) and isinstance(arg.op, ast.Add):
        left = _eval_str(arg.left, constants)
        right = _eval_str(arg.right, constants)
        return None if left is None or right is None else left + right
    if isinstance(arg, ast.JoinedStr) and arg.values:
        pieces: list[str] = []
        complete = True
        for part in arg.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                pieces.append(part.value)
            elif isinstance(part, ast.FormattedValue):
                val = _eval_str(part.value, constants)
                if val is None:
                    complete = False
                    break
                pieces.append(val)
            else:
                complete = False
                break
        if complete:
            return "".join(pieces)
        head = arg.values[0]
        if isinstance(head, ast.Constant) and "." in str(head.value):
            return f"{head.value}{{…}}"
    return None


def _string_constants(tree: ast.Module) -> dict[str, str]:
    constants: dict[str, str] = {}
    ambiguous: set[str] = set()
    for node in ast.walk(tree):
        pairs: list[tuple[ast.expr, ast.expr]] = []
        if isinstance(node, ast.Assign):
            pairs = [(t, node.value) for t in node.targets]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            pairs = [(node.target, node.value)]
        for target, value in pairs:
            if not isinstance(target, ast.Name):
                continue
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                prev = constants.get(target.id)
                if prev is not None and prev != value.value:
                    ambiguous.add(target.id)
                else:
                    constants[target.id] = value.value
            else:
                ambiguous.add(target.id)
    for name in ambiguous:
        constants.pop(name, None)
    return constants


def _loader_kind(
    expr: ast.expr,
    loaders: dict[str, str],
    builtins_aliases: set[str],
    importlib_aliases: set[str],
    constants: dict[str, str],
) -> str:
    dotted = _dotted(expr)
    if dotted in loaders:
        return loaders[dotted]
    if isinstance(expr, ast.Call):
        callee = _dotted(expr.func)
        if callee == "getattr" or callee in {f"{b}.getattr" for b in builtins_aliases}:
            obj = _call_arg(expr, 0, "object")
            attr_name = _eval_str(_call_arg(expr, 1, "name"), constants)
            obj_name = _dotted(obj) if obj is not None else ""
            if obj_name in builtins_aliases and attr_name == "__import__":
                return "__import__"
            if obj_name in importlib_aliases and attr_name == "import_module":
                return "import_module"
    return ""


def _dynamic_imports(
    call: ast.Call,
    kind: str,
    constants: dict[str, str],
    depth: int,
) -> Iterator[tuple[int, int, str, str]]:
    module = _eval_str(_call_arg(call, 0, "name"), constants)
    if not module:
        return
    if kind == "__import__":
        fromlist = _call_arg(call, 3, "fromlist")
        if isinstance(fromlist, (ast.Tuple, ast.List)):
            names = [
                val for item in fromlist.elts if (val := _eval_str(item, constants))
            ]
            if names:
                for name in names:
                    yield call.lineno, 0, module, name
                return
        yield call.lineno, 0, module, ""
        return
    if module.startswith("."):
        dots = len(module) - len(module.lstrip("."))
        tail = module[dots:]
        package = _eval_str(_call_arg(call, 1, "package"), constants)
        if package:
            try:
                yield call.lineno, 0, resolve_name(module, package), ""
            except (ImportError, ValueError):
                yield call.lineno, depth + dots, tail, ""
            return
        yield call.lineno, dots, tail, ""
        return
    yield call.lineno, 0, module, ""


def _collect_loader_aliases(
    tree: ast.Module,
    loaders: dict[str, str],
    builtins_aliases: set[str],
    importlib_aliases: set[str],
    constants: dict[str, str],
) -> None:
    for _ in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                targets: Iterable[ast.expr] = node.targets
                value: ast.expr | None = node.value
            elif isinstance(node, ast.AnnAssign):
                targets = (node.target,)
                value = node.value
            else:
                continue
            if value is None:
                continue
            kind = _loader_kind(value, loaders, builtins_aliases, importlib_aliases, constants)
            if kind:
                for name in _target_names(targets):
                    loaders[name] = kind


def _imports(
    tree: ast.Module, depth: int, constants: dict[str, str]
) -> Iterator[tuple[int, int, str, str]]:
    """Yield ``(line, level, module, name)`` for static and literal dynamic imports."""
    builtins_aliases = {"builtins"}
    importlib_aliases = {"importlib"}
    loaders = {
        "__import__": "__import__",
        "builtins.__import__": "__import__",
        "import_module": "import_module",
        "importlib.import_module": "import_module",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name
                if alias.name == "importlib":
                    importlib_aliases.add(bound)
                    loaders[f"{bound}.import_module"] = "import_module"
                elif alias.name == "builtins":
                    builtins_aliases.add(bound)
                    loaders[f"{bound}.__import__"] = "__import__"
                yield node.lineno, 0, alias.name, ""
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                if not node.level and module == "importlib" and alias.name == "import_module":
                    loaders[alias.asname or alias.name] = "import_module"
                elif not node.level and module == "builtins" and alias.name == "__import__":
                    loaders[alias.asname or alias.name] = "__import__"
                yield node.lineno, node.level, module, alias.name
    _collect_loader_aliases(tree, loaders, builtins_aliases, importlib_aliases, constants)
    for call in ast.walk(tree):
        if isinstance(call, ast.Call):
            kind = _loader_kind(
                call.func, loaders, builtins_aliases, importlib_aliases, constants
            )
            if kind:
                yield from _dynamic_imports(call, kind, constants, depth)


def _is_runtime_file(rel: Path) -> bool:
    if rel.suffix != ".py" or _is_test_file(rel):
        return False
    return not any(
        part.startswith(".") or part in _SKIP_DIRS or part in _VENDOR_DIRS
        for part in rel.parts[:-1]
    )


def _root_local_modules(all_files: Iterable[Path]) -> set[str]:
    """Dotted names of the plugin's own runtime modules anchored at the plugin root."""
    names: set[str] = set()
    for rel in all_files:
        if not _is_runtime_file(rel):
            continue
        parts = rel.with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        for end in range(1, len(parts) + 1):
            names.add(".".join(parts[:end]))
    return names - {"hermes_sdk"}


def _package_name(plugin_dir: Path) -> str:
    for parent in plugin_dir.parents:
        if parent.name == "plugins":
            return ".".join(plugin_dir.relative_to(parent.parent).parts)
    return ""


def _resolve_local_paths(
    rel: Path,
    level: int,
    module: str,
    name: str,
    all_files: dict[Path, Path],
) -> list[Path]:
    if level > 0:
        base_parts = rel.parts[:-1]
        up = level - 1
        if up > len(base_parts):
            return []
        parent = Path(*base_parts[: len(base_parts) - up]) if up else Path(*base_parts)
    else:
        parent = Path()
    dotted = f"{module}.{name}" if (module and name and name != "*") else (module or ("" if name == "*" else name))
    parts = [p for p in dotted.split(".") if p]
    found: list[Path] = []
    for end in range(len(parts), 0, -1):
        sub = parent.joinpath(*parts[:end])
        for cand in (sub.with_suffix(".py"), sub / "__init__.py"):
            if cand in all_files:
                found.append(cand)
    if name == "*":
        sub = parent.joinpath(*(p for p in module.split(".") if p)) if module else parent
        if sub == Path("dashboard") and _DASHBOARD_ENTRY in all_files:
            found.append(_DASHBOARD_ENTRY)
    return found


def _is_banned_core(module: str, name: str) -> bool:
    target = f"{module}.{name}" if name else module
    return any(
        module == prefix
        or module.startswith(prefix + ".")
        or target == prefix
        or target.startswith(prefix + ".")
        for prefix in _BANNED_IMPORT_PREFIXES
    )


def _is_context_param(param: ast.arg) -> bool:
    ann = param.annotation
    if ann is None:
        return param.arg in _CONTEXT_NAMES
    text = ann.value if isinstance(ann, ast.Constant) and isinstance(ann.value, str) else ast.unparse(ann)
    if _CONTEXT_TYPE_RE.search(text):
        return True
    return param.arg in _CONTEXT_NAMES and text in _GENERIC_ANNOTATIONS


def _is_plugin_param(param: ast.arg) -> bool:
    ann = param.annotation
    if ann is None:
        return param.arg == "plugin"
    text = ann.value if isinstance(ann, ast.Constant) and isinstance(ann.value, str) else ast.unparse(ann)
    if _PLUGIN_TYPE_RE.search(text):
        return True
    return param.arg == "plugin" and text in _GENERIC_ANNOTATIONS


def _is_plugin_ctor_call(expr: ast.expr, plugin_ctors: set[str]) -> bool:
    return isinstance(expr, ast.Call) and _dotted(expr.func) in plugin_ctors


def _is_tracked_ctx_expr(expr: ast.expr, env: _ScopeEnv) -> bool:
    if isinstance(expr, ast.Name):
        return expr.id in env.ctx_names
    if isinstance(expr, ast.Attribute):
        root, _attrs = _unroll_attr(expr)
        return isinstance(root, ast.Name) and root.id in env.ctx_names
    return False


def _is_sdk_context_decorator(dec: ast.expr, env: _ScopeEnv) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    if not isinstance(target, ast.Attribute) or target.attr not in _SDK_CONTEXT_DECORATORS:
        return False
    if isinstance(target.value, ast.Name):
        return target.value.id in env.plugin_names
    return _is_plugin_ctor_call(target.value, env.plugin_ctors)


def _check_sdk_attr_chain(
    lineno: int,
    root_mod: str,
    attrs: list[str],
    surface: dict[str, set[str]],
) -> Iterator[tuple[int, str]]:
    mod = root_mod
    for idx, attr in enumerate(attrs):
        if mod in surface:
            if attr == "kanban" and mod in ("hermes_sdk", "hermes_sdk.hooks"):
                suffix = ".".join(attrs[idx:])
                yield lineno, f"deprecated hook '{suffix}' cannot be used by new plugins"
                return
            if attr == "stream" and mod in ("hermes_sdk", "hermes_sdk.hooks"):
                nxt = attrs[idx + 1] if idx + 1 < len(attrs) else ""
                if nxt in _DEPRECATED_STREAM_ATTRS:
                    yield lineno, f"deprecated hook 'stream.{nxt}' cannot be used by new plugins"
                    return
            if attr not in surface[mod]:
                yield lineno, f"{mod}.{attr}: only public hermes_sdk exports are allowed"
                return
            sub = f"{mod}.{attr}"
            if sub in surface:
                mod = sub
                continue
            return
        return


def _hook_call_literals(node: ast.Call, constants: dict[str, str]) -> Iterator[str]:
    if node.args:
        val = _eval_str(node.args[0], constants)
        if val:
            yield val
    for kw in node.keywords:
        if kw.arg in ("hook_name", "event"):
            val = _eval_str(kw.value, constants)
            if val:
                yield val


def _lambda_env(node: ast.Lambda, env: _ScopeEnv) -> _ScopeEnv:
    child = env.copy(in_class=False)
    params = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    _drop_names((p.arg for p in params), child)
    if node.args.vararg:
        _drop_names((node.args.vararg.arg,), child)
    if node.args.kwarg:
        _drop_names((node.args.kwarg.arg,), child)
    for param in params:
        if param.arg in _CONTEXT_NAMES:
            child.ctx_names.add(param.arg)
        if param.arg == "plugin":
            child.plugin_names.add(param.arg)
    return child


def _check_attr_node(
    node: ast.Attribute,
    env: _ScopeEnv,
    surface: dict[str, set[str]],
    skip_attr: set[int],
) -> tuple[ast.expr, list[tuple[int, str]]]:
    root, attrs = _unroll_attr(node)
    cur: ast.expr = node
    while isinstance(cur, ast.Attribute):
        skip_attr.add(id(cur))
        cur = cur.value
    hits: list[tuple[int, str]] = []
    if not isinstance(root, ast.Name):
        return root, hits
    if root.id in env.sdk_modules:
        hits.extend(_check_sdk_attr_chain(node.lineno, env.sdk_modules[root.id], attrs, surface))
    elif root.id in env.hook_namespaces:
        ns = env.hook_namespaces[root.id]
        if ns == "kanban":
            hits.append((
                node.lineno,
                f"deprecated hook 'kanban.{'.'.join(attrs)}' cannot be used by new plugins",
            ))
        elif ns == "stream" and attrs and attrs[0] in _DEPRECATED_STREAM_ATTRS:
            hits.append((
                node.lineno,
                f"deprecated hook 'stream.{attrs[0]}' cannot be used by new plugins",
            ))
    elif root.id in env.ctx_names or root.id in env.plugin_names:
        priv = [i for i, a in enumerate(attrs) if _is_private_attr(a)]
        if priv:
            chain = ".".join(attrs[: priv[-1] + 1])
            hits.append((node.lineno, f"private context access: {root.id}.{chain}"))
    return root, hits


def _check_call_node(
    node: ast.Call, env: _ScopeEnv, surface: dict[str, set[str]]
) -> Iterator[tuple[int, str]]:
    if _dotted(node.func) == "getattr":
        obj = _call_arg(node, 0, "object")
        attr = _eval_str(_call_arg(node, 1, "name"), env.constants)
        if isinstance(obj, ast.Name) and obj.id in env.sdk_modules and attr:
            yield from _check_sdk_attr_chain(node.lineno, env.sdk_modules[obj.id], [attr], surface)
    if not isinstance(node.func, ast.Attribute):
        return
    recv = node.func.value
    method = node.func.attr
    is_plugin_recv = (
        isinstance(recv, ast.Name) and recv.id in env.plugin_names
    ) or _is_plugin_ctor_call(recv, env.plugin_ctors)
    is_ctx_recv = isinstance(recv, ast.Name) and recv.id in env.ctx_names
    if (method == "on" and is_plugin_recv) or (method == "register_hook" and is_ctx_recv):
        for hook in _hook_call_literals(node, env.constants):
            if hook in DEPRECATED_HOOKS:
                yield node.lineno, f"deprecated hook '{hook}' cannot be used by new plugins"


def _check_expr(
    expr: ast.AST,
    env: _ScopeEnv,
    surface: dict[str, set[str]],
    *,
    skip_attr: set[int],
) -> Iterator[tuple[int, str]]:
    stack: list[ast.AST] = [expr]
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Lambda):
            for default in (*node.args.defaults, *node.args.kw_defaults):
                if default is not None:
                    yield from _check_expr(default, env, surface, skip_attr=set())
            yield from _check_expr(node.body, _lambda_env(node, env), surface, skip_attr=set())
            continue
        if isinstance(node, ast.Attribute) and id(node) not in skip_attr:
            root, hits = _check_attr_node(node, env, surface, skip_attr)
            yield from hits
            stack.append(root)
            continue
        if isinstance(node, ast.Call):
            yield from _check_call_node(node, env, surface)
        stack.extend(ast.iter_child_nodes(node))


def _update_env_for_import(node: ast.stmt, env: _ScopeEnv, surface: dict[str, set[str]]) -> None:
    if isinstance(node, ast.Import):
        for alias in node.names:
            bound = alias.asname or alias.name.split(".", 1)[0]
            env.ctx_names.discard(bound)
            env.plugin_names.discard(bound)
            env.hook_namespaces.pop(bound, None)
            if alias.name == "hermes_sdk" or alias.name.startswith("hermes_sdk."):
                if alias.asname:
                    if alias.name in surface:
                        env.sdk_modules[bound] = alias.name
                elif "hermes_sdk" in surface:
                    env.sdk_modules[bound] = "hermes_sdk"
            else:
                env.sdk_modules.pop(bound, None)
    elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            env.ctx_names.discard(bound)
            env.plugin_names.discard(bound)
            env.sdk_modules.pop(bound, None)
            env.hook_namespaces.pop(bound, None)
            if node.module in ("hermes_sdk", "hermes_sdk.hooks"):
                sub = f"{node.module}.{alias.name}"
                if sub in surface:
                    env.sdk_modules[bound] = sub
                elif alias.name in ("kanban", "stream"):
                    env.hook_namespaces[bound] = alias.name


def _drop_names(names: Iterable[str], env: _ScopeEnv) -> None:
    for name in names:
        env.ctx_names.discard(name)
        env.plugin_names.discard(name)
        env.sdk_modules.pop(name, None)
        env.hook_namespaces.pop(name, None)


def _walk_func_def(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    env: _ScopeEnv,
    surface: dict[str, set[str]],
    *,
    module_level: bool,
) -> Iterator[tuple[int, str]]:
    for dec in node.decorator_list:
        yield from _check_expr(dec, env, surface, skip_attr=set())
    params = [*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs]
    for default in (*node.args.defaults, *node.args.kw_defaults):
        if default is not None:
            yield from _check_expr(default, env, surface, skip_attr=set())
    child = env.copy(in_class=False)
    _drop_names((p.arg for p in params), child)
    if node.args.vararg:
        _drop_names((node.args.vararg.arg,), child)
    if node.args.kwarg:
        _drop_names((node.args.kwarg.arg,), child)
    is_decorated_ctx = not env.in_class and any(
        _is_sdk_context_decorator(d, env) for d in node.decorator_list
    )
    pos_params = [*node.args.posonlyargs, *node.args.args]
    if pos_params and ((module_level and node.name == "register") or is_decorated_ctx):
        child.ctx_names.add(pos_params[0].arg)
    for param in params:
        if _is_context_param(param):
            child.ctx_names.add(param.arg)
        if _is_plugin_param(param):
            child.plugin_names.add(param.arg)
    yield from _walk_stmts(node.body, child, surface, module_level=False)


def _walk_assign(
    node: ast.Assign | ast.AnnAssign,
    env: _ScopeEnv,
    surface: dict[str, set[str]],
) -> Iterator[tuple[int, str]]:
    targets = node.targets if isinstance(node, ast.Assign) else [node.target]
    if node.value is not None:
        yield from _check_expr(node.value, env, surface, skip_attr=set())
    for target in targets:
        yield from _check_expr(target, env, surface, skip_attr=set())
    if node.value is None:
        return
    for target in targets:
        pairs = list(_bindings(target, node.value))
        if not pairs:
            _drop_names(_target_names((target,)), env)
            continue
        for name, value in pairs:
            is_ctx = _is_tracked_ctx_expr(value, env)
            is_plugin = _is_plugin_ctor_call(value, env.plugin_ctors) or (
                isinstance(value, ast.Name) and value.id in env.plugin_names
            )
            hook_ns = _hook_namespace_alias(value, env)
            _drop_names((name,), env)
            if is_ctx:
                env.ctx_names.add(name)
            if is_plugin:
                env.plugin_names.add(name)
            if hook_ns:
                env.hook_namespaces[name] = hook_ns


def _walk_compound(
    node: ast.stmt,
    env: _ScopeEnv,
    surface: dict[str, set[str]],
    *,
    module_level: bool,
) -> Iterator[tuple[int, str]]:
    for attr in ("test", "iter"):
        header = getattr(node, attr, None)
        if header is not None:
            yield from _check_expr(header, env, surface, skip_attr=set())
    for item in getattr(node, "items", ()) or ():
        yield from _check_expr(item.context_expr, env, surface, skip_attr=set())
    dropped: set[str] = set()
    if isinstance(node, (ast.For, ast.AsyncFor)):
        dropped = _target_names((node.target,))
    elif isinstance(node, (ast.With, ast.AsyncWith)):
        dropped = _target_names(item.optional_vars for item in node.items if item.optional_vars)
    for block in _child_blocks(node):
        branch = env.copy()
        if dropped:
            _drop_names(dropped, branch)
        yield from _walk_stmts(block, branch, surface, module_level=module_level)


_COMPOUND_NODES = (
    ast.If,
    ast.While,
    ast.For,
    ast.AsyncFor,
    ast.With,
    ast.AsyncWith,
    ast.Try,
)


def _walk_stmts(
    stmts: list[ast.stmt],
    env: _ScopeEnv,
    surface: dict[str, set[str]],
    *,
    module_level: bool,
) -> Iterator[tuple[int, str]]:
    for node in stmts:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield from _walk_func_def(node, env, surface, module_level=module_level)
        elif isinstance(node, ast.ClassDef):
            for part in (*node.decorator_list, *node.bases):
                yield from _check_expr(part, env, surface, skip_attr=set())
            for kw in node.keywords:
                yield from _check_expr(kw.value, env, surface, skip_attr=set())
            _drop_names((node.name,), env)
            yield from _walk_stmts(node.body, env.copy(in_class=True), surface, module_level=False)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            _update_env_for_import(node, env, surface)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            yield from _walk_assign(node, env, surface)
        elif isinstance(node, _COMPOUND_NODES):
            yield from _walk_compound(node, env, surface, module_level=module_level)
        else:
            yield from _check_expr(node, env, surface, skip_attr=set())


def _check_tree_accesses(
    tree: ast.Module, surface: dict[str, set[str]], constants: dict[str, str]
) -> Iterator[tuple[int, str]]:
    plugin_ctors: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "hermes_sdk":
                    plugin_ctors.add(f"{alias.asname or alias.name}.Plugin")
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module == "hermes_sdk":
            for alias in node.names:
                if alias.name == "Plugin":
                    plugin_ctors.add(alias.asname or alias.name)
    env = _ScopeEnv(
        ctx_names=set(_CONTEXT_NAMES),
        plugin_names={"plugin"},
        plugin_ctors=plugin_ctors,
        sdk_modules={},
        hook_namespaces={},
        constants=constants,
    )
    yield from _walk_stmts(tree.body, env, surface, module_level=True)


def _collect_python_files(root: Path) -> dict[Path, Path]:
    all_files: dict[Path, Path] = {}
    for path in sorted(root.rglob("*.py")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if _ALWAYS_SKIP_DIRS.intersection(rel.parts[:-1]):
            continue
        try:
            if not path.resolve().is_relative_to(root):
                continue
        except OSError:
            continue
        all_files[rel] = path
    return all_files


def _check_import_site(
    loc: str,
    level: int,
    module: str,
    name: str,
    depth: int,
    *,
    surface: dict[str, set[str]],
    public_api: frozenset[str],
    core: frozenset[str],
    local: set[str],
    package: str,
) -> list[str]:
    if level > depth:
        dots = "." * level
        target = f"{dots}{module}.{name}" if (module and name) else f"{dots}{module or name}"
        return [f"{loc} {target}: relative import escapes plugin root"]
    if level > 0:
        return []
    top = module.partition(".")[0]
    target = f"{module}.{name}" if name else module
    hits: list[str] = []
    if top == "hermes_sdk":
        if module in ("hermes_sdk", "hermes_sdk.hooks") and (
            name == "kanban" or name in DEPRECATED_HOOKS
        ):
            hits.append(f"{loc} deprecated hook '{name}' cannot be used by new plugins")
        if module not in surface or (name and name not in surface[module]):
            hits.append(f"{loc} {target}: only public hermes_sdk imports are allowed")
        return hits
    if _is_banned_core(module, name):
        return [f"{loc} {target}: import is not allowed in SDK plugins"]
    if package and (target == package or target.startswith(package + ".")):
        return []
    if top in core and _is_hermes_import(module, name, core, local):
        if name == "*" or not is_public_import(module, name, public_api):
            return [
                f"{loc} {target}: only public hermes_sdk or documented plugin_api.json imports are allowed"
            ]
    return []


def _sdk_dependencies(
    root: Path, *, skip_dirs: frozenset[str] = frozenset()
) -> Iterator[str]:
    surface = _sdk_surface()
    public_api = frozenset(_public_api())
    core = frozenset(_hermes_packages()) | frozenset({"hermes_plugins", "hermes_sdk"})
    all_files = _collect_python_files(root)
    local = _root_local_modules(all_files)
    package = _package_name(root)
    # The dashboard host loads dashboard/plugin_api.py separately; only inspect it when imported.
    queue: deque[Path] = deque(
        rel
        for rel in sorted(all_files)
        if _is_runtime_file(rel)
        and rel != _DASHBOARD_ENTRY
        and not (rel.parts and rel.parts[0] in skip_dirs)
    )
    scanned: set[Path] = set()
    violations: list[tuple[str, int, str]] = []
    while queue:
        rel = queue.popleft()
        if rel in scanned:
            continue
        scanned.add(rel)
        path = all_files[rel]
        try:
            source = path.read_text(encoding="utf-8-sig")
            tree = ast.parse(source, filename=rel.as_posix())
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            line = getattr(exc, "lineno", None) or 1
            violations.append((rel.as_posix(), line, f"{rel.as_posix()}:{line} cannot inspect Python: {exc}"))
            continue
        constants = _string_constants(tree)
        depth = len(rel.parts)
        for line, level, module, name in _imports(tree, depth, constants):
            loc = f"{rel.as_posix()}:{line}"
            for msg in _check_import_site(
                loc,
                level,
                module,
                name,
                depth,
                surface=surface,
                public_api=public_api,
                core=core,
                local=local,
                package=package,
            ):
                violations.append((rel.as_posix(), line, msg))
            if level <= depth:
                for linked in _resolve_local_paths(rel, level, module, name, all_files):
                    if linked not in scanned:
                        queue.append(linked)
        for line, msg in _check_tree_accesses(tree, surface, constants):
            violations.append((rel.as_posix(), line, f"{rel.as_posix()}:{line} {msg}"))
    seen_msgs: set[str] = set()
    for _rel, _line, msg in sorted(violations):
        if msg not in seen_msgs:
            seen_msgs.add(msg)
            yield msg


def declares_sdk(
    plugin_dir: Path, *, read: Callable[[Path], str] | None = None
) -> bool:
    """Recognize packages already on the SDK without opting legacy entries into migration."""
    try:
        root = plugin_dir.resolve()
        path = root / "__init__.py"
        if read is None:
            if not path.is_file():
                companions = _companion_dirs(root, _read_manifest(root))
                return bool(companions) and all(declares_sdk(root / c) for c in companions)
            source = path.read_text(encoding="utf-8-sig")
        else:
            source = read(path)
        tree = ast.parse(source, filename=str(path))
        return _legacy_register(tree) is None and _exports_plugin(
            tree, "plugin", path, root, {path}, read=read
        )
    except (SyntaxError, UnicodeDecodeError, OSError, ValueError, RecursionError, KeyError):
        return False


def sdk_issues(plugin_dir: Path, *, require_manifest: bool = True) -> list[str]:
    """Return source findings. The capability probe checks the actual object and manifest."""
    if require_manifest and not sdk_applicable(plugin_dir):
        return []
    issues: list[str] = []
    root = plugin_dir.resolve()
    info = _read_manifest(root)
    companions = _companion_dirs(root, info)
    skip = frozenset(companions)
    issues.extend(_manifest_issues(root, info))
    issues.extend(hook_manifest_issues(root, skip_dirs=skip))
    path = root / "__init__.py"
    if path.is_file():
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
            if not _exports_plugin(tree, "plugin", path, root, {path}):
                issues.append(
                    "__init__.py:1 export plugin = hermes_sdk.Plugin() instead of legacy register(ctx)"
                )
            elif line := _legacy_register(tree):
                issues.append(
                    f"__init__.py:{line} legacy register(ctx) overrides or shadows the hermes_sdk declaration"
                )
            issues.extend(_sdk_dependencies(root, skip_dirs=skip))
        except (OSError, SyntaxError, UnicodeDecodeError, ValueError, RecursionError) as exc:
            issues.append(f"cannot inspect Python SDK declaration: {exc}")
    for companion in companions:
        for issue in sdk_issues(root / companion, require_manifest=False):
            issues.append(f"{companion}/{issue}")
    return list(dict.fromkeys(issues))
