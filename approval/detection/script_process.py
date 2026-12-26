"""Static detection of direct process APIs for the execute_code approval heuristic.

Dynamic Python cannot be exhaustively analyzed by this heuristic; it provides
accident prevention, while OS-level isolation provides containment.
"""

import ast
from dataclasses import dataclass, field


_DIRECT_PROCESS_MODULES = frozenset({"subprocess", "pty", "ctypes", "_posixsubprocess"})
_DIRECT_IMPORT_CALL_ROOTS = _DIRECT_PROCESS_MODULES | frozenset({"multiprocessing", "os"})
_DIRECT_MULTIPROCESSING_ATTRS = frozenset({
    "Process", "Pool", "BaseProcess", "Manager", "BaseManager", "forkserver", "get_context",
})
_DIRECT_MULTIPROCESSING_SUBMODULES = frozenset({"context", "managers", "pool", "process", "forkserver"})
_DIRECT_FUTURES_ATTRS = frozenset({"ProcessPoolExecutor"})
_DIRECT_OS_EXEC_ATTRS = frozenset({
    "system", "popen", "posix_spawn", "posix_spawnp", "fork", "forkpty",
    "execl", "execle", "execlp", "execlpe",
    "execv", "execve", "execvp", "execvpe",
    "spawnl", "spawnle", "spawnlp", "spawnlpe",
    "spawnv", "spawnve", "spawnvp", "spawnvpe",
})
_DIRECT_ASYNCIO_EXEC_ATTRS = frozenset({"create_subprocess_exec", "create_subprocess_shell"})
_IMPORT_FROM_ATTRS: tuple[tuple[str, frozenset[str], bool], ...] = (
    ("multiprocessing", _DIRECT_MULTIPROCESSING_ATTRS, True),
    ("concurrent", _DIRECT_FUTURES_ATTRS, True),
    ("os", _DIRECT_OS_EXEC_ATTRS, True),
    ("asyncio", _DIRECT_ASYNCIO_EXEC_ATTRS, False),
)


@dataclass
class _ImportBindings:
    os_names: set[str] = field(default_factory=lambda: {"os"})
    mp_names: set[str] = field(default_factory=lambda: {"multiprocessing"})
    concurrent_names: set[str] = field(default_factory=lambda: {"concurrent"})
    futures_names: set[str] = field(default_factory=set)


def _record_import(bindings: _ImportBindings, node: ast.Import) -> None:
    for alias in node.names:
        name = alias.name
        bound = alias.asname or name.split(".", 1)[0]
        if name == "os":
            bindings.os_names.add(bound)
        elif name == "multiprocessing" or name.startswith("multiprocessing."):
            bindings.mp_names.add(alias.asname or "multiprocessing")
        elif name == "concurrent":
            bindings.concurrent_names.add(bound)
        elif name == "concurrent.futures" and alias.asname:
            bindings.futures_names.add(alias.asname)


def _record_import_from(bindings: _ImportBindings, node: ast.ImportFrom) -> None:
    mod = node.module or ""
    if mod == "multiprocessing":
        for alias in node.names:
            if alias.name in _DIRECT_MULTIPROCESSING_SUBMODULES:
                bindings.mp_names.add(alias.asname or alias.name)
    elif mod == "concurrent":
        for alias in node.names:
            if alias.name == "futures":
                bindings.futures_names.add(alias.asname or alias.name)


def _collect_import_bindings(tree: ast.AST) -> _ImportBindings:
    bindings = _ImportBindings()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            _record_import(bindings, node)
        elif isinstance(node, ast.ImportFrom):
            _record_import_from(bindings, node)
    return bindings


def _is_mp_target(target: ast.expr, bindings: _ImportBindings) -> bool:
    if isinstance(target, ast.Name):
        return target.id in bindings.mp_names
    return (
        isinstance(target, ast.Attribute)
        and target.attr in _DIRECT_MULTIPROCESSING_SUBMODULES
        and _is_mp_target(target.value, bindings)
    )


def _is_futures_target(target: ast.expr, bindings: _ImportBindings) -> bool:
    if isinstance(target, ast.Name):
        return target.id in bindings.futures_names
    return (
        isinstance(target, ast.Attribute)
        and target.attr == "futures"
        and isinstance(target.value, ast.Name)
        and target.value.id in bindings.concurrent_names
    )


def _is_dangerous_import_from(node: ast.ImportFrom) -> bool:
    root = (node.module or "").split(".", 1)[0]
    if root in _DIRECT_PROCESS_MODULES:
        return True
    imported = {alias.name for alias in node.names}
    for mod_root, attrs, match_star in _IMPORT_FROM_ATTRS:
        if root == mod_root and (imported & attrs or (match_star and "*" in imported)):
            return True
    return False


def _is_dangerous_attribute(node: ast.Attribute, bindings: _ImportBindings) -> bool:
    attr = node.attr
    if attr in _DIRECT_ASYNCIO_EXEC_ATTRS:
        return True
    if attr in _DIRECT_FUTURES_ATTRS:
        return _is_futures_target(node.value, bindings)
    if attr in _DIRECT_MULTIPROCESSING_ATTRS:
        return _is_mp_target(node.value, bindings)
    if attr in _DIRECT_OS_EXEC_ATTRS:
        return attr != "system" or (isinstance(node.value, ast.Name) and node.value.id in bindings.os_names)
    return False


def _is_dangerous_import_call(node: ast.Call) -> bool:
    if not (isinstance(node.func, ast.Name) and node.func.id == "__import__" and node.args):
        return False
    first = node.args[0]
    return (
        isinstance(first, ast.Constant)
        and isinstance(first.value, str)
        and first.value.split(".", 1)[0] in _DIRECT_IMPORT_CALL_ROOTS
    )


def _is_dangerous_node(node: ast.AST, bindings: _ImportBindings) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name.split(".", 1)[0] in _DIRECT_PROCESS_MODULES for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return _is_dangerous_import_from(node)
    if isinstance(node, ast.Attribute):
        return _is_dangerous_attribute(node, bindings)
    if isinstance(node, ast.Call):
        return _is_dangerous_import_call(node)
    return False


def script_bypasses_terminal_guard(script: str) -> bool:
    """Flag statically recognizable process APIs outside ``terminal()``."""
    try:
        tree = ast.parse(script)
    except SyntaxError:
        return False
    bindings = _collect_import_bindings(tree)
    return any(_is_dangerous_node(node, bindings) for node in ast.walk(tree))
