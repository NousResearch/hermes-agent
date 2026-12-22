"""Static detection of direct process APIs for the execute_code approval heuristic.

Dynamic Python cannot be exhaustively analyzed by this heuristic; it provides
accident prevention, while OS-level isolation provides containment.
"""

import ast


_DIRECT_PROCESS_MODULES = frozenset({"subprocess", "pty", "ctypes", "_posixsubprocess"})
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


def script_bypasses_terminal_guard(script: str) -> bool:
    """Flag statically recognizable process APIs outside ``terminal()``."""

    try:
        tree = ast.parse(script)
    except SyntaxError:
        return False

    os_names = {"os"}
    mp_names = {"multiprocessing"}
    concurrent_names = {"concurrent"}
    futures_names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname or alias.name.split(".", 1)[0]
                if alias.name == "os":
                    os_names.add(bound)
                elif alias.name == "multiprocessing" or alias.name.startswith("multiprocessing."):
                    if alias.asname:
                        mp_names.add(alias.asname)
                    else:
                        mp_names.add("multiprocessing")
                elif alias.name == "concurrent":
                    concurrent_names.add(bound)
                elif alias.name == "concurrent.futures":
                    if alias.asname:
                        futures_names.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "multiprocessing":
                for alias in node.names:
                    if alias.name in _DIRECT_MULTIPROCESSING_SUBMODULES:
                        mp_names.add(alias.asname or alias.name)
            elif mod == "concurrent":
                for alias in node.names:
                    if alias.name == "futures":
                        futures_names.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".", 1)[0]
                if root in _DIRECT_PROCESS_MODULES:
                    return True
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".", 1)[0]
            if root in _DIRECT_PROCESS_MODULES:
                return True
            if root == "multiprocessing" and any(a.name in _DIRECT_MULTIPROCESSING_ATTRS or a.name == "*" for a in node.names):
                return True
            if root == "concurrent" and any(a.name in _DIRECT_FUTURES_ATTRS or a.name == "*" for a in node.names):
                return True
            if root == "os" and any(a.name in _DIRECT_OS_EXEC_ATTRS or a.name == "*" for a in node.names):
                return True
            if root == "asyncio" and any(a.name in _DIRECT_ASYNCIO_EXEC_ATTRS for a in node.names):
                return True
        elif isinstance(node, ast.Attribute):
            if node.attr in _DIRECT_ASYNCIO_EXEC_ATTRS:
                return True
            if node.attr in _DIRECT_FUTURES_ATTRS and (
                (isinstance(node.value, ast.Name) and node.value.id in futures_names)
                or (
                    isinstance(node.value, ast.Attribute)
                    and node.value.attr == "futures"
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id in concurrent_names
                )
            ):
                return True
            if node.attr in _DIRECT_MULTIPROCESSING_ATTRS and (
                isinstance(node.value, ast.Name) and node.value.id in mp_names
            ):
                return True
            if node.attr in _DIRECT_OS_EXEC_ATTRS and (
                node.attr != "system"
                or (isinstance(node.value, ast.Name) and node.value.id in os_names)
            ):
                return True
        elif isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "__import__"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.split(".", 1)[0] in (_DIRECT_PROCESS_MODULES | {"multiprocessing"})
            ):
                return True
    return False
