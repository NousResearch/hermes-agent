"""Single-process concurrent guard dispatcher with a shared file/AST index.

Runs the Python static guards inside one process so CI and local ``scripts/check`` runs
avoid repeated Python startup, repeated ``git ls-files`` calls, and redundant file reads
and ``ast.parse`` passes across guards.
"""

from __future__ import annotations

import argparse
import ast
import gc
import importlib.util
import multiprocessing
import os
import subprocess
import sys
import threading
import time
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

_IMPORT_LOCK = threading.Lock()
_LOADED_MODULES: dict[tuple[Path, str], ModuleType] = {}


class RepoIndex:
    """Thread-safe lazy cache of tracked paths, file text, and parsed ASTs for one checkout."""

    def __init__(self, root: Path, *, cache_asts: bool = True) -> None:
        self.root = root.resolve()
        self._lock = threading.Lock()
        self._tracked: tuple[str, ...] | None = None
        self._tracked_py: list[str] | None = None
        self._texts: dict[Path, str | Exception] = {}
        self._lossy_texts: dict[Path, str | None] = {}
        self._asts: dict[Path, ast.Module | Exception] | None = {} if cache_asts else None

    def tracked_files(self) -> tuple[str, ...]:
        with self._lock:
            if self._tracked is not None:
                return self._tracked
        out = subprocess.run(
            ["git", "ls-files", "-z"],
            cwd=self.root,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=60,
            check=True,
        ).stdout
        tracked = tuple(os.fsdecode(rel) for rel in out.split(b"\0") if rel)
        with self._lock:
            self._tracked = tracked
            return tracked

    def tracked_py(self) -> list[str]:
        with self._lock:
            if self._tracked_py is not None:
                return self._tracked_py
        py = [rel for rel in self.tracked_files() if rel.endswith(".py")]
        with self._lock:
            self._tracked_py = py
            return py

    def preload_non_test_py(self) -> None:
        """Read non-test tracked .py files once before fork so workers share texts via COW."""
        for rel in self.tracked_py():
            if rel.startswith("tests/") or "/tests/" in rel:
                continue
            self._load_text(self.root / rel)

    def _load_text(self, path: Path) -> str | Exception:
        key = path.resolve()
        with self._lock:
            if key in self._texts:
                return self._texts[key]
        try:
            result: str | Exception = key.read_text(encoding="utf-8-sig")
        except (OSError, UnicodeDecodeError) as exc:
            result = exc
        with self._lock:
            self._texts[key] = result
            return result

    def file_text(self, path: Path) -> str | None:
        """Read strict UTF-8 text, returning None on read/decode error (for tolerant guards)."""
        result = self._load_text(path)
        return None if isinstance(result, Exception) else result

    def file_text_lossy(self, path: Path) -> str | None:
        """Read UTF-8 text with replacement on decode error, returning None on OSError."""
        result = self._load_text(path)
        if not isinstance(result, Exception):
            return result
        if not isinstance(result, UnicodeDecodeError):
            return None
        key = path.resolve()
        with self._lock:
            if key in self._lossy_texts:
                return self._lossy_texts[key]
        try:
            text: str | None = key.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            text = None
        with self._lock:
            self._lossy_texts[key] = text
            return text

    def file_text_strict(self, path: Path) -> str:
        """Read strict UTF-8 text, re-raising cached read/decode errors (fail-closed guards)."""
        result = self._load_text(path)
        if isinstance(result, Exception):
            raise result
        return result

    def _load_ast(self, path: Path) -> ast.Module | Exception:
        key = path.resolve()
        with self._lock:
            if self._asts is not None and key in self._asts:
                return self._asts[key]
        text_or_err = self._load_text(key)
        if isinstance(text_or_err, Exception):
            result: ast.Module | Exception = text_or_err
        else:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    result = ast.parse(text_or_err, filename=str(key))
            except (SyntaxError, ValueError) as exc:
                result = exc
        with self._lock:
            if self._asts is not None:
                self._asts[key] = result
            return result

    def parse_ast(self, path: Path) -> ast.Module | None:
        """Parse Python AST, returning None on read/parse error (for tolerant guards)."""
        result = self._load_ast(path)
        return None if isinstance(result, Exception) else result

    def parse_ast_strict(self, path: Path) -> ast.Module:
        """Parse Python AST, re-raising cached read/parse errors (fail-closed guards)."""
        result = self._load_ast(path)
        if isinstance(result, Exception):
            raise result
        return result


def _load_script(root: Path, mod_name: str, rel_path: str) -> ModuleType:
    resolved_root = root.resolve()
    key = (resolved_root, rel_path)
    with _IMPORT_LOCK:
        cached = _LOADED_MODULES.get(key)
        if cached is not None:
            return cached
        script_path = resolved_root / rel_path
        unique_name = f"{mod_name}_{abs(hash(resolved_root)):x}"
        spec = importlib.util.spec_from_file_location(unique_name, script_path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load guard script {script_path}")
        module = importlib.util.module_from_spec(spec)
        # Python 3.14 dataclasses + postponed annotations require sys.modules registration first.
        sys.modules[unique_name] = module
        spec.loader.exec_module(module)
        _LOADED_MODULES[key] = module
        return module


def _run_footguns(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_footguns", "scripts/check-windows-footguns.py")
    return mod.run_all(root, read_text=index.file_text_lossy)


def _run_detached_spawns(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_detached_spawns", "scripts/check_detached_spawns.py")
    return mod.run_check(root, tracked=index.tracked_py(), read_text=index.file_text_lossy, parse_ast=index.parse_ast)


def _run_install_root(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_install_root", "scripts/install_root_lint.py")
    return mod.run_check(root, read_text=index.file_text_strict, parse_ast=index.parse_ast_strict)


def _run_backend_imports(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_backend_imports", "scripts/ci/check_backend_imports.py")
    return mod.run_check(root, read_text=index.file_text, parse_ast=index.parse_ast)


def _run_config_writers(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_config_writers", "scripts/check_config_yaml_writers.py")
    return mod.run_check(read_text=index.file_text_strict, parse_ast=index.parse_ast)


def _run_config_readers(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_config_readers", "scripts/check_config_yaml_readers.py")
    return mod.run_check(read_text=index.file_text_strict, parse_ast=index.parse_ast)


def _run_profile_create_entry(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_profile_create_entry", "scripts/check_profile_create_entry.py")
    return mod.run_check(read_text=index.file_text_strict, parse_ast=index.parse_ast)


def _run_tool_discovery(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_tool_discovery", "scripts/check_tool_discovery.py")
    return mod.run_check(tracked=index.tracked_py(), read_text=index.file_text, parse_ast=index.parse_ast)


def _run_packaged_imports(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_packaged_imports", "scripts/check_packaged_imports.py")
    return mod.run_check(
        root, tracked=index.tracked_py(), read_text=index.file_text_strict, parse_ast=index.parse_ast_strict
    )


def _run_bootstrap_entries(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_bootstrap_entries", "scripts/check_bootstrap_entries.py")
    return mod.run_check(
        root, tracked=index.tracked_py(), read_text=index.file_text_strict, parse_ast=index.parse_ast_strict
    )


def _run_os_marker_fakes(root: Path, index: RepoIndex) -> tuple[int, str]:
    del index
    mod = _load_script(root, "_hermes_guard_os_marker_fakes", "scripts/ci/check_os_marker_fakes.py")
    return mod.run_check(root / "tests", root)


def _run_desktop_design_tokens(root: Path, index: RepoIndex) -> tuple[int, str]:
    del index
    mod = _load_script(root, "_hermes_guard_desktop_design_tokens", "scripts/check_desktop_design_tokens.py")
    return mod.run_check()


def _run_shims(root: Path, index: RepoIndex) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_shims", "scripts/move/generate_shims.py")
    return mod.run_check(tracked=index.tracked_py(), read_text=index.file_text_lossy, parse_ast=index.parse_ast)


IN_PROCESS_GUARDS: dict[str, Callable[[Path, RepoIndex], tuple[int, str]]] = {
    "footguns": _run_footguns,
    "detached-spawns": _run_detached_spawns,
    "install-root": _run_install_root,
    "backend-imports": _run_backend_imports,
    "config-writers": _run_config_writers,
    "config-readers": _run_config_readers,
    "profile-create-entry": _run_profile_create_entry,
    "tool-discovery": _run_tool_discovery,
    "packaged-imports": _run_packaged_imports,
    "bootstrap-entries": _run_bootstrap_entries,
    "os-marker-fakes": _run_os_marker_fakes,
    "desktop-design-tokens": _run_desktop_design_tokens,
    "shims": _run_shims,
}

# Heaviest guards first so multi-core pools fill all vCPUs at t=0 (LPT scheduling).
_COST_ORDER = (
    "footguns",
    "packaged-imports",
    "config-readers",
    "config-writers",
    "install-root",
    "backend-imports",
    "detached-spawns",
    "bootstrap-entries",
    "desktop-design-tokens",
    "os-marker-fakes",
    "shims",
    "profile-create-entry",
    "tool-discovery",
)
_COST_RANK = {name: i for i, name in enumerate(_COST_ORDER)}

_FORK_ROOT: Path | None = None
_FORK_INDEX: RepoIndex | None = None
_GUARD_TIMEOUT_S = 900.0


def _invoke_guard(name: str, root: Path, index: RepoIndex) -> tuple[int, str]:
    """Run one guard behind an error boundary matching subprocess failure isolation."""
    try:
        code, output = IN_PROCESS_GUARDS[name](root, index)
        return code, output.strip()
    except SystemExit as exc:
        if isinstance(exc.code, int):
            return exc.code, ""
        return 1, str(exc.code or "").strip()
    except Exception:  # health: allow BLE001 -- top-level guard boundary matching subprocess exit isolation
        return 1, traceback.format_exc().strip()


def _invoke_guard_bounded(name: str, root: Path, index: RepoIndex, deadline: float) -> tuple[int, str]:
    """Run one guard under an overall wall-clock ``deadline`` (mirrors subprocess/pool timeout)."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        return 1, f"guard '{name}' timed out after {_GUARD_TIMEOUT_S:g}s"
    box: list[tuple[int, str]] = []

    def _target() -> None:
        box.append(_invoke_guard(name, root, index))

    worker = threading.Thread(target=_target, name=f"guard-{name}", daemon=True)
    try:
        worker.start()
    except RuntimeError:
        return _invoke_guard(name, root, index)
    worker.join(timeout=remaining)
    if worker.is_alive() or not box:
        return 1, f"guard '{name}' timed out after {_GUARD_TIMEOUT_S:g}s"
    return box[0]


def _fork_worker(name: str) -> tuple[str, tuple[int, str]]:
    assert _FORK_ROOT is not None and _FORK_INDEX is not None
    return name, _invoke_guard(name, _FORK_ROOT, _FORK_INDEX)


def _available_cpus() -> int:
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            return len(os.sched_getaffinity(0)) or 1
        except OSError:
            pass
    return os.cpu_count() or 1


def _can_fork_parallel(count: int) -> bool:
    if count <= 1 or sys.platform == "win32" or _available_cpus() <= 1:
        return False
    # Never fork from a multi-threaded process (e.g. inside pytest or a threaded caller).
    if threading.active_count() > 1:
        return False
    return "fork" in multiprocessing.get_all_start_methods()


def run_guards(
    names: list[str],
    root: Path,
    *,
    on_started: Callable[[], None] | None = None,
) -> dict[str, tuple[int, str]]:
    """Run ``names`` (all in ``IN_PROCESS_GUARDS``) with a shared index, across CPUs when safe."""
    root = root.resolve()
    ordered = sorted(names, key=lambda n: _COST_RANK.get(n, len(_COST_ORDER)))
    # Forked workers share preloaded text, but each would retain its own private
    # tree for every parsed file until the worker exits.
    parallel = _can_fork_parallel(len(ordered))
    index = RepoIndex(root, cache_asts=not parallel)
    # Cached ASTs have no reference cycles; pausing cyclic GC avoids rescanning tens of
    # thousands of retained AST nodes across every strict guard (inherited by forked workers).
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        if parallel:
            # Warm tracked file list and non-test .py texts once before fork (shared via COW).
            # Preload is strictly an optimization: if git or filesystem reads fail (e.g. an unreadable
            # git index), reset to an empty index so independent guards still run and git-dependent
            # guards fail inside their own _invoke_guard() boundary.
            try:
                index.preload_non_test_py()
            except (OSError, subprocess.SubprocessError, RuntimeError):
                index = RepoIndex(root, cache_asts=False)
            global _FORK_ROOT, _FORK_INDEX
            _FORK_ROOT, _FORK_INDEX = root, index
            workers = min(len(ordered), _available_cpus())
            ctx = multiprocessing.get_context("fork")
            try:
                with ctx.Pool(processes=workers) as pool:
                    async_res = pool.map_async(_fork_worker, ordered, chunksize=1)
                    if on_started is not None:
                        on_started()
                    pairs = async_res.get(timeout=_GUARD_TIMEOUT_S)
            finally:
                _FORK_ROOT, _FORK_INDEX = None, None
            by_name = dict(pairs)
            return {name: by_name[name] for name in names}
        if on_started is not None:
            on_started()
        deadline = time.monotonic() + _GUARD_TIMEOUT_S
        out: dict[str, tuple[int, str]] = {}
        for name in ordered:
            out[name] = _invoke_guard_bounded(name, root, index, deadline)
        return {name: out[name] for name in names}
    finally:
        if gc_was_enabled:
            gc.enable()


SCOPED_PY_GUARD_SCRIPTS: dict[str, str] = {
    "config-writers": "scripts/check_config_yaml_writers.py",
    "config-readers": "scripts/check_config_yaml_readers.py",
    "profile-create-entry": "scripts/check_profile_create_entry.py",
    "install-root": "scripts/install_root_lint.py",
    "packaged-imports": "scripts/check_packaged_imports.py",
    "backend-imports": "scripts/ci/check_backend_imports.py",
    "lazy-deps": "scripts/ci/check_lazy_deps_imports.py",
    "shims": "scripts/move/generate_shims.py",
}


def _in_trees(rel: str, trees: tuple[str, ...], *, skip_parts: frozenset[str]) -> bool:
    parts = Path(rel).parts
    if skip_parts.intersection(parts[:-1]):
        return False
    return any(rel == tree or rel.startswith(tree + "/") for tree in trees)


def _run_scoped_config_writers(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_config_writers", SCOPED_PY_GUARD_SCRIPTS["config-writers"])
    trees = tuple(mod.current_path(t) for t in mod.DEFAULT_TREES)
    scoped = [f for f in files if _in_trees(f, trees, skip_parts=frozenset({"node_modules"}))]
    if not scoped:
        return 0, ""
    return mod.run_check(scoped, read_text=index.file_text_strict, parse_ast=index.parse_ast)


def _run_scoped_config_readers(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_config_readers", SCOPED_PY_GUARD_SCRIPTS["config-readers"])
    trees = tuple(mod.current_path(t) for t in mod.DEFAULT_TREES)
    scoped = [f for f in files if _in_trees(f, trees, skip_parts=frozenset({"node_modules", "tests"}))]
    if not scoped:
        return 0, ""
    return mod.run_check(scoped, read_text=index.file_text_strict, parse_ast=index.parse_ast)


def _run_scoped_profile_create_entry(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_profile_create_entry", SCOPED_PY_GUARD_SCRIPTS["profile-create-entry"])
    scoped = []
    for rel in files:
        parts = Path(rel).parts
        parents = parts[:-1]
        if any(d.startswith(".") or d in mod.SKIP_ANY for d in parents):
            continue
        if parents and parents[0] in mod.SKIP_TOP:
            continue
        scoped.append(rel)
    if not scoped:
        return 0, ""
    return mod.run_check(scoped, read_text=index.file_text_strict, parse_ast=index.parse_ast)


def _run_scoped_install_root(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_install_root", SCOPED_PY_GUARD_SCRIPTS["install-root"])
    return mod.run_check(root, paths=files, read_text=index.file_text_strict, parse_ast=index.parse_ast_strict)


def _run_scoped_packaged_imports(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_packaged_imports", SCOPED_PY_GUARD_SCRIPTS["packaged-imports"])
    return mod.run_check(
        root,
        tracked=index.tracked_py(),
        only_files=files,
        read_text=index.file_text_strict,
        parse_ast=index.parse_ast_strict,
    )


def _run_scoped_backend_imports(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_backend_imports", SCOPED_PY_GUARD_SCRIPTS["backend-imports"])
    return mod.run_check(root, paths=files, read_text=index.file_text, parse_ast=index.parse_ast)


def _run_scoped_lazy_deps(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    mod = _load_script(root, "_hermes_guard_lazy_deps", SCOPED_PY_GUARD_SCRIPTS["lazy-deps"])
    return mod.run_check(root, paths=files, read_text=index.file_text_strict, parse_ast=index.parse_ast_strict)


def _run_scoped_shims(root: Path, index: RepoIndex, files: list[str]) -> tuple[int, str]:
    # The generated files, strays and startup list are still judged whole; only the old-name
    # import scan (most of the cost) is limited to the changed files.
    mod = _load_script(root, "_hermes_guard_shims", SCOPED_PY_GUARD_SCRIPTS["shims"])
    return mod.run_check(tracked=files, read_text=index.file_text_lossy, parse_ast=index.parse_ast)


_SCOPED_PY_GUARDS: dict[str, Callable[[Path, RepoIndex, list[str]], tuple[int, str]]] = {
    "config-writers": _run_scoped_config_writers,
    "config-readers": _run_scoped_config_readers,
    "profile-create-entry": _run_scoped_profile_create_entry,
    "install-root": _run_scoped_install_root,
    "packaged-imports": _run_scoped_packaged_imports,
    "backend-imports": _run_scoped_backend_imports,
    "lazy-deps": _run_scoped_lazy_deps,
    "shims": _run_scoped_shims,
}


def run_scoped_py_guards(
    names: list[str],
    root: Path,
    files: list[str],
) -> dict[str, tuple[int, str]]:
    """Run path-scoped Python guards on ``files`` with one shared ``RepoIndex``."""
    root = root.resolve()
    existing = sorted({f.replace("\\", "/") for f in files if (root / f).is_file()})
    index = RepoIndex(root)
    results: dict[str, tuple[int, str]] = {}
    for name in names:
        fn = _SCOPED_PY_GUARDS.get(name)
        script_rel = SCOPED_PY_GUARD_SCRIPTS.get(name)
        # shims judges its generated files and strays whatever changed (a deletion, an asset).
        if not existing and name != "shims":
            results[name] = (0, "")
            continue
        if fn is None or script_rel is None or not (root / script_rel).is_file():
            results[name] = (0, "")
            continue
        try:
            code, output = fn(root, index, existing)
            results[name] = (code, output.strip())
        except SystemExit as exc:
            if isinstance(exc.code, int):
                results[name] = (exc.code, "")
            else:
                results[name] = (1, str(exc.code or "").strip())
        except Exception:  # health: allow BLE001 -- top-level guard boundary matching subprocess exit isolation
            results[name] = (1, traceback.format_exc().strip())
    return results


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run path-scoped Python guards with a shared RepoIndex.")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--only", required=True, help="comma-separated scoped guard names")
    parser.add_argument("files", nargs="*", help="repo-relative Python files to check")
    args = parser.parse_args(argv)
    names = [n.strip() for n in args.only.split(",") if n.strip()]
    unknown = sorted(set(names) - set(_SCOPED_PY_GUARDS))
    if unknown:
        parser.error(f"unknown scoped guard(s): {', '.join(unknown)}")
    results = run_scoped_py_guards(names, args.root, args.files)
    exit_code = 0
    for name, (code, output) in results.items():
        if code != 0:
            exit_code = max(exit_code, code)
            print(f"=== {name} (failed) ===")
            if output:
                print(output)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(_cli())
