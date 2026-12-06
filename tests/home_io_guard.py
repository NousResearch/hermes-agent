"""Guard Python filesystem calls in tests, not arbitrary native/subprocess I/O."""
from __future__ import annotations

import builtins
from functools import lru_cache, wraps
import io
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import threading


def _pm_generation_dirs(prefixes) -> set[Path]:
    """The PM generation dir (``<installs>/<key>/{environments,test-environment}/<gen>``) around
    each prefix that is a generation's ``venv``."""
    found = set()
    for prefix in prefixes:
        venv = Path(prefix).resolve()
        if venv.name in ("venv", ".venv") and venv.parent.parent.name in ("environments", "test-environment"):
            found.add(venv.parent)
    return found


_INTERPRETER_PREFIXES = tuple({
    Path(p).resolve() for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)
} | {
    # A PM-activated developer shell runs sys.prefix's python against a dependency generation
    # whose site-packages sits under the (real) Hermes home; third-party imports from it are the
    # interpreter's installation, not Hermes state.
    Path(p).resolve() for p in sys.path if p and Path(p).name in ("site-packages", "dist-packages")
} | {
    # scripts/run_tests.sh runs a PM generation venv (<installs>/<key>/{environments,test-environment}
    # /<gen>/venv) that sits under the home whenever HOME is the run's fake home. The generation dir
    # around the venv is that interpreter's installation too: `hermes update` probes
    # <venv>/../hermes_cli/main.py to find the checkout owning its venv (update_owning_install).
    *_pm_generation_dirs((sys.prefix, sys.exec_prefix)),
} | {
    # The default install checks the repo out INSIDE the home (install.sh:
    # INSTALL_DIR=$HERMES_HOME/hermes-agent). Reading test data, sources for tracebacks, or the
    # checkout's own .venv is not Hermes state; without this every run from a default install
    # trips on its first traceback.
    Path(__file__).resolve().parent.parent,
})
# The same prefixes as plain strings for the check() fast path. PurePath comparison folds case on
# Windows; ``os.path.normcase`` (identity on POSIX) reproduces that for string compares. Prefixes
# resolve once at import, as before: they are fixed for the process lifetime.
_normcase = os.path.normcase
_INTERPRETER_PREFIX_STRS = tuple(_normcase(os.fspath(p)) for p in _INTERPRETER_PREFIXES)


def _within(path: str, prefix: str) -> bool:
    """``Path(path).is_relative_to(prefix)`` for two normalized, case-folded absolute strings."""
    if path == prefix:
        return True
    return path.startswith(prefix) if prefix == os.sep else path.startswith(prefix + os.sep)


def _contains(path: str, prefix: str) -> bool:
    """``Path(prefix).is_relative_to(path)``: *path* is *prefix* or one of its ancestors."""
    if path == prefix:
        return True
    return prefix.startswith(path) if path == os.sep else prefix.startswith(path + os.sep)


def _interpreter_installation(path: str, *, metadata: bool) -> bool:
    """True when *path* is inside the running interpreter's own installation.

    Stdlib source reads (linecache, traceback) are not Hermes state, nor is the
    ``realpath()`` walk up through its ancestors (``metadata`` only).
    """
    return any(
        _within(path, prefix) or (metadata and _contains(path, prefix))
        for prefix in _INTERPRETER_PREFIX_STRS
    )


# Packages that ENUMERATE system state: psutil's ``Process.open_files`` stats every path a
# process holds before returning it, and the state.db holder scan built on it resolves each
# candidate to compare inode identity. Their metadata probes are inspection, not the test
# reaching into state; reads and writes stay refused regardless.
_INSPECTION_MODULES = frozenset({"psutil", "persistence.sqlite._state.holders"})


def _called_from_inspection_package() -> bool:
    """True when the guarded call sits inside a package that enumerates system state."""
    frame = sys._getframe(1)
    while frame is not None:
        if str(frame.f_globals.get("__name__", "")) in _INSPECTION_MODULES:
            return True
        frame = frame.f_back
    return False


def _worktree_main_checkout() -> str | None:
    """The MAIN checkout's root when this checkout is a git worktree, else ``None``.

    A worktree keeps its git admin dir INSIDE the main checkout
    (``<main>/.git/worktrees/<name>``), so resolving the worktree's own git dir
    lstats its way up through ``<main>``. That is a component walk, not a read of
    Hermes state - but for the default install (``INSTALL_DIR=$HERMES_HOME/hermes-agent``)
    ``<main>`` IS the real home, and every such resolve trips this guard.
    Ancestor probes only: files inside the main checkout stay guarded.
    """
    here = Path(__file__).resolve().parent.parent
    try:
        pointer = here / ".git"
        if not pointer.is_file():
            return None
        text = pointer.read_text(encoding="utf-8", errors="replace").strip()
        if not text.startswith("gitdir:"):
            return None
        admin = Path(text.split(":", 1)[1].strip())
        # <main>/.git/worktrees/<name> -> <main>
        if admin.parent.parent.name != ".git":
            return None
        return _normcase(os.path.abspath(os.fspath(admin.parent.parent.parent)))
    except Exception:
        return None


_GIT_ADMIN_MAIN_STRS = tuple(
    p for p in (_worktree_main_checkout(),) if p
)


def _git_admin_metadata_path(path: str) -> bool:
    """True when a metadata-only probe of *path* is a git-admin component walk.

    Covers the ancestors of the main checkout (the ``realpath`` walk upward), the
    checkout root itself, and anything under its ``.git`` admin dir. A file that
    is real Hermes state - ``<main>/config.yaml`` and friends - stays guarded.
    """
    return any(
        _contains(path, main) or _git_admin_path(path) for main in _GIT_ADMIN_MAIN_STRS
    )


def _git_admin_path(path: str) -> bool:
    """True for ANY access under the main checkout's git ADMIN dir.

    ``<main>/.git/worktrees/<name>/commondir`` is read, not statted, when the update
    channel resolves a worktree's common dir - and it is git metadata either way, never
    Hermes state. The checkout's working tree stays guarded.
    """
    return any(_within(path, main + os.sep + ".git") for main in _GIT_ADMIN_MAIN_STRS)


def _git_admin_exempt(path: str, *, metadata: bool) -> bool:
    """True when *path* is the main checkout's git admin dir, or a component walk up to it.

    Git metadata (``commondir``, ``gitdir``, refs) under the main checkout's admin dir is
    read whenever a worktree resolves its common dir; it is never Hermes state either.
    The upward ``realpath`` walk is metadata-only, so it needs ``metadata``.
    """
    return _git_admin_path(path) or (metadata and _git_admin_metadata_path(path))


class HomeIOGuard:
    def __init__(self, roots, installed_apps=lambda: ()):
        self.roots = roots
        # The machine's installed desktop app (``packaged_gui_app_paths()`` before any test ran):
        # deleting, replacing or writing into it is refused. Reads stay allowed: several update
        # paths only probe it.
        self.installed_apps = installed_apps
        self.checking = threading.local()
        self.directories: dict[int, Path] = {}

    def check(self, value, *, dir_fd=None, metadata=False, destructive=False):
        if value is None or isinstance(value, int) or getattr(self.checking, "active", False):
            return
        self.checking.active = True
        try:
            candidate = os.fsdecode(value)
            if candidate.startswith("~"):
                # A test may have patched Path.expanduser to fail; the guard must not
                # turn that into its own crash — the unexpanded path is checked instead.
                try:
                    candidate = os.fspath(Path(candidate).expanduser())
                except Exception:
                    pass
            if dir_fd is not None and not os.path.isabs(candidate):
                parent = self.directories.get(dir_fd)
                if parent is None:
                    raise AssertionError("TEST BUG: untracked dir_fd in guarded filesystem I/O")
                candidate = os.path.join(os.fspath(parent), candidate)
            absolute = _normcase(os.path.abspath(candidate))
            # /proc/<pid>/fd/N is descriptor inspection (deleted-WAL holder scans stat the magic
            # link to compare inode identity); resolving it names whatever file that fd holds,
            # which is not I/O against the home.
            if metadata and (absolute == "/proc" or absolute.startswith("/proc" + os.sep)):
                return
            if metadata and _called_from_inspection_package():
                return
            resolved = self._refuse_installed_app_change(value, absolute) if destructive else None
            roots = tuple(_normcase(os.fspath(r)) for r in self.roots())
            # Resolving the root itself (get_default_hermes_root's relative_to
            # probe) reads no state; only its contents are guarded.
            if metadata and absolute in roots:
                return
            if metadata and self._path_lookup_metadata(absolute):
                return
            # The interpreter's own installation (a PM-managed python under ~/.hermes/tools):
            # stdlib source reads (linecache, traceback) are not Hermes state either, nor is
            # realpath() walking up through its ancestors.
            if _interpreter_installation(absolute, metadata=metadata):
                return
            if _git_admin_exempt(absolute, metadata=metadata):
                return
            # Check the lexical path first: resolving must not probe a protected
            # tree merely to decide that the original path was forbidden.
            for root in roots:
                if _within(absolute, root):
                    self.refuse(value)
            if resolved is None:
                resolved = _normcase(os.path.realpath(absolute))
            if metadata and resolved in roots:
                return
            # A fixture symlink to the running interpreter resolves into its installation.
            if _interpreter_installation(resolved, metadata=False):
                return
            for root in roots:
                if _git_admin_exempt(resolved, metadata=metadata):
                    return
                if _within(resolved, root):
                    self.refuse(value)
        finally:
            self.checking.active = False

    def _refuse_installed_app_change(self, value, absolute):
        """Fail on a change to an installed app (already normalized, literal and resolved);
        returns the resolved path so check() does not resolve it again, or None."""
        apps = self.installed_apps()
        if not apps:
            return None
        resolved = _normcase(os.path.realpath(absolute))
        for app in apps:
            if _within(absolute, app) or _within(resolved, app):
                import pytest
                # pytest.fail, not AssertionError: removal helpers catch Exception and would log
                # the refusal as a warning while the test passed.
                pytest.fail(f"TEST BUG: changing the REAL installed Hermes desktop app: {value}\n"
                            "Stub hermes_cli.gui_uninstall.packaged_gui_app_paths to a temporary path.")
        return resolved

    @staticmethod
    def refuse(value):
        raise AssertionError(
            f"TEST BUG: file I/O against the REAL hermes home: {value}\n"
            "Use the isolated HERMES_HOME or a temporary fixture instead."
        )

    def _path_lookup_metadata(self, absolute: str) -> bool:
        """True when a metadata probe of *absolute* is ``shutil.which`` testing a PATH entry.

        ``shutil.which`` stats/accesses ``<PATH entry>/<name>``, and command resolution
        realpath()s the entry itself (is it a Hermes-managed bin dir?), which lstats each of
        its ancestors. A developer shell puts PM's tool store (~/.hermes/tools/...) on PATH;
        probing there is command lookup, not reading Hermes state. CI has no such entries.
        """
        path = os.environ.get("PATH", "")
        cwd = os.getcwd() if self._relative_path_entries(path) else None
        entries = self._path_entries(path, cwd)
        return os.path.dirname(absolute) in entries or any(
            _contains(absolute, entry) for entry in entries
        )

    @staticmethod
    @lru_cache(maxsize=8)
    def _relative_path_entries(path: str) -> bool:
        return any(entry and not os.path.isabs(entry) for entry in path.split(os.pathsep))

    @staticmethod
    @lru_cache(maxsize=8)
    def _path_entries(path: str, cwd: str | None):
        # Relative PATH entries change meaning after chdir; absolute ones need no cwd.
        return frozenset(
            _normcase(os.path.normpath(os.path.join(cwd or "", entry)))
            for entry in path.split(os.pathsep) if entry
        )

    def install(self, monkeypatch):
        def wrap(module, name, parameters, *, metadata=False, destructive=False):
            original = getattr(module, name)

            @wraps(original)
            def guarded(*args, **kwargs):
                for index, (parameter, descriptor) in enumerate(parameters):
                    value = args[index] if index < len(args) else kwargs.get(parameter)
                    self.check(value, dir_fd=kwargs.get(descriptor) if descriptor else None, metadata=metadata,
                               destructive=destructive(args, kwargs) if callable(destructive) else destructive)
                return original(*args, **kwargs)

            monkeypatch.setattr(module, name, guarded)

        def open_writes(args, kwargs):
            mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
            return any(flag in mode for flag in "wax+")

        for module in (builtins, io):
            wrap(module, "open", (("file", None),), destructive=open_writes)
        for name in ("mkdir", "unlink", "remove", "rmdir", "chmod", "utime"):
            wrap(os, name, (("path", "dir_fd"),), destructive=name != "mkdir")
        for name in ("stat", "lstat", "readlink", "access"):
            wrap(os, name, (("path", "dir_fd"),), metadata=True)
        for name in ("makedirs", "listdir", "scandir"):
            wrap(os, name, (("name" if name == "makedirs" else "path", None),))
        for name in ("rename", "replace"):
            wrap(os, name, (("src", "src_dir_fd"), ("dst", "dst_dir_fd")), destructive=True)
        wrap(shutil, "rmtree", (("path", "dir_fd"),), destructive=True)
        wrap(sqlite3, "connect", (("database", None),))

        original_open, original_close = os.open, os.close

        @wraps(original_open)
        def guarded_open(path, flags, *args, **kwargs):
            self.check(path, dir_fd=kwargs.get("dir_fd"), destructive=bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC)))
            fd = original_open(path, flags, *args, **kwargs)
            candidate = Path(os.fsdecode(path))
            if kwargs.get("dir_fd") is not None and not candidate.is_absolute():
                candidate = self.directories[kwargs["dir_fd"]] / candidate
            self.directories[fd] = candidate.absolute()
            return fd

        @wraps(original_close)
        def guarded_close(fd):
            # Forget the old owner before close releases the number for reuse
            # by another thread's open; afterwards we could erase its mapping.
            self.directories.pop(fd, None)
            return original_close(fd)

        monkeypatch.setattr(os, "open", guarded_open)
        monkeypatch.setattr(os, "close", guarded_close)
