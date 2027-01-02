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


_CHECKOUT_ROOT = Path(__file__).resolve().parent.parent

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
    _CHECKOUT_ROOT,
})
# The same prefixes as plain strings for the check() fast path. PurePath comparison folds case on
# Windows; ``os.path.normcase`` (identity on POSIX) reproduces that for string compares. Prefixes
# resolve once at import, as before: they are fixed for the process lifetime.
_normcase = os.path.normcase
_INTERPRETER_PREFIX_STRS = tuple(_normcase(os.fspath(p)) for p in _INTERPRETER_PREFIXES)


def _checkout_payload_manifests(checkout_root: Path) -> tuple[str, ...]:
    """Normalized paths for ``<checkout-parent>/manifest.json``, which
    ``pm.environments._payload_manifest`` probes on every import of ``hermes_bootstrap``.

    Resolves the parent directory rather than ``manifest.json`` itself so a symlinked
    ``manifest.json`` pointing at another guarded file is still refused.
    """
    parent = checkout_root.parent
    return tuple(sorted({
        _normcase(os.path.join(os.path.abspath(parent), "manifest.json")),
        _normcase(os.path.join(os.path.realpath(parent), "manifest.json")),
    }))


def _checkout_git_dirs(checkout_root: Path) -> tuple[str, ...]:
    """Normalized paths for a linked worktree's git dir (``<main>/.git/worktrees/<name>``),
    or ``()`` for a normal checkout whose ``.git`` directory already sits inside it."""
    dot_git = checkout_root / ".git"
    if not dot_git.is_file():
        return ()
    try:
        text = dot_git.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ()
    if not text.startswith("gitdir:"):
        return ()
    target = text[len("gitdir:"):].strip()
    if not target:
        return ()
    raw = checkout_root / target
    return tuple(sorted({
        _normcase(os.path.abspath(raw)),
        _normcase(os.path.realpath(raw)),
    }))


_CHECKOUT_PAYLOAD_MANIFEST_STRS = _checkout_payload_manifests(_CHECKOUT_ROOT)
_CHECKOUT_GIT_DIR_STRS = _checkout_git_dirs(_CHECKOUT_ROOT)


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


class HomeIOGuard:
    def __init__(self, roots, installed_apps=lambda: (), *, checkout_root: Path | None = None):
        self.roots = roots
        # The machine's installed desktop app (``packaged_gui_app_paths()`` before any test ran):
        # deleting, replacing or writing into it is refused. Reads stay allowed: several update
        # paths only probe it.
        self.installed_apps = installed_apps
        self.checking = threading.local()
        self.directories: dict[int, Path] = {}
        if checkout_root is None:
            self._interpreter_prefixes = _INTERPRETER_PREFIX_STRS
            self._checkout_manifests = _CHECKOUT_PAYLOAD_MANIFEST_STRS
            self._checkout_git_dirs = _CHECKOUT_GIT_DIR_STRS
        else:
            extra = {
                _normcase(os.path.abspath(checkout_root)),
                _normcase(os.path.realpath(checkout_root)),
            }
            self._interpreter_prefixes = tuple(dict.fromkeys((*_INTERPRETER_PREFIX_STRS, *sorted(extra))))
            self._checkout_manifests = _checkout_payload_manifests(checkout_root)
            self._checkout_git_dirs = _checkout_git_dirs(checkout_root)

    def _is_checkout_probe(self, path: str, *, metadata: bool) -> bool:
        if path in self._checkout_manifests:
            return True
        return any(
            _within(path, git_dir) or (metadata and _contains(path, git_dir))
            for git_dir in self._checkout_git_dirs
        )

    def _allowed_checkout_probe(self, absolute: str, resolved: str | None, *, metadata: bool,
                                writes: bool) -> bool:
        """Allow non-mutating import-time probes of this checkout's own layout (#181162):
        ``<checkout-parent>/manifest.json`` (payload detection when installed under ``$HERMES_HOME``)
        and a linked worktree's ``<git-dir>`` (interrupted-pull marker lookup). Writes and symlinks
        pointing to other files inside a guarded root stay refused."""
        if writes or not self._is_checkout_probe(absolute, metadata=metadata):
            return False
        target = _normcase(os.path.realpath(absolute)) if resolved is None else resolved
        return self._is_checkout_probe(target, metadata=metadata)

    def check(self, value, *, dir_fd=None, metadata=False, destructive=False, writes=False):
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
            resolved = self._refuse_installed_app_change(value, absolute) if destructive else None
            roots = tuple(_normcase(os.fspath(r)) for r in self.roots())
            # Resolving the root itself (get_default_hermes_root's relative_to
            # probe) reads no state; only its contents are guarded.
            if metadata and absolute in roots:
                return
            # ``shutil.which`` stats/accesses ``<PATH entry>/<name>``, and command resolution
            # realpath()s the entry itself (is it a Hermes-managed bin dir?), which lstats each of
            # its ancestors. A developer shell puts PM's tool store (~/.hermes/tools/...) on PATH;
            # probing there is command lookup, not reading Hermes state. CI has no such entries.
            if metadata:
                path = os.environ.get("PATH", "")
                cwd = os.getcwd() if self._relative_path_entries(path) else None
                entries = self._path_entries(path, cwd)
                if os.path.dirname(absolute) in entries or any(_contains(absolute, entry) for entry in entries):
                    return
            # The interpreter's own installation (a PM-managed python under ~/.hermes/tools):
            # stdlib source reads (linecache, traceback) are not Hermes state either, nor is
            # realpath() walking up through its ancestors.
            if (any(_within(absolute, p) or (metadata and _contains(absolute, p))
                    for p in self._interpreter_prefixes)
                    or self._allowed_checkout_probe(absolute, resolved, metadata=metadata,
                                                    writes=destructive or writes)):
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
            for prefix in self._interpreter_prefixes:
                if _within(resolved, prefix):
                    return
            for root in roots:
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
        def wrap(module, name, parameters, *, metadata=False, destructive=False, writes=False):
            original = getattr(module, name)

            @wraps(original)
            def guarded(*args, **kwargs):
                for index, (parameter, descriptor) in enumerate(parameters):
                    value = args[index] if index < len(args) else kwargs.get(parameter)
                    self.check(value, dir_fd=kwargs.get(descriptor) if descriptor else None, metadata=metadata,
                               destructive=destructive(args, kwargs) if callable(destructive) else destructive,
                               writes=writes(args, kwargs) if callable(writes) else writes)
                return original(*args, **kwargs)

            monkeypatch.setattr(module, name, guarded)
            if module is os:
                # shutil.copystat / copytree pick the stat/chmod/utime variant by identity (``fn in
                # os.supports_follow_symlinks``); a wrapper absent from those sets degrades copystat to
                # a no-op returning None and every ``copy2(follow_symlinks=False)`` dies on ``.st_mode``.
                for attr in ("supports_dir_fd", "supports_effective_ids", "supports_fd",
                             "supports_follow_symlinks"):
                    capable = getattr(os, attr, None)
                    if isinstance(capable, set) and original in capable:
                        monkeypatch.setattr(os, attr, capable | {guarded})

        def open_writes(args, kwargs):
            mode = args[1] if len(args) > 1 else kwargs.get("mode", "r")
            return any(flag in mode for flag in "wax+")

        for module in (builtins, io):
            wrap(module, "open", (("file", None),), destructive=open_writes)
        for name in ("mkdir", "unlink", "remove", "rmdir", "chmod", "utime"):
            wrap(os, name, (("path", "dir_fd"),), destructive=name != "mkdir", writes=True)
        for name in ("stat", "lstat", "readlink", "access"):
            wrap(os, name, (("path", "dir_fd"),), metadata=True)
        for name in ("makedirs", "listdir", "scandir"):
            wrap(os, name, (("name" if name == "makedirs" else "path", None),), writes=name == "makedirs")
        for name in ("rename", "replace"):
            wrap(os, name, (("src", "src_dir_fd"), ("dst", "dst_dir_fd")), destructive=True)
        wrap(shutil, "rmtree", (("path", "dir_fd"),), destructive=True)
        wrap(sqlite3, "connect", (("database", None),), writes=True)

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
