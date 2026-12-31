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


_normcase = os.path.normcase


def _pm_generation_dirs(prefixes) -> set[Path]:
    """The PM generation dir (``<installs>/<key>/{environments,test-environment}/<gen>``) around
    each prefix that is a generation's ``venv``."""
    found = set()
    for prefix in prefixes:
        venv = Path(prefix).resolve()
        if venv.name in ("venv", ".venv") and venv.parent.parent.name in ("environments", "test-environment"):
            found.add(venv.parent)
    return found


def _payload_manifest_paths() -> set[Path]:
    """The sealed-payload manifest PM probes BESIDE the checkout.

    ``pm.environments._payload_manifest`` reads ``<checkout>/../manifest.json``
    (and ``<checkout>/manifest.json``) to decide whether the tree is a sealed
    payload. The default install checks the repo out INSIDE the home
    (``INSTALL_DIR=$HERMES_HOME/hermes-agent``), so on that layout the checkout's
    PARENT is the home itself and the probe lands on ``$HERMES_HOME/manifest.json``
    -- which this guard refuses, failing every test that reaches a PM entry point
    (``pm.paths.store_root`` -> ``pm.environments.store_root`` -> the probe).

    That read is the payload lookup itself, not Hermes state: the manifest
    carries the payload's paths, and by contract a manifest that does not name
    this tree reads as "not a payload" rather than an error. Only these two
    files are exempt; every other path under the home stays guarded.
    """
    checkout = Path(__file__).resolve().parent.parent
    return {checkout.parent / "manifest.json", checkout / "manifest.json"}


def _pm_install_stamp_paths() -> set[Path]:
    """The install stamps PM probes while it resolves the store.

    ``pm.environments.store_root`` walks the checkout's ANCESTORS looking for the
    install stamp that names the store (``install_stamp_path(directory)`` for the tree
    and each of its parents). On a default install the checkout's parent IS the home
    (``INSTALL_DIR=$HERMES_HOME/hermes-agent``), so the walk probes
    ``$HERMES_HOME/install-stamp.json`` -- which this guard refuses, failing every test
    that resolves a store.

    A stamp is install metadata (what was installed, by which build), not Hermes state:
    it names no account action. Ask PM where the stamps are rather than guessing a
    layout. Only the stamps on the checkout's own ancestor chain are exempt; every
    other path under the home stays guarded.
    """
    paths: set[Path] = set()
    try:
        from pm.paths import install_stamp_path, repo_root
    except Exception:  # a checkout without PM must not break the guard
        return paths
    try:
        root = Path(repo_root()).resolve()
    except Exception:
        return paths
    for directory in (root, *root.parents):
        try:
            stamp = Path(install_stamp_path(directory))
        except Exception:
            continue
        for candidate in (stamp, stamp.resolve()):
            paths.add(candidate)
    return paths


def _pm_install_state_paths() -> set[Path]:
    """The install-state facts PM reads to learn what it installed.

    Two different lookups land here. ``pm.paths.facts_path`` / ``runtime_facts_path``
    are the records of the installed tools (names, versions, digests, env), read on
    ordinary entry points -- ``pm.install._facts`` is consulted while resolving the
    active interpreter -- so a test that touches PM at all reads them.

    ``pm.environments.owning_home_root`` names the root that installed this checkout
    by checking ``<root>/installs/<install_key>/facts.json`` under the checkout's PARENT
    and under the platform default home. On a default install the checkout sits INSIDE
    the home, so that probe lands on the home's own install state.

    These are install state, not user state: they name tools and their digests, never
    anything the account did. Ask PM where they are rather than guessing a layout.
    """
    paths: set[Path] = set()
    try:
        from hermes_constants import _get_platform_default_hermes_home
        from pm.environments import install_key
        from pm.paths import facts_path, repo_root, runtime_facts_path
    except Exception:  # a checkout without PM must not break the guard
        return paths
    for resolver in (facts_path, runtime_facts_path):
        try:
            paths.add(Path(resolver()))
        except Exception:
            continue
    try:
        root = Path(repo_root()).resolve()
        key = str(install_key(root))
    except Exception:
        return paths
    candidates = [root.parent]
    try:
        candidates.append(Path(_get_platform_default_hermes_home()))
    except Exception:
        pass
    for candidate in dict.fromkeys(candidates):
        paths.add(candidate / "installs" / key / "facts.json")
    return paths


def _pm_probe_dirs(paths) -> set[str]:
    """The directories PM's own path resolution stats on the way to a probe file.

    ``Path.resolve`` realpath()s each component of a probe, so the guard sees the
    probe's parent directories as metadata reads too. They are the lookup's own
    path walk, not state.
    """
    dirs: set[str] = set()
    for path in paths:
        try:
            for parent in Path(path).parents:
                dirs.add(_normcase(os.fspath(parent)))
        except Exception:
            continue
    return dirs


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
_INTERPRETER_PREFIX_STRS = tuple(os.path.normcase(os.fspath(p)) for p in _INTERPRETER_PREFIXES)
# The payload manifest PM probes beside the checkout, and the install-state files PM reads
# to learn what it installed. Exempt from READS only: writing any of them is still Hermes
# state, and stays refused.
_PM_PROBE_PATHS = _payload_manifest_paths() | _pm_install_state_paths() | _pm_install_stamp_paths()
_PM_PROBE_STRS = tuple(_normcase(os.fspath(p)) for p in _PM_PROBE_PATHS)
# The directories those probes sit in: PM's path resolution stats them on the way in.
_PM_PROBE_DIR_STRS = _pm_probe_dirs(_PM_PROBE_PATHS)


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
    def __init__(self, roots, installed_apps=lambda: ()):
        self.roots = roots
        # The machine's installed desktop app (``packaged_gui_app_paths()`` before any test ran):
        # deleting, replacing or writing into it is refused. Reads stay allowed: several update
        # paths only probe it.
        self.installed_apps = installed_apps
        self.checking = threading.local()
        self.directories: dict[int, Path] = {}

    @staticmethod
    def _read_exempt(path: str, *, metadata: bool, destructive: bool) -> bool:
        """True when touching this path is not I/O against Hermes state.

        The interpreter's own installation (a PM-managed python under ~/.hermes/tools) is
        not Hermes state: stdlib source reads (linecache, traceback) are not either, nor is
        realpath() walking up through its ancestors.

        So are the files PM PROBES to resolve the payload and the store: the sealed-payload
        manifest beside the checkout, the install stamps on the checkout's ancestor chain,
        and the install-state facts (see _payload_manifest_paths, _pm_install_stamp_paths,
        _pm_install_state_paths). Those READS are the lookup itself.

        Reads only: writing any of them is still Hermes state, and stays refused.
        """
        for prefix in _INTERPRETER_PREFIX_STRS:
            if _within(path, prefix) or (metadata and _contains(path, prefix)):
                return True
        if destructive:
            return False
        if path in _PM_PROBE_STRS:
            return True
        return metadata and path in _PM_PROBE_DIR_STRS

    @staticmethod
    def _resolved_exempt(path: str, *, destructive: bool) -> bool:
        """True when this RESOLVED path is not I/O against Hermes state.

        A fixture symlink to the running interpreter resolves into its installation, and a
        symlinked checkout's parent resolves to the real home -- where the same PM probes
        are still the lookup.
        """
        for prefix in _INTERPRETER_PREFIX_STRS:
            if _within(path, prefix):
                return True
        if destructive:
            return False
        return path in _PM_PROBE_STRS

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
            # realpath() walking up through its ancestors. The files PM PROBES to resolve the
            # payload and the store are the lookup itself, not a read of Hermes state.
            if self._read_exempt(absolute, metadata=metadata, destructive=destructive):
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
            # A fixture symlink to the running interpreter resolves into its installation,
            # and a symlinked checkout's parent resolves to the real home: the same reads
            # are still the lookup.
            if self._resolved_exempt(resolved, destructive=destructive):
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
