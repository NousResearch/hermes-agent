"""Guard Python filesystem calls in tests, not arbitrary native/subprocess I/O."""
from __future__ import annotations

import builtins
from functools import lru_cache, wraps
import io
import os
from pathlib import Path
import shutil
import sqlite3
import stat
import sys
import threading
from urllib.parse import parse_qs, unquote, urlparse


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
# The PM tool store is the ``tools`` directory holding the managed interpreter and its sibling
# sealed tools (ripgrep, node, ffmpeg, ...). It is install machinery, not Hermes user state, so
# reads of the tool binaries are exempt (the doctor PM-store probe hashes the launched ripgrep).
# Derived only from the real interpreter prefixes: a system python (``/usr``) adds nothing, and an
# arbitrary ``<root>/tools`` directory in a test is not the managed store and stays guarded.
_PM_TOOL_STORES = tuple({
    Path(p).resolve().parent
    for p in (sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix)
    if Path(p).resolve().parent.name == "tools"
})
_PM_TOOL_STORE_STRS = tuple(_normcase(os.fspath(p)) for p in _PM_TOOL_STORES)
# install.sh puts the default checkout INSIDE the home (INSTALL_DIR=$HERMES_HOME/hermes-agent), so
# pm's sealed-payload probe (pm/environments.py::_payload_manifest, reached from hermes_bootstrap at
# import time) reads `<checkout parent>/manifest.json` — i.e. a file directly under the guarded home —
# from every test that imports the bootstrap. That manifest is install metadata (pm's payload manifest,
# absent on a plain install and tolerated as such), not Hermes user state, so exactly that one
# read-only path is exempt. Everything else in the home stays refused: writes, removals, siblings, and
# any path this one is symlinked to.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PAYLOAD_MANIFEST_PROBE = _normcase(os.fspath(_REPO_ROOT.parent / "manifest.json"))


def _read_only_install_probe_allowed(absolute, *, metadata, content_read):
    """Whether one exempt install-machinery path admits *this* call: only the reads pm performs.

    Two kinds of probe share these terms. ``pm/environments.py::_payload_manifest`` resolves the
    manifest and reads it as text; pm's own install-state directory (``<root>/installs/<key>/``)
    holds the records ``owning_home_root`` and ``activate_dependencies`` read. So metadata probes
    (the stat/lstat/access that ``Path.resolve``, ``exists`` and ``is_file`` issue) and read-mode
    opens are exempt, and nothing else is. A directory is never exempt: ``S_ISREG`` fails, so
    listing or stat-ing the install-state directory itself stays guarded. A write, a removal, a directory entry created at that path, or a
    ``sqlite3.connect`` to it stays refused: a connection is read-write by default, so admitting
    it would turn a read-only carve-out into a write channel into whatever file the path names.

    Resolving is safe here and required for honesty — ``check()`` holds its own ``active``
    flag, so this lstat-free realpath does not re-enter the guard — and a symlink planted at
    that path resolves elsewhere and therefore stays guarded. A HARD link is not
    distinguishable by path at all, so the target must additionally be a regular file with a
    single link: hard-linking the user's real state database onto the exempt path would
    otherwise hand a test both its contents and, through ``sqlite3.connect``, a write into
    it. An absent file is the normal case on a plain install and stays allowed — pm reads
    both inside ``except (OSError, ValueError)`` / ``is_file()``.
    """
    if not (metadata or content_read):
        return False
    if _normcase(os.path.realpath(absolute)) != absolute:
        return False
    try:
        st = os.stat(absolute)
    except OSError:
        return True
    return stat.S_ISREG(st.st_mode) and st.st_nlink == 1


# pm keeps this checkout's own install machinery in ``<root>/installs/<key>/``: the selection record
# ``facts.json`` that ``owning_home_root`` probes (reached from ``store_root()`` on every spawn-path
# resolution once the checkout carries an install stamp), the ``publication.json`` journal
# ``activate_dependencies`` reads when a plugin publication failed to recover, the source-completion
# counters and the lock files. From a default install the candidate root IS the guarded home, so
# those reads are install machinery and not Hermes user state. Regular files directly inside that one
# directory — for the key of the checkout under test — are exempt on the manifest's terms. Everything
# else stays guarded: subdirectories (``leases/``, ``inputs/``, ``environments/``), every sibling
# generation, and every write.
_INSTALL_STATE_KEY = None


def _install_state_key() -> str | None:
    """The checkout's own pm install key, or None when pm cannot name one."""
    global _INSTALL_STATE_KEY
    if _INSTALL_STATE_KEY is None:
        try:
            from pm.environments import install_key

            key = install_key(_REPO_ROOT)
            _INSTALL_STATE_KEY = key
        except Exception:
            _INSTALL_STATE_KEY = ""
    return _INSTALL_STATE_KEY or None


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

    def check(self, value, *, dir_fd=None, metadata=False, destructive=False, link_op=False,
              content_read=False):
        if value is None or isinstance(value, int) or getattr(self.checking, "active", False):
            return
        self.checking.active = True
        try:
            absolute = self._absolute_path(value, dir_fd)
            # /proc/<pid>/fd/N is descriptor inspection (deleted-WAL holder scans stat the magic
            # link to compare inode identity); resolving it names whatever file that fd holds,
            # which is not I/O against the home.
            if metadata and (absolute == "/proc" or absolute.startswith("/proc" + os.sep)):
                return
            resolved = self._refuse_installed_app_change(value, absolute, link_op=link_op) if destructive else None
            roots = tuple(_normcase(os.fspath(r)) for r in self.roots())
            if self._lexical_exempt(absolute, roots, metadata, destructive, content_read):
                return
            # Check the lexical path first: resolving must not probe a protected
            # tree merely to decide that the original path was forbidden.
            for root in roots:
                if _within(absolute, root):
                    self.refuse(value)
            # Entry-modifying ops (unlink/rename/rmdir/...) act on the directory entry itself,
            # not on a symlink's target: removing a fixture symlink that points into the home
            # deletes the link, leaving the home untouched. They are judged by the literal path
            # above; only target-following ops (open / write / chmod) are resolved below.
            if link_op:
                return
            if resolved is None:
                resolved = _normcase(os.path.realpath(absolute))
            if self._resolved_exempt(resolved, roots, metadata, destructive):
                return
            for root in roots:
                if _within(resolved, root):
                    self.refuse(value)
        finally:
            self.checking.active = False

    def _absolute_path(self, value, dir_fd):
        """Normalize a guarded operand to a case-folded absolute path (no symlink resolution)."""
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
        return _normcase(os.path.abspath(candidate))

    @staticmethod
    def _lexical_exempt(absolute, roots, metadata, destructive, content_read=False):
        """Install-machinery exemptions judged on the literal path (before any resolution)."""
        # Resolving the root itself (get_default_hermes_root's relative_to probe) reads no
        # state; only its contents are guarded.
        if metadata and absolute in roots:
            return True
        # ``shutil.which`` stats/accesses ``<PATH entry>/<name>``, and command resolution
        # realpath()s the entry itself (is it a Hermes-managed bin dir?), which lstats each of
        # its ancestors. A developer shell puts PM's tool store (~/.hermes/tools/...) on PATH;
        # probing there is command lookup, not reading Hermes state. CI has no such entries.
        if metadata:
            path = os.environ.get("PATH", "")
            cwd = os.getcwd() if HomeIOGuard._relative_path_entries(path) else None
            entries = HomeIOGuard._path_entries(path, cwd)
            if os.path.dirname(absolute) in entries or any(_contains(absolute, entry) for entry in entries):
                return True
        # The interpreter's own installation (a PM-managed python under ~/.hermes/tools):
        # stdlib source reads (linecache, traceback) are not Hermes state either, nor is
        # realpath() walking up through its ancestors.
        for prefix in _INTERPRETER_PREFIX_STRS:
            if _within(absolute, prefix) or (metadata and _contains(absolute, prefix)):
                return True
        # The PM tool store (<home>/tools/<tool>-<version>/...) around the managed interpreter
        # is install machinery (ripgrep, node, ffmpeg), not Hermes user state. Reading a sealed
        # tool binary — the doctor PM-store probe hashes the launched ripgrep, and reads it back
        # through a fixture symlink — is install inspection, not a state read. Destructive ops
        # stay refused. Only the real tool store (the managed interpreter's sibling) is exempt,
        # so an arbitrary <root>/tools directory is still guarded.
        if not destructive:
            for store in _PM_TOOL_STORE_STRS:
                if _within(absolute, store):
                    return True
            # pm's payload-manifest read of the checkout's own parent (see
            # _PAYLOAD_MANIFEST_PROBE and _read_only_install_probe_allowed): the reads that
            # probe performs and nothing else.
            if absolute == _PAYLOAD_MANIFEST_PROBE:
                return _read_only_install_probe_allowed(
                    absolute, metadata=metadata, content_read=content_read)
            # pm's own install-state records for this checkout (see _install_state_key):
            # ``<root>/installs/<this checkout's key>/<file>``, on the same read-only terms. A
            # sibling key's record is not this checkout's install machinery and stays guarded, and
            # so does everything in a subdirectory of it.
            key = _install_state_key()
            if key:
                parent = os.path.dirname(absolute)
                for root in roots:
                    if parent == _normcase(os.path.join(root, "installs", key)):
                        return _read_only_install_probe_allowed(
                            absolute, metadata=metadata, content_read=content_read)
        return False

    @staticmethod
    def _resolved_exempt(resolved, roots, metadata, destructive):
        """Install-machinery exemptions judged on the symlink-resolved path."""
        if metadata and resolved in roots:
            return True
        # A fixture symlink to the running interpreter resolves into its installation.
        for prefix in _INTERPRETER_PREFIX_STRS:
            if _within(resolved, prefix):
                return True
        if not destructive:
            for store in _PM_TOOL_STORE_STRS:
                if _within(resolved, store):
                    return True
        return False

    def _refuse_installed_app_change(self, value, absolute, link_op=False):
        """Fail on a change to an installed app (already normalized, literal and resolved);
        returns the resolved path so check() does not resolve it again, or None. Entry-modifying
        (link) ops are judged by the literal path only: they act on the directory entry, not on
        a symlink's target, and resolving would re-enter the guarded lstat/readlink calls."""
        apps = self.installed_apps()
        if not apps:
            return None
        resolved = None if link_op else _normcase(os.path.realpath(absolute))
        for app in apps:
            if _within(absolute, app) or (resolved is not None and _within(resolved, app)):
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
        def wrap(module, name, parameters, *, metadata=False, destructive=False, link_op=False,
                 content_read=False, checked=None):
            original = getattr(module, name)

            @wraps(original)
            def guarded(*args, **kwargs):
                for index, (parameter, descriptor) in enumerate(parameters):
                    if checked is not None and index not in checked:
                        continue
                    value = args[index] if index < len(args) else kwargs.get(parameter)
                    self.check(value, dir_fd=kwargs.get(descriptor) if descriptor else None, metadata=metadata,
                               destructive=destructive(args, kwargs) if callable(destructive) else destructive,
                               link_op=link_op,
                               content_read=content_read(args, kwargs) if callable(content_read) else content_read)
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

        def open_reads(args, kwargs):
            # A read-mode open is the only file-content call an exemption may admit; every
            # mode carrying "w", "a", "x" or "+" can write.
            return not open_writes(args, kwargs)

        for module in (builtins, io):
            wrap(module, "open", (("file", None),), destructive=open_writes, content_read=open_reads)
        wrap(os, "mkdir", (("path", "dir_fd"),))
        for name in ("unlink", "remove", "rmdir"):
            wrap(os, name, (("path", "dir_fd"),), destructive=True, link_op=True)
        for name in ("chmod", "utime"):
            wrap(os, name, (("path", "dir_fd"),), destructive=True)
        for name in ("stat", "lstat", "readlink", "access"):
            wrap(os, name, (("path", "dir_fd"),), metadata=True)
        for name in ("makedirs", "listdir", "scandir"):
            wrap(os, name, (("name" if name == "makedirs" else "path", None),))
        for name in ("rename", "replace"):
            wrap(os, name, (("src", "src_dir_fd"), ("dst", "dst_dir_fd")), destructive=True, link_op=True)
        # Link creation and truncation were the guard's blind spots: a hard link is the one
        # alias a path-based guard cannot see through, so linking a guarded file onto an
        # exempt path — or out of the root entirely — hands a test the guarded bytes with no
        # guarded open, and os.truncate writes through a path without opening it. A hard link
        # is judged on BOTH operands: either end planted in the home is the violation.
        # A symlink is judged on its link path ONLY. The call creates that one entry and
        # stores the target as a string; it performs no I/O at the target. Judging the target
        # refuses the legitimate fixture that links a temp path to the real tool-store binary
        # (tests/hermes_cli/test_doctor_pm_store_probe.py). What a planted symlink enables
        # happens at the later open, which resolves realpath and is guarded there.
        if hasattr(os, "link"):
            wrap(os, "link", (("src", "src_dir_fd"), ("dst", "dst_dir_fd")), destructive=True, link_op=True)
        if hasattr(os, "symlink"):
            wrap(os, "symlink", (("target", None), ("linkpath", "linkpath_dir_fd")), destructive=True,
                 link_op=True, checked=(1,))
        if hasattr(os, "truncate"):
            wrap(os, "truncate", (("path", "dir_fd"),), destructive=True)
        # Ownership and node creation were blind spots too: chown rewrites the home's metadata
        # (and can make the operator's own state unreadable to them), and mkfifo/mknod plant a
        # new entry at a guarded path — a fifo at a path a product later opens for write blocks
        # or redirects that open. Both are mutations of the home, not reads of it.
        # chown follows a symlink and mutates the target's ownership, so it is judged on the
        # resolved path. lchown mutates only the link entry itself, so it is judged literally,
        # like unlink and rename: refusing it on an outside symlink that happens to point into
        # the home would forbid a mutation that never touches the home.
        if hasattr(os, "chown"):
            wrap(os, "chown", (("path", "dir_fd"),), destructive=True)
        if hasattr(os, "lchown"):
            wrap(os, "lchown", (("path", "dir_fd"),), destructive=True, link_op=True)
        for name in ("mkfifo", "mknod"):
            if hasattr(os, name):
                wrap(os, name, (("path", "dir_fd"),), destructive=True)
        wrap(shutil, "rmtree", (("path", "dir_fd"),), destructive=True)

        # A sqlite3 connection is read-write by default, so it is judged as a write. The URI
        # form defeats a plain path check: sqlite3.connect("file:<guarded>?mode=rw", uri=True)
        # hands the guard the string "file:...", which normalizes to a relative path outside
        # every root while the connection mutates the operator's real database. Judge the path
        # the URI names as well as the raw argument; only mode=ro counts as a read.
        original_connect = sqlite3.connect

        @wraps(original_connect)
        def guarded_connect(database, *args, **kwargs):
            # A database that names no file — "" or ":memory:", or a URI whose path is empty or
            # ":memory:", or whose mode is memory — binds a transient database and performs no
            # filesystem I/O at all, so there is no path to judge. Refusing those would break
            # every in-memory test database whenever the suite's cwd sits inside the data home,
            # which is exactly where a default install runs.
            target, read_only = database, False
            if isinstance(database, str):
                if database.startswith("file:"):
                    parsed = urlparse(database)
                    mode = parse_qs(parsed.query).get("mode", [""])[0]
                    read_only = mode == "ro"
                    transient = parsed.path in ("", ":memory:") or mode == "memory"
                    target = "" if transient else unquote(parsed.path)
                elif database in ("", ":memory:"):
                    target = ""
            if target:
                self.check(target, destructive=not read_only, content_read=read_only)
            return original_connect(database, *args, **kwargs)

        monkeypatch.setattr(sqlite3, "connect", guarded_connect)

        original_open, original_close = os.open, os.close

        @wraps(original_open)
        def guarded_open(path, flags, *args, **kwargs):
            writes = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
            self.check(path, dir_fd=kwargs.get("dir_fd"), destructive=writes,
                       content_read=not writes and (flags & os.O_ACCMODE) == os.O_RDONLY)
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
