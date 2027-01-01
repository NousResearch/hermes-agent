"""Plugin loading: directory/entry-point module import, deferred bundled platforms, portable packages,
dependency/config-schema warnings. Mixed into :class:`hermes_cli.plugins.PluginManager`.

Origin-internal names (``PluginContext``, ``LoadedPlugin``, ``_PLUGINS_DEBUG`` …) are imported lazily
through ``hermes_cli.plugins`` so tests that patch them on the origin keep working.
"""

from __future__ import annotations

import contextvars
import hashlib
import importlib
import importlib.machinery
import importlib.metadata
import importlib.util
import logging
import re
import sys
import threading
import types
import weakref
from collections import deque
from contextlib import contextmanager, suppress
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Mapping, Optional, Union
from uuid import uuid4

from home_retirement import per_home
from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
from registration_lifecycle import replacement_coordinator
from hermes_cli.plugin_sdk import LegacyNotices, legacy_entry, registration
from hermes_cli.plugins_discovery import ENTRY_POINTS_GROUP, _select_entry_point_group, gate_manifest
from hermes_cli.plugins_manifest import PluginManifest, manifest_key, portable_mcp_server_name, validate_config_schema
from hermes_cli.plugins_revision import installed_sources, publication_id
from hermes_cli.plugins_state import _plugin_settings_entry

if TYPE_CHECKING:  # pragma: no cover
    from hermes_cli.plugins import LoadedPlugin, PluginContext

logger = logging.getLogger("hermes_cli.plugins")

_NS_PARENT = "hermes_plugins"
_MODULE_NAMESPACE_LOCK = threading.RLock()
_BARE_MODULE_SCOPE: dict[str, str] = {}  # bare module name -> owning scope_key

# Per-plugin deadline on import + register(): ``plugins.load_timeout_seconds`` (default 10s, 0 disables,
# clamped to the max). A plugin that never returns is skipped with a named reason and loading moves on
# (#108139). Python cannot kill a thread, so the worker is abandoned as a daemon; the cap bounds how many
# abandoned loaders one process may accumulate (#98382) — past it, further loads are refused, not run inline.
_LOAD_TIMEOUT_SECS = 10.0
_MAX_LOAD_TIMEOUT_SECS = 600.0
_MAX_ABANDONED_LOADERS = 8
_LOADER_THREAD_PREFIX = "plugin-load:"  # names each deadline-bounded load worker; the re-arm guard matches it
_ABANDONED_LOADERS: list[threading.Thread] = []
_ABANDONED_LOADERS_LOCK = threading.Lock()
# Guards creating a manager's plugin host, so concurrent first callers share one host process.
_PLUGIN_HOST_CREATE_LOCK = threading.Lock()
# PluginContexts of the outermost deadline-bounded load; set only inside its worker.
_IN_PLUGIN_LOAD: contextvars.ContextVar[Optional[list[PluginContext]]] = contextvars.ContextVar(
    "hermes_plugin_load_scope", default=None,
)


class PluginLoadTimeout(Exception):
    """Raised on the loading thread when a plugin's import + ``register()`` overran its deadline."""


def in_plugin_load_worker() -> bool:
    """True on a deadline worker thread; re-entrant discovery from there must not block on its own parent."""
    return _IN_PLUGIN_LOAD.get() is not None


def _resolve_plugin_load_timeout() -> float:
    """Effective per-plugin load deadline from ``plugins.load_timeout_seconds`` (default 10s; ``0`` runs
    loads inline with no deadline; clamped to ``_MAX_LOAD_TIMEOUT_SECS``)."""
    default = _LOAD_TIMEOUT_SECS
    try:
        from hermes_cli.config import load_config_readonly
        plugins_cfg = (load_config_readonly() or {}).get("plugins")
        if not isinstance(plugins_cfg, dict) or plugins_cfg.get("load_timeout_seconds") is None:
            return default
        timeout = float(plugins_cfg["load_timeout_seconds"])
    except (TypeError, ValueError):
        logger.warning("plugins.load_timeout_seconds is not a number; using default %gs", default)
        return default
    except Exception:
        return default
    if timeout < 0:
        logger.warning("plugins.load_timeout_seconds=%g is negative; using default %gs", timeout, default)
        return default
    if timeout > _MAX_LOAD_TIMEOUT_SECS:
        logger.warning("plugins.load_timeout_seconds=%g exceeds max %gs; clamping", timeout,
                       _MAX_LOAD_TIMEOUT_SECS)
        return _MAX_LOAD_TIMEOUT_SECS
    return timeout


def _reserve_abandoned_loader_slot() -> None:
    """Drop finished abandoned loaders; refuse the load once the live cap is reached. Refusing beats
    loading inline: at the cap the process already holds several hung loaders, so an inline load is the
    exact startup hang this deadline exists to prevent."""
    with _ABANDONED_LOADERS_LOCK:
        _ABANDONED_LOADERS[:] = [t for t in _ABANDONED_LOADERS if t.is_alive()]
        if len(_ABANDONED_LOADERS) < _MAX_ABANDONED_LOADERS:
            return
    raise PluginLoadTimeout(
        f"not loaded: {_MAX_ABANDONED_LOADERS} abandoned plugin loader thread(s) are still running "
        f"(plugins.load_timeout_seconds); restart Hermes to retry"
    )


def run_with_load_deadline(plugin_key: str, ctx: PluginContext, fn: Callable[[], Any]) -> Any:
    """Run ``fn`` (a plugin's import + ``register()``) under the per-plugin deadline.

    The worker inherits the caller's context (the Hermes-home override is a ContextVar). On timeout the
    worker is abandoned as a daemon, ``ctx`` is marked so any registration it still attempts is ignored,
    and :class:`PluginLoadTimeout` is raised on the calling thread so the usual failure path records the
    reason and disposes whatever was registered before the hang.
    """
    # Re-entrant load on our own deadline worker: run inline; the outer deadline covers it.
    outer_scope = _IN_PLUGIN_LOAD.get()
    if outer_scope is not None:
        outer_scope.append(ctx)
        try:
            return fn()
        finally:
            outer_scope.remove(ctx)
    timeout = _resolve_plugin_load_timeout()
    if timeout <= 0:
        return fn()
    _reserve_abandoned_loader_slot()
    outcome: list[Any] = []
    failure: list[BaseException] = []

    scope = [ctx]

    def _worker() -> None:
        token = _IN_PLUGIN_LOAD.set(scope)
        try:
            outcome.append(fn())
        except BaseException as exc:  # re-raised on the loading thread, KeyboardInterrupt included
            failure.append(exc)
        finally:
            _IN_PLUGIN_LOAD.reset(token)

    worker = threading.Thread(
        target=contextvars.copy_context().run, args=(_worker,), name=f"{_LOADER_THREAD_PREFIX}{plugin_key}", daemon=True,
    )
    worker.start()
    worker.join(timeout)
    if worker.is_alive():
        for loaded_ctx in scope:
            loaded_ctx._abandon_load()
        with _ABANDONED_LOADERS_LOCK:
            _ABANDONED_LOADERS.append(worker)
        raise PluginLoadTimeout(f"load timed out after {timeout:g}s (import + register() never returned)")
    if failure:
        raise failure[0]
    return outcome[0]


def _evict_modules(module_name: str, *, forget_checks: bool = True) -> None:
    """Drop ``module_name`` and every ``module_name.*`` submodule from ``sys.modules``.

    ``sys.modules`` is process-global, so any concurrent import — another profile's plugin
    load, a lazy import on a worker thread — mutates it while this runs. The ``list()`` is
    load-bearing, not a style choice: it is one atomic C-level copy, where iterating the live
    mapping raises ``RuntimeError: dictionary changed size during iteration`` and
    ``PluginLoaderMixin._load_plugin_scoped`` degrades that to a warning that loses the whole
    plugin. ``pop`` (not ``del``) keeps the snapshot-to-delete window tolerant of a key another
    evictor already removed.
    """
    previous = sys.modules.get(module_name)
    archive = vars(previous).get("__plugin_archive__") if isinstance(previous, types.ModuleType) else None
    if isinstance(archive, _FrozenPackage):
        archive.discard()
    prefix = f"{module_name}."
    for name in list(sys.modules):  # snapshot first — never iterate the live mapping
        if name == module_name or name.startswith(prefix):
            sys.modules.pop(name, None)
    _EarlierName.forget(_stable_name(module_name), module_name)
    if forget_checks:
        from tools.registry import forget_checks_of
        forget_checks_of(module_name)


class _RunningCalls:
    """What still holds the package under one name: an entry for each handler of any of its retired activations."""

    def __init__(self) -> None:
        self.handlers: list[None] = []
        self.retired: Callable[[], types.ModuleType | None] = lambda: None  # the last one retired


_RUNNING: dict[str, _RunningCalls] = {}
# Held to remove a retired package or to put another under its name. Finalizers run at any point of any thread, this
# lock included, so they never wait for it.
_RETIRE_LOCK = threading.Lock()
_IDLE: deque[tuple[str, _RunningCalls]] = deque()  # the finalizer found the lock taken
_RETIRED: deque[str] = deque()  # module names whose cached availability checks are still to be forgotten


def retire_package(module: types.ModuleType, handlers: list) -> None:
    """Release a replaced or unloaded package, but only after the last outstanding registry handler is gone. One of an
    earlier activation counts too: a version keeps its name, and the call finds its modules under that."""
    _finish_retirements()
    name = module.__name__
    with _RETIRE_LOCK:
        running = _RUNNING.setdefault(name, _RunningCalls())
        running.retired = weakref.ref(module)
        running.handlers.extend([None] * len(handlers))
    for handler in handlers:
        weakref.finalize(handler, _handler_gone, name, running).atexit = False
    _remove_idle(name, running)
    _finish_retirements()


def _handler_gone(name: str, running: _RunningCalls) -> None:
    running.handlers.pop()
    _remove_idle(name, running)


def _remove_idle(name: str, running: _RunningCalls) -> None:
    if running.handlers:
        return
    if not _RETIRE_LOCK.acquire(blocking=False):
        _IDLE.append((name, running))
        return
    try:
        if running.handlers or _RUNNING.get(name) is not running:
            return
        del _RUNNING[name]
        if (module := running.retired()) is not None and sys.modules.get(name) is module:
            _evict_modules(name, forget_checks=False)
    finally:
        _RETIRE_LOCK.release()
    _RETIRED.append(name)


def _finish_retirements() -> None:
    from tools.registry import forget_checks_of

    with suppress(IndexError):  # other threads take from both as well
        for _ in range(len(_IDLE)):
            _remove_idle(*_IDLE.popleft())
    with suppress(IndexError):
        while True:
            forget_checks_of(_RETIRED.popleft())


def _home_module_suffix(scope_key: str) -> str:
    return f"__home_{hashlib.sha256(scope_key.encode('utf-8')).hexdigest()[:12]}"


_ACTIVATION_SUFFIX = re.compile(
    r"(?:__attempt_[0-9a-f]{32}(?:__rev_[0-9a-f]+_[0-9a-f]{16,64})?|__rev_[0-9]+_[0-9a-f]{16}"
    r"|(?:__load_[0-9]+(?:__[0-9]+)?)?__rev_[0-9a-f]{16}_[0-9a-f]{64})\Z")


def _stable_name(package: str) -> str:
    """The package name without what tells one activation of a managed plugin from the next. Only the exact
    generated suffix: a plugin may have ``__rev_`` in its own name, and must not pass for another plugin."""
    return _ACTIVATION_SUFFIX.sub("", package)


def revision_package_name(plugin_dir: Path, base_name: str, revision: str) -> str:
    """The name ``load_package(..., category=True)`` imports this revision under."""
    owner = hashlib.sha256(str(plugin_dir.absolute()).encode("utf-8", "surrogatepass")).hexdigest()[:16]
    return f"{base_name}__rev_{owner}_{revision}"


def evict_home_modules(scope_key: str) -> None:
    """Drop every plugin package a home imported, whichever loader step kept it, and the bare names it had claimed."""
    suffix = _home_module_suffix(scope_key)
    with _MODULE_NAMESPACE_LOCK:
        bare = {name for name, scope in _BARE_MODULE_SCOPE.items() if scope == scope_key}
        for name in list(sys.modules):  # snapshot, as in _evict_modules
            package = ".".join(name.split(".", 2)[:2])
            base = _stable_name(package)
            if base in bare or (package.startswith(f"{_NS_PARENT}.") and base.endswith(suffix)):
                module = sys.modules.pop(name, None)
                archive = vars(module).get("__plugin_archive__") if isinstance(module, types.ModuleType) else None
                if isinstance(archive, _FrozenPackage):
                    archive.discard()
        for name in bare:
            del _BARE_MODULE_SCOPE[name]


# Source path -> (digest of the source, its code). Every profile imports its own copy of each bundled plugin's
# modules, so without this one process compiles the same unchanged files once per profile. Only the immutable
# code object is shared: each profile still executes it into its own module. Keyed by content, never by mtime.
_COMPILED: dict[str, tuple[bytes, types.CodeType]] = per_home({})
per_home(sys.path_importer_cache)  # one finder per plugin directory under the home


class _PackageSource(importlib.machinery.SourceFileLoader):
    """A completed SDK import belongs to one source tree and profile namespace."""

    revision: str | None = None
    executed_digest: bytes

    def get_code(self, fullname: str) -> types.CodeType:
        # Equal-size releases installed within a second share a timestamp-based pyc.
        path = self.get_filename(fullname)
        source = self.get_data(path)
        digest = self.executed_digest = hashlib.sha256(source).digest()
        held = _COMPILED.get(path)
        if held is None or held[0] != digest:
            held = _COMPILED[path] = (digest, self.source_to_code(source, path))
        return held[1]


class _PackageFinder(importlib.machinery.FileFinder):
    """Finds a plugin's submodules, at any depth, with the loader that ignores timestamp-based bytecode."""

    def __init__(self, path: str) -> None:
        super().__init__(
            path,
            (importlib.machinery.ExtensionFileLoader, importlib.machinery.EXTENSION_SUFFIXES),
            (_PackageSource, importlib.machinery.SOURCE_SUFFIXES),
            (importlib.machinery.SourcelessFileLoader, importlib.machinery.BYTECODE_SUFFIXES),
        )

    @classmethod
    def install(cls, path: str) -> None:
        """Serve imports from *path*; a new finder also forgets the previous release's directory listing."""
        sys.path_importer_cache[path] = cls(path)

    def find_spec(self, fullname: str, target: types.ModuleType | None = None) -> importlib.machinery.ModuleSpec | None:
        spec = super().find_spec(fullname, target)
        for path in (spec.submodule_search_locations or ()) if spec is not None else ():
            self.install(path)
        return spec


def executed_source_changed(module_name: str) -> bool:
    """Recheck the actual bytes used in this import, never reconstruct a baseline from newer files."""
    for name, module in sys.modules.copy().items():
        if module is None or not (name == module_name or name.startswith(module_name + ".")):
            continue
        loader = getattr(module, "__loader__", None)
        if isinstance(loader, _PackageSource):
            if hashlib.sha256(Path(loader.path).read_bytes()).digest() != loader.executed_digest:
                return True
    return False


def release_package(module_name: str) -> None:
    """Keep declarative packages importable between activations, including lazy relative imports."""
    package = sys.modules.get(module_name)
    if package is None or not isinstance(package.__loader__, _PackageSource) or package.__loader__.revision is None:
        _evict_modules(module_name)


class _FrozenSource(importlib.machinery.SourceFileLoader):
    """Compile only the bytes captured for this revision, never a timestamp-matched pyc."""

    def __init__(self, fullname: str, filename: Path, body: bytes):
        super().__init__(fullname, str(filename))
        self.body = body

    def get_code(self, fullname: str) -> types.CodeType:
        return self.source_to_code(self.body, self.path)


class _FrozenPackage:
    """Private import path for one code version, including relative imports made after replacement."""

    def __init__(self, directory: Path, name: str, sources: dict[str, bytes]):
        self.directory = directory
        self.name = name
        self.sources = sources
        self.version: tuple[int, str] | None = None  # the install receipt, once a managed plugin runs this package
        self.fingerprint = ""  # of the installed files, for an SDK package only
        # For a tool-only SDK package, which its next load may take back: whether it is unloaded, and the handlers
        # its activations registered. A call may still be running in one.
        self.unloaded = False
        self.handlers: list[weakref.ref] = []
        self.paths: set[str] = set()

    def _path(self, relative: str) -> str:
        # Absolute keys survive invalidate_caches(). __file__ still names the installed file.
        key = str(self.directory / f".{self.name}" / relative)
        sys.path_importer_cache[key] = _FrozenPath(self, relative)
        self.paths.add(key)
        return key

    def discard(self) -> None:
        for key in self.paths:
            if getattr(sys.path_importer_cache.get(key), "package", None) is self:
                sys.path_importer_cache.pop(key, None)

    def find_spec(self, fullname: str, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        if fullname != self.name and not fullname.startswith(self.name + "."):
            return None
        relative = fullname[len(self.name) + 1:].replace(".", "/")
        prefix = f"{relative}/" if relative else ""
        init = prefix + "__init__.py"
        package = init in self.sources
        filename = init if package else relative + ".py"
        if filename in self.sources:
            path = self.directory / filename
            if target is not None:  # importlib.reload(): the plugin asks for the file as it is now
                with suppress(OSError):
                    self.sources = {**self.sources, filename: path.read_bytes()}
            loader = _FrozenSource(fullname, path, self.sources[filename])
            # The directory itself second: resource loaders (importlib.resources, Jinja2) read the data files there.
            return importlib.util.spec_from_file_location(
                fullname, path, loader=loader,
                submodule_search_locations=[self._path(relative), str(path.parent)] if package else None)
        if not relative:
            return None
        if any(key.startswith(prefix) for key in self.sources):
            spec = importlib.machinery.ModuleSpec(fullname, None, is_package=True)
            spec.submodule_search_locations = [self._path(relative), str(self.directory / relative)]
            return spec
        # Nothing was pinned under this name: a module the plugin wrote itself, bytecode only, or a data directory.
        return _PackageFinder(str((self.directory / relative).parent)).find_spec(fullname)


class _FrozenPath:
    """One directory of a frozen package on ``sys.path_importer_cache``. ``pkgutil`` lists its modules from here."""

    def __init__(self, package: _FrozenPackage, relative: str):
        self.package = package
        self.prefix = f"{relative}/" if relative else ""

    def find_spec(self, fullname: str, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        return self.package.find_spec(fullname, target)

    def iter_modules(self, prefix: str = "") -> list[tuple[str, bool]]:
        found: dict[str, bool] = {}
        for key in self.package.sources:
            if not key.startswith(self.prefix):
                continue
            head, _, rest = key.removeprefix(self.prefix).partition("/")
            if rest == "__init__.py":
                found[head] = True
            elif not rest and head.endswith(".py") and head != "__init__.py":
                found.setdefault(head.removesuffix(".py"), False)
        return [(prefix + name, is_package) for name, is_package in sorted(found.items())]


class _EarlierName:
    """Resolves the module name an earlier activation of a managed plugin had to the package loaded now.

    Each activation gets its own name, and a pickle records the name its classes had when it was written: in the
    previous process, before a live update, or by a release that did not rename. On ``sys.meta_path`` from the
    first managed load on."""

    loaded: dict[str, list[str]] = {}  # stable name -> package names, newest last
    resolved: dict[str, str] = {}  # earlier name placed in sys.modules -> the package it stands for

    @classmethod
    def record(cls, package: str) -> None:
        stable = _stable_name(package)
        cls.forget(stable)
        cls.loaded[stable] = [
            name for name in cls.loaded.get(stable, ()) if name in sys.modules and name != package] + [package]
        if cls not in sys.meta_path:
            # First: the path finders would import a second copy of a submodule under the earlier name.
            sys.meta_path.insert(0, cls)  # ty: ignore[invalid-argument-type] -- a class is a valid finder

    @classmethod
    def forget(cls, stable: str, package: str | None = None) -> None:
        """Drop the earlier names of *stable*, or only those that stand for its version *package*."""
        for name in [name for name, target in cls.resolved.copy().items()
                     if (_stable_name(target) == stable if package is None else target == package)]:
            cls.resolved.pop(name, None)
            module = sys.modules.pop(name, None)
            # The import system also set the package on its parent, which would keep every old version alive.
            parent, _, leaf = name.rpartition(".")
            namespace = sys.modules.get(parent) if name.count(".") == 1 else None
            if module is not None and namespace is not None and vars(namespace).get(leaf) is module:
                vars(namespace).pop(leaf, None)

    @classmethod
    def find_spec(cls, fullname: str, path: Any = None, target: Any = None) -> importlib.machinery.ModuleSpec | None:
        package = ".".join(fullname.split(".", 2)[:2])
        if _stable_name(package) not in cls.loaded:
            return None
        present = sys.modules.get(package)
        if present is not None and package not in cls.resolved:
            return None
        names = cls.loaded.get(_stable_name(package), ())
        current = next((name for name in reversed(names) if name in sys.modules), None)
        if current is None or current == package:
            return None
        return importlib.machinery.ModuleSpec(fullname, cls(current + fullname[len(package):]))

    def __init__(self, target: str):
        self.target = target

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> None:
        return None

    def exec_module(self, module: types.ModuleType) -> None:
        name = module.__name__
        sys.modules[name] = importlib.import_module(self.target)
        self.resolved[name] = ".".join(self.target.split(".", 2)[:2])


def imported_by_name(package: str) -> bool:
    """Whether plugin code imported the running *package* as ``hermes_plugins.<name>``, which its own relative
    imports do not: another plugin holds objects of this version. A pickle names the version that wrote it."""
    stable = _stable_name(package)
    return any(name == stable or name.startswith(stable + ".") for name in _EarlierName.resolved.copy())


# Package names whose load timed out: that thread may still run their code, so no later load takes the name.
_HUNG_LOADS: set[str] = set()


def _activation_name(base_name: str, directory: Path, version: tuple[int, str],
                     sources: dict[str, bytes]) -> tuple[str, bool]:
    """The name to load a managed package under, and whether its module can be bound again as it is.

    One version has one name, in every process and through every reload: plugins key log levels, caches and
    files by ``__name__``. Only other code running under that name, or a hot replacement, needs a different one. A reload of unchanged
    code imports it again, except an SDK ``Plugin()``: as :func:`load_package` does for an unmanaged one, it is kept
    with the state in its modules until its files are written again."""
    from providers.plugin_reload import tree_fingerprint

    names = _EarlierName.loaded.get(_stable_name(base_name), ())
    newest = next((name for name in reversed(names) if name in sys.modules), "")
    archive = vars(sys.modules[newest]).get("__plugin_archive__") if newest else None
    if (isinstance(archive, _FrozenPackage) and archive.version == version and archive.directory == directory
            and archive.sources == sources):
        return newest, bool(archive.fingerprint) and archive.fingerprint == tree_fingerprint(directory)
    name = f"__rev_{version[0]}_{version[1][:16]}"
    if base_name + name in sys.modules or base_name + name in _HUNG_LOADS:
        name = f"__attempt_{uuid4().hex}{name}"
    return base_name + name, False


def _versioned_package(plugin_dir: Path, base_name: str, expected_revision: str | None) -> types.ModuleType:
    from hermes_cli.plugins_revision import reload_revision

    directory = plugin_dir.absolute()
    sources: dict[str, bytes] = {}
    revision = reload_revision(directory, sources=sources)
    if expected_revision is not None and revision != expected_revision:
        raise ImportError("Plugin source changed during validation")
    if "__init__.py" not in sources:
        raise FileNotFoundError(f"No __init__.py in {plugin_dir}")
    return _import_frozen(directory, revision_package_name(directory, base_name, revision), sources)


def load_pinned_package(plugin_dir: Path, base_name: str, files: dict[str, bytes], revision: str) -> types.ModuleType:
    """Import a package from *files*, its source as another process read it, in place of what *plugin_dir* holds now."""
    directory = plugin_dir.absolute()
    sources = {name: body for name, body in files.items() if name.endswith(".py")}
    if "__init__.py" not in sources:
        raise FileNotFoundError(f"No __init__.py in {plugin_dir}")
    return _import_frozen(directory, revision_package_name(directory, base_name, revision), sources)


def _import_frozen(directory: Path, name: str, sources: dict[str, bytes], *, again: bool = False) -> types.ModuleType:
    """*again*: import it anew over the package loaded under *name*. That one is replaced in one step: a call still
    running in it may import a module for the first time at any moment, and finds the same code under the name. If
    the new import fails, the package is back as it was."""
    # The per-name import lock prevents another caller observing a half-initialized candidate.
    from importlib._bootstrap import _ModuleLockManager  # ty: ignore[missing-module-member] -- CPython import lock also detects cross-thread cycles

    with _ModuleLockManager(name):
        current = sys.modules.get(name)
        if current is not None and not again:
            return current
        _ensure_parents(name)
        replaced = {} if current is None else {
            key: module for key, module in sys.modules.copy().items() if key == name or key.startswith(name + ".")}
        previous = vars(current).get("__plugin_archive__") if current is not None else None
        paths = {key: finder for key in previous.paths if (finder := sys.path_importer_cache.get(key)) is not None
                 } if isinstance(previous, _FrozenPackage) else {}
        archive = _FrozenPackage(directory, name, sources)
        try:
            spec = archive.find_spec(name)
            if spec is None or spec.loader is None:
                raise ImportError(f"Cannot load plugin {name}")
            module = importlib.util.module_from_spec(spec)
            vars(module)["__plugin_archive__"] = archive
            with _RETIRE_LOCK:
                sys.modules[name] = module
                for child in replaced.keys() - {name}:
                    sys.modules.pop(child, None)
            if current is not None:
                from tools.registry import forget_checks_of

                forget_checks_of(name)
            _EarlierName.record(name)
            # A level or handler the user set on the plugin's own name applies to every version of it.
            logging.getLogger(name).parent = logging.getLogger(_stable_name(name))
        except BaseException:
            # Until publication, _evict_modules cannot find the archive to release its paths.
            archive.discard()
            raise
        try:
            spec.loader.exec_module(module)
        except BaseException:
            _evict_modules(name)
            if replaced:
                sys.path_importer_cache.update(paths)
                sys.modules.update(replaced)
                _EarlierName.record(name)
            raise
        if isinstance(previous, _FrozenPackage):
            previous.discard()
        _finish_retirements()
        return module


def _ensure_parents(module_name: str) -> None:
    parts = module_name.split(".")[:-1]
    for i in range(1, len(parts) + 1):
        parent = ".".join(parts[:i])
        if parent not in sys.modules:
            ns = types.ModuleType(parent)
            ns.__path__ = []
            ns.__package__ = parent
            sys.modules.setdefault(parent, ns)


def load_package(plugin_dir: Path, module_name: str, *, category: bool = False,
                 expected_revision: str | None = None) -> types.ModuleType:
    """Import one directory package. Registration and setup still run on every activation."""
    from hermes_cli.plugin_sdk import _declaration

    if category:
        return _versioned_package(plugin_dir, module_name, expected_revision)
    init_file = plugin_dir / "__init__.py"
    if not init_file.is_file():
        raise FileNotFoundError(f"No __init__.py in {plugin_dir}")
    previous = sys.modules.get(module_name)
    if previous is not None and isinstance(previous.__loader__, _PackageSource):
        source = previous.__loader__
        if source.revision is not None and source.path == str(init_file):
            from providers.plugin_reload import tree_fingerprint

            if source.revision == tree_fingerprint(plugin_dir) and not executed_source_changed(module_name):
                return previous
    # First: an earlier managed version may stand under this very name, and record() would take the new one for it.
    _EarlierName.forget(_stable_name(module_name))
    _evict_modules(module_name)
    _ensure_parents(module_name)
    loader = _PackageSource(module_name, str(init_file))
    spec = importlib.util.spec_from_file_location(
        module_name, init_file, loader=loader, submodule_search_locations=[str(plugin_dir)])
    if spec is None:
        raise ImportError(f"Cannot create module spec for {init_file}")
    module = importlib.util.module_from_spec(spec)
    _PackageFinder.install(str(plugin_dir))
    sys.modules[module_name] = module
    if module_name.startswith(f"{_NS_PARENT}."):
        _EarlierName.record(module_name)  # a managed version may have run before this one
    try:
        loader.exec_module(module)
        if _declaration(module) is not None:
            from providers.plugin_reload import tree_fingerprint

            loader.revision = tree_fingerprint(plugin_dir)
    except BaseException:
        if sys.modules.get(module_name) is module:
            _evict_modules(module_name)
        raise
    return module


def _serialized_replacement(method):
    """Make snapshot → write → lease attachment one atomic transaction."""
    @wraps(method)
    def wrapped(*args, **kwargs):
        with replacement_coordinator.transaction():
            return method(*args, **kwargs)

    return wrapped


class PluginHomeMoved(RuntimeError):
    """No profile name leads to a plugin manager's directory any more: a linked profile was repointed, renamed out of
    its root or removed while the process ran (``PluginManager.owner_home``). Its plugin work is refused until a
    restart opens the profile again: the directory alone reads as an unmarked profile, so a marked profile's
    run-elsewhere marker would go unseen and its own launcher and files would be used."""


@contextmanager
def _plugin_home_scope(home: Path):
    """Bind discovery and loading to the manager's immutable Hermes home."""
    token = set_hermes_home_override(home)
    try:
        yield
    finally:
        reset_hermes_home_override(token)


def _load_error_text(exc: BaseException) -> str:
    """Human-readable load failure; ``sys.exit(0)`` has an empty ``str()`` so name the class and code."""
    if isinstance(exc, SystemExit):
        return f"SystemExit({exc.code!r}) raised during import/register()"
    return str(exc) or type(exc).__name__  # an empty message still names what failed


_MODULE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,63}(\.[A-Za-z_][A-Za-z0-9_]{0,63}){0,7}", re.ASCII)


def missing_module_name(exc: BaseException) -> str:
    """The package Python itself reported missing, or "". ``error`` is a plugin's own words and may hold a path or a
    credential; this is the one part a client may be shown, so only the interpreter's exact sentence about a dotted
    module name counts, never one a plugin worded itself."""
    name = exc.name if isinstance(exc, ModuleNotFoundError) else None
    if not isinstance(name, str) or not _MODULE_NAME.fullmatch(name) or name.split(".")[0] in ("hermes_plugins", "hermes_cli"):
        return ""
    return name if str(exc).startswith(f"No module named {name!r}") else ""


def _dist_name(req: str) -> str:
    return re.split(r"[<>=!~\[;\s]", req, maxsplit=1)[0].strip()


def _dist_installed(req: str, path: Optional[list[str]] = None,
                    walked: Optional[set[tuple[str, str]]] = None) -> Optional[bool]:
    """Best-effort probe: a distribution the requirement accepts is installed (on ``path`` when given,
    else this process's ``sys.path``); ``None`` when unprobeable. The version counts: a running
    process holding ``x 1.2`` cannot serve a plugin that now requires ``x>=1.3``. So do its extras:
    ``httpcore[http2]`` with ``h2`` absent fails the plugin's imports just the same. ``walked`` is
    the (distribution, extra) pairs already followed in this check."""
    walked = set() if walked is None else walked
    dist = _dist_name(req)
    if not dist:
        return None
    try:
        found = next(iter(importlib.metadata.distributions(name=dist, path=path) if path
                          else importlib.metadata.distributions(name=dist)), None)
    except Exception:
        return None
    if found is None:
        return False
    try:
        from packaging.requirements import Requirement
        from packaging.utils import canonicalize_name
        parsed = Requirement(req)
        if not parsed.specifier.contains(found.version, prereleases=True):
            return False
    except (ImportError, ValueError):  # no packaging, or an unparseable requirement/version: presence decides
        return True
    for extra in sorted(parsed.extras):
        # *walked* ends cycles between extras, within one distribution or across several
        # (``alpha[x]`` -> ``beta[y]`` -> ``alpha[x]``), as ``pm.nix_admission._unmet`` does.
        edge = (canonicalize_name(parsed.name), canonicalize_name(extra))
        if edge in walked:
            continue
        walked.add(edge)
        if any(_dist_installed(dep, path, walked) is False for dep in _extra_requirements(found, extra)):
            return False
    return True


def _extra_requirements(found: importlib.metadata.Distribution, extra: str) -> list[str]:
    """What ``found`` requires only for ``extra`` (the marker holds with it, not without it), as
    requirement strings without their marker; its base requirements were the installer's job."""
    from packaging.requirements import InvalidRequirement, Requirement

    wanted = []
    for line in found.requires or ():
        try:
            dep = Requirement(line)
            if dep.marker is not None and dep.marker.evaluate({"extra": extra}) \
                    and not dep.marker.evaluate({"extra": ""}):
                dep.marker = None
                wanted.append(str(dep))
        except (InvalidRequirement, ValueError, KeyError):
            continue
    return wanted


def missing_python_dependencies(manifest: Any) -> list[str]:
    """The plugin's effective Python requirements (:func:`_declared_requirements`) this process
    cannot import.

    A requirement whose environment marker excludes this interpreter is never missing: PM does not
    install it here, so reporting it would ask for a restart or repair that can never help."""
    return unsatisfied_python_requirements(_declared_requirements(manifest))


def missing_dependencies_in(plugin_dir: Path) -> list[str]:
    """:func:`missing_python_dependencies` for a plugin directory, read without a manifest (a memory
    provider resolved by name)."""
    return unsatisfied_python_requirements(_directory_requirements(Path(plugin_dir)))


def unsatisfied_python_requirements(requirements: tuple[str, ...]) -> list[str]:
    return [req for req in requirements if _applies_here(req) and _dist_installed(req) is False]


def _declared_requirements(manifest: Any) -> tuple[str, ...]:
    """What PM installs into Hermes's environment for this plugin: its declaration read the way
    admission reads it (``pm.plugin_declarations.read_python_declaration`` — an authored
    ``pyproject.toml`` first, then ``python_dependencies`` / ``pip_dependencies``; nothing for a
    ``python_runtime: external`` sidecar). A plugin with no directory (an entry point) has only its
    manifest list."""
    path = getattr(manifest, "path", None)
    if not path or not Path(path).is_dir():
        return tuple(getattr(manifest, "python_dependencies", None) or ())
    return _directory_requirements(Path(path))


def _directory_requirements(path: Path) -> tuple[str, ...]:
    from pm.plugin_declarations import read_python_declaration
    try:
        return read_python_declaration(path).install_requirements
    except (OSError, ValueError):  # a declaration PM cannot read is refused at admission, not ours to report
        return ()


def hermes_fit_error(manifest: Any) -> Optional[str]:
    """Why this Hermes is not one the plugin accepts: ``requires_hermes``, then the plugin's own
    requirement on ``hermes-agent``. PM's build leaves such a plugin out by the same gate
    (``pm.workspace.hermes_fit_error``), so it is skipped here rather than imported without its
    dependencies, and loads again once Hermes fits."""
    from hermes_cli.plugins_manifest import requires_hermes_error

    reason = requires_hermes_error(manifest)
    path = getattr(manifest, "path", None)
    if reason or not path or not Path(path).is_dir():
        return reason
    from pm.plugin_declarations import read_python_declaration
    from pm.workspace import core_requirement_error
    try:
        return core_requirement_error(read_python_declaration(Path(path)))
    except (OSError, ValueError):  # a declaration PM cannot read is refused at admission, not ours to report
        return None


def _applies_here(req: str) -> bool:
    if ";" not in req:
        return True
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError:
        return True
    try:
        marker = Requirement(req).marker
        return marker is None or marker.evaluate()
    except (InvalidRequirement, ValueError, KeyError):  # unparseable: keep reporting it
        return True


def installed_in_selected_environment(requirements: list[str]) -> bool:
    """Whether every one of *requirements* is in the dependency environment PM currently selects.

    Activation is a boot decision (``pm.environments.activate_dependencies``): a gateway or dashboard
    that was running when ``hermes plugins enable`` committed a new generation keeps the old one. A
    requirement it cannot import that the selected generation carries therefore needs a restart, not
    a repair. False when unknown."""
    try:
        from pm.environments import selected_venv, site_packages
        from pm.paths import repo_root

        site = str(site_packages(selected_venv(repo_root())))
        return bool(requirements) and all(_dist_installed(req, [site]) for req in requirements)
    except (OSError, RuntimeError, ValueError):  # unreadable or invalid selection record
        return False


def adopt_published_dependencies() -> bool:
    """Whether this process just moved onto a dependency generation published after it booted."""
    from pm.environments_adopt import adopt_published
    from pm.paths import repo_root
    try:
        return adopt_published(repo_root())
    except (OSError, RuntimeError, ValueError):  # unreadable selection: keep the restart remedy
        logger.debug("dependency generation adoption failed", exc_info=True)
        return False


def adopt_published_for(plugin_dir: Path) -> None:
    """Before importing a user plugin by directory (memory, context engine, cron, computer use, model
    providers), move onto a generation published since boot that carries its missing dependencies:
    Desktop's start can stop waiting before the installer publishes them. Also on a module cache hit, since
    a plugin may import its SDK only when first used. A probe for the load, never a reason to fail it."""
    try:
        missing = missing_dependencies_in(plugin_dir)
        if missing and installed_in_selected_environment(missing):
            adopt_published_dependencies()
    except Exception:  # health: allow BLE001 -- a malformed declaration must not stop a usable plugin
        logger.debug("dependency adoption check failed for %s", plugin_dir, exc_info=True)


class PluginLoaderMixin:
    _publication_index: dict | None
    _staged_sources: dict[str, tuple[dict[str, bytes], bool] | None]
    legacy_notices: LegacyNotices
    _plugins_reloaded_listeners: list[Callable]

    def on_plugin_loaded(self, callback: Callable[[list[dict[str, Any]]], Any]) -> Callable[[], None]:
        """Subscribe to "a discovery sweep loaded plugins this process did not have": fires from INSIDE
        :meth:`discover_and_load` (never emitted by an install RPC) with one
        ``{name, key, activated_now, deferred}`` summary per NEWLY loaded plugin — every plugin at boot,
        just the newcomer after a mid-run ``hermes plugins install/enable``, Desktop / dashboard /
        ``plugins.manage`` install-enable-update, a tool-triggered force re-discovery or the gateway's
        ``reload-plugins`` verb (all of which run ``discover_plugins(force=True)``; a non-forced call
        short-circuits on ``_discovered`` and never fires). See
        :func:`hermes_cli.plugins_activation.plugin_activation_summary` for the payload: ``activated_now``
        (gateway commands/transforms/hooks/callbacks, live at once) vs ``deferred`` (``tools``/``prompt``
        until the next session, ``mcp_servers`` — the plugin's mcp.json server names — until ``mcp.reload``).
        Listeners belong to the process (gateway runner, TUI server), not to a plugin, so ``unload()``
        never clears them. Returns an unsubscribe callable. Fires on the discovering thread with the
        discovery lock released; marshal onto your own loop."""
        if not callable(callback):
            raise ValueError("on_plugin_loaded requires a callable")
        listeners = self._plugin_loaded_listeners
        listeners.append(callback)

        def _unsubscribe() -> None:
            try:
                listeners.remove(callback)
            except ValueError:
                pass
        return _unsubscribe

    def _notify_plugin_loaded(self, loaded_before: frozenset) -> None:
        """Fire every :meth:`on_plugin_loaded` listener for the plugins this sweep added over
        ``loaded_before``; nothing new = no event. One raising listener never starves the rest."""
        if not self._plugin_loaded_listeners:
            return
        from hermes_cli.plugins_activation import activation_summaries
        summaries = [s for s in activation_summaries(self) if s["key"] not in loaded_before]
        if not summaries:
            return
        for callback in list(self._plugin_loaded_listeners):
            try:
                callback(summaries)
            except Exception:
                logger.warning("plugin-loaded listener %r raised", callback, exc_info=True)

    def on_plugins_reloaded(self, callback: Callable[[list[str]], Any]) -> Callable[[], None]:
        """Subscribe to "a forced discovery sweep replaced or unloaded previously-loaded plugins":
        fires from INSIDE :meth:`discover_and_load` with the affected plugin keys even when no
        newcomer plugin appeared (keeping :meth:`on_plugin_loaded` strictly newcomer-only).
        Listeners belong to the process, so ``unload()`` never clears them. Returns an unsubscribe
        callable. Fires on the discovering thread with the discovery lock released."""
        if not callable(callback):
            raise ValueError("on_plugins_reloaded requires a callable")
        listeners = self._plugins_reloaded_listeners
        listeners.append(callback)

        def _unsubscribe() -> None:
            try:
                listeners.remove(callback)
            except ValueError:
                pass
        return _unsubscribe

    def _notify_plugins_reloaded(self, reloaded_keys: list[str]) -> None:
        """Fire every :meth:`on_plugins_reloaded` listener for previously-loaded plugins that
        were activated again or removed; one raising listener never starves the rest."""
        if not self._plugins_reloaded_listeners or not reloaded_keys:
            return
        for callback in list(self._plugins_reloaded_listeners):
            try:
                callback(list(reloaded_keys))
            except Exception:
                logger.warning("plugins-reloaded listener %r raised", callback, exc_info=True)

    @staticmethod
    def _platform_name_from_manifest(manifest: PluginManifest) -> str:
        """Derive the platform name without importing the adapter: strip a trailing ``-platform`` from the
        manifest name, else the directory basename (the bundled convention)."""
        name = manifest.name or ""
        if name.endswith("-platform"):
            return name[: -len("-platform")]
        return Path(manifest.path).name if manifest.path else name

    def _register_deferred_platform(self, manifest: PluginManifest) -> None:
        """Register a lazy loader for a bundled platform: the adapter imports only when the
        ``platform_registry`` is first asked for it; a placeholder ``LoadedPlugin`` keeps it visible in
        ``hermes plugins list`` until then."""
        from hermes_cli.plugins import LoadedPlugin
        lookup_key = manifest_key(manifest)
        loaded = LoadedPlugin(manifest=manifest, enabled=True, deferred=True)
        self._plugins[lookup_key] = loaded
        if not self._lease_deferred_platform(manifest, lookup_key):
            # Fall back to eager loading so the platform is never silently lost. Runs outside the
            # replacement transaction: the eager load's register() executes on a deadline worker, whose
            # registrations need the coordinator lock this thread would otherwise still hold.
            self._load_plugin(manifest)
            return
        self._register_deferred_platform_tools(manifest, loaded)

    def rearm_failed_platform(self, platform_name: str) -> bool:
        """Re-lease the deferred loader of a platform plugin whose load failed, so the next registry lookup
        retries the import. A failed load disposes its lease (the registry forgets the platform), so without
        this a load that raised or overran its deadline at startup stays down until a forced re-discovery
        (#126356). True when a loader was re-armed."""
        from hermes_cli.plugins_discovery import _get_disabled_plugins, _get_enabled_plugins
        with self._discovery_lock, _plugin_home_scope(self.owner_home):
            failed = next((p.manifest for p in self._plugins.values()
                           if p.error and not p.enabled and p.manifest.kind == "platform"
                           and self._platform_name_from_manifest(p.manifest) == platform_name), None)
            # Re-gate: a placeholder (disabled, not enabled, catalog-removed) or a requires_hermes mismatch
            # carries the same error-set shape as a failed load but must never be imported.
            if failed is None or hermes_fit_error(failed) or gate_manifest(
                    failed, _get_disabled_plugins(), _get_enabled_plugins(),
                    frozenset(self._plugins)).action not in ("defer", "load"):  # ty: ignore[missing-attribute] -- the PluginManager host owns _plugins
                return False
            with _ABANDONED_LOADERS_LOCK:  # its hung import is still running: another retry only leaks a thread
                if any(t.is_alive() and t.name == f"{_LOADER_THREAD_PREFIX}{manifest_key(failed)}" for t in _ABANDONED_LOADERS):
                    return False
            logger.info("Re-arming failed platform plugin load: %s", platform_name)
            self._register_deferred_platform(failed)
            return True

    def failed_loads(self) -> list[LoadedPlugin]:
        """The plugins whose import or ``register()`` raised or overran its deadline in the last sweep."""
        return [p for p in list(self._plugins.values()) if p.load_failed]

    def ran(self) -> list[LoadedPlugin]:
        """The plugins whose import ran in the last sweep: loaded, or failed (see ``failed_loads``)."""
        return [p for p in list(self._plugins.values()) if p.load_failed or (p.enabled and not p.deferred)]

    @_serialized_replacement
    def _lease_deferred_platform(self, manifest: PluginManifest, lookup_key: str) -> bool:
        """Publish the deferred loader as a ledger-owned lease; False when the registry refused it."""
        platform_name = self._platform_name_from_manifest(manifest)
        try:
            from gateway.platform_registry import platform_registry
            scope = self.scope_key

            def _loader(_manifest: PluginManifest = manifest) -> None:
                # Lock before checking cancellation: if an unload won the race it restored the predecessor
                # and this loader must publish nothing; if loading won, unload waits and disposes the set.
                with self._discovery_lock, _plugin_home_scope(self.owner_home):
                    if platform_registry.is_deferred_load_cancelled(platform_name, scope=scope):
                        return
                    self._load_plugin_scoped(_manifest)

            previous = platform_registry.snapshot_registration(platform_name, scope=scope)
            platform_registry.register_deferred(platform_name, _loader, scope=scope)
            # Lets the gateway config pass recognise an env-only setup (sms: TWILIO_*) without
            # importing the adapter; see gateway.platform_activation.
            platform_registry.note_activation_env(
                platform_name, [e.get("name") if isinstance(e, dict) else e for e in manifest.requires_env or ()])
            current = platform_registry.snapshot_registration(platform_name, scope=scope)
            if current[0] is None and current[1] is _loader:
                self._plugin_platform_names.add(platform_name)
                self._track_scoped_registration(
                    manifest, "platform", platform_name, platform_registry, current, previous,
                    finalize=lambda: self._remove_platform_name_if_unowned(platform_name),
                )
            logger.debug("Registered deferred platform loader: %s (plugin=%s)", platform_name, lookup_key)
        except Exception:
            logger.debug(
                "Deferred platform registration failed for '%s'; eager-loading", lookup_key, exc_info=True)
            return False
        return True

    def _register_deferred_platform_tools(self, manifest: PluginManifest, loaded: LoadedPlugin) -> None:
        """Register a deferred platform's *client* tools without its adapter. Deferring the plugin would
        otherwise defer its outbound tools too, so CLI/TUI processes (which never materialize platforms)
        would miss them in ``hermes tools`` / ``platform_toolsets``. Opt-in is explicit via ``provides_tools``;
        tools live in a ``tools`` submodule so ``__init__`` stays import-light.

        A platform plugin can ship two independent things: an inbound adapter (heavy — it imports the
        platform SDK) and outbound client tools the agent calls like any other tool. Deferring the plugin
        defers both, so in a CLI/TUI process the client tools never register at all: ``resolve_toolset()``
        returns ``[]``, the toolset is missing from the ``hermes tools`` checklist, and even an explicit
        ``platform_toolsets`` entry is dropped because the key is unknown. The same tools work in
        gateway/web processes only because those materialize every platform at startup (issue #78050).
        Opting in is explicit: the manifest must declare ``provides_tools`` (the field the plugin list and
        web server already read to name a plugin's tools, per #78538). Keying off the mere presence of a
        ``tools.py`` would opt a plugin in by accident — a platform is free to put internal helpers there —
        and would leave the contract invisible to anyone reading the manifest. ``tools.py`` remains where
        the code is imported from; ``provides_tools`` is what asks for it. A platform that does not declare
        the field is untouched and stays fully deferred.
        """
        from hermes_cli.plugins import PluginContext, _PLUGINS_DEBUG
        if not manifest.provides_tools:
            return
        lookup_key = manifest_key(manifest)
        # Never let a client-tool import break discovery — the platform stays deferred and behaves exactly
        # as it did before. But a broken tools.py produces the #78050 symptom itself (declared tools missing
        # from the session), so this has to be visible without turning on debug logging to find it. Where it
        # failed is the first thing an operator needs: nothing registered points at the import or the module
        # body, a partial run points at one tool's definition, and a full run that still raised points past
        # the registrations entirely.
        declared = list(manifest.provides_tools)
        plugin_dir = Path(manifest.path) if manifest.path else None
        if plugin_dir is None or not (plugin_dir / "tools.py").is_file():
            # Declared but undeliverable — staying quiet reproduces the very symptom this fixes.
            logger.warning(
                # Staying quiet here reproduces the exact symptom this path exists to fix — tools the
                # manifest promises, silently absent from the session (#78050) — so say so.
                "Plugin '%s' declares provides_tools %s but has no tools.py; "
                "those tools will not be available in CLI/TUI sessions.", lookup_key, declared,
            )
            return
        before = set(self._plugin_tool_names)  # lets the failure path credit partial registrations

        def _credit() -> list[str]:
            """Attribute every tool registered since ``before`` to this plugin."""
            registered = [t for t in list(self._plugin_tool_names) if t not in before]
            if registered:
                loaded.tools_registered = registered
                self._predeclared_tools[lookup_key] = registered
            return registered

        try:
            module = self._load_directory_module(manifest)
            # Record the module even if nothing registers: the package body has run, so materializing the
            # adapter later must reuse it rather than execute it twice.
            loaded.module = module
            self._predeclared_modules[lookup_key] = module
            tools_module = importlib.import_module(f"{module.__name__}.tools")
            register_tools = getattr(tools_module, "register_tools", None)
            if register_tools is None:
                logger.warning(
                    "Plugin '%s' declares provides_tools %s but its tools.py "
                    "has no register_tools(ctx); those tools will not be "
                    "available in CLI/TUI sessions.", lookup_key, declared,
                )
                return
            register_tools(PluginContext(manifest, self))
            registered = _credit()
            logger.debug(
                "Deferred platform '%s': pre-registered %d client tool(s) %s", lookup_key, len(registered),
                registered,
            )
        except (Exception, SystemExit) as exc:
            # Tools registered before the raise are live: credit them or `hermes plugins list` under-reports
            # (and _load_plugin's later diff would miss them too). Never break discovery (the platform stays
            # deferred), but a broken tools.py IS the symptom, so warn — and say where it failed first.
            partial, total = _credit(), len(declared)
            complete = len(partial) >= total
            scope = (
                f"before registering any of its {total} declared tool(s)" if not partial
                else f"after registering all {total} declared tool(s)" if complete
                else f"after registering {len(partial)} of {total} declared tool(s)"
            )
            logger.warning(
                "Plugin '%s': client-tool pre-registration failed %s (%s).%s", lookup_key, scope, exc,
                "" if complete else " The remainder will be missing from CLI/TUI sessions.",
                exc_info=_PLUGINS_DEBUG,
            )

    def _warn_python_dependencies(self, manifest: PluginManifest) -> None:
        """Report missing dependencies without installing during discovery.

        Plugin admission and PM repair own dependency changes. When the generation PM selected since this
        process booted carries them (a platform plugin installed at gateway start, or by Desktop while the
        gateway runs), this process adopts it first (``pm.environments_adopt.adopt_published``: only when
        nothing it already imported would change), so the plugin loads now instead of after a restart.
        """
        missing = missing_python_dependencies(manifest)
        if not missing:
            return
        key = manifest_key(manifest)
        if installed_in_selected_environment(missing) and adopt_published_dependencies():
            missing = missing_python_dependencies(manifest)
            if not missing:
                logger.info("Plugin %s: loaded its Python dependencies from the dependency environment "
                            "published after this process started.", key)
                return
        if installed_in_selected_environment(missing):
            logger.warning(
                "Plugin %s's Python dependencies were installed after this process started: %s. "
                "A running process never switches dependency environments; restart Hermes "
                "(hermes gateway restart for the gateway) to load them.",
                key, ", ".join(missing),
            )
        else:
            logger.warning(
                "Plugin %s declares Python dependencies that are not "
                "installed: %s. For an enabled plugin, run hermes pm repair, "
                "then restart Hermes. Discovery does not install dependencies.",
                key, ", ".join(missing),
            )

    def _validate_plugin_config_schema(self, manifest: PluginManifest) -> None:
        """Warn (never block) on plugins.entries.<id> settings that violate config_schema.

        See #64165.
        """
        if not manifest.config_schema:
            return
        plugin_id = manifest_key(manifest)
        settings: Mapping[str, Any] = {}
        try:
            from hermes_cli.config import load_config
            entry = _plugin_settings_entry(load_config() or {}, plugin_id) or {}
            raw = entry.get("settings")
            if not isinstance(raw, Mapping):
                raw = entry.get("config")  # migration fallback mirroring ctx.get_config
            settings = raw if isinstance(raw, Mapping) else {}
        except Exception:
            settings = {}
        for warning in validate_config_schema(plugin_id, manifest.config_schema, settings):
            logger.warning("Plugin %s config: %s", plugin_id, warning)

    def _load_plugin(self, manifest: PluginManifest) -> None:
        """Import a plugin module and call its ``register(ctx)`` function."""
        with self._discovery_lock, _plugin_home_scope(self.owner_home):
            self._load_plugin_scoped(manifest)

    def _load_plugin_scoped(self, manifest: PluginManifest) -> None:
        """Load one plugin with the manager's home bound as current."""
        from hermes_cli.plugins import LoadedPlugin, PluginContext, _PLUGINS_DEBUG
        loaded = LoadedPlugin(manifest=manifest)
        plugin_key = manifest_key(manifest)
        logger.debug(
            "Loading plugin '%s' (source=%s, kind=%s, path=%s)",
            plugin_key, manifest.source, manifest.kind, manifest.path,
        )
        if manifest.portable:
            self._load_portable_plugin(manifest, loaded)
            return
        # Version gate: skip cleanly (no import, no traceback) on a version mismatch.
        reason = hermes_fit_error(manifest)
        if reason:
            loaded.error = reason
            logger.warning("Plugin '%s' skipped: %s", plugin_key, reason)
            from hermes_cli.plugins_overrides import warn_if_override

            warn_if_override(manifest)  # skipped, not failed: the remedy line still names the copy
            self._plugins[plugin_key] = loaded
            return
        registration_start = len(self._registration_order)
        base_module_name = self._policy_module_name(manifest)
        in_host = self._runs_in_plugin_host(manifest)
        pinned = (
            self._pinned_package(manifest)
            if (not in_host and plugin_key not in self._predeclared_modules
                and manifest.source in {"user", "project", "bundled"}
                and not self._is_manifest_only_language_pack(manifest))
            else None
        )
        module_name, kept, running = base_module_name, False, False
        if pinned is not None:
            module_name, kept = _activation_name(base_module_name, *pinned[:3])
            running = not kept and module_name in sys.modules
            self._settle_unloaded_packages(base_module_name, module_name)
        self._track_tool_override_policy(manifest, module_name)
        ctx = PluginContext(manifest, self)

        def _import_and_register() -> bool:
            """Import + register() — the part a plugin controls, so the part the deadline covers."""
            try:
                # Declared language packs register before any plugin code runs, inside the same ledger slice
                # so a failing register() unwinds them too.
                self._register_declared_locales(manifest, ctx)
                if in_host and not self._is_manifest_only_language_pack(manifest):
                    self._plugin_host().load(manifest, ctx, module_name=module_name,
                                             entrypoint=manifest.source not in {"user", "project"})
                    return True
                # Reuse a deferred platform's already-imported package so its body doesn't run twice.
                # See #78050.
                module = self._predeclared_modules.pop(plugin_key, None)
                if module is None and manifest.source in {"user", "project", "bundled"}:
                    if self._is_manifest_only_language_pack(manifest):
                        return True  # pure pack: locales/ is the whole plugin, no register() to run
                    module = self._initial_package(manifest, module_name, loaded, pinned, kept)
                elif module is None:
                    module = self._load_entrypoint_module(manifest)
                register_fn = None
                if module is not None and not isinstance(module, types.ModuleType) and callable(module):
                    # An entry point declared as ``module:function`` resolves to the function object itself via
                    # ``ep.load()``, not its module (#72052).
                    register_fn = module
                    module = sys.modules.get(getattr(register_fn, "__module__", ""))
                loaded.module = module
                if register_fn is None:
                    register_fn = registration(module)
                if register_fn is None:
                    loaded.error = "no register() function"
                    logger.warning("Plugin '%s' has no register() function", manifest.name)
                    from hermes_cli.plugins_overrides import warn_if_override

                    warn_if_override(manifest)  # skipped, not failed: the remedy line still names the copy
                    return False
                register_fn(ctx)
                if legacy_entry(module):
                    self.legacy_notices.report(plugin_key, manifest.source)
                return True
            finally:
                if pinned is not None and not kept and ctx._load_abandoned:
                    _evict_modules(module_name)

        try:
            if run_with_load_deadline(plugin_key, ctx, _import_and_register):
                self._attribute_registrations(loaded, plugin_key, registration_start)
                self._publish_staged_registrations(ctx)
                loaded.enabled = True
                from hermes_cli.plugins_ledger import _loaded_hook_source

                self._drop_fallback_hooks(_loaded_hook_source(loaded))
        except (Exception, SystemExit) as exc:
            # SystemExit too: a plugin module with an unguarded ``main()``/``sys.exit()`` must not take the
            # whole process (and every other plugin's registry) down with it; KeyboardInterrupt still propagates.
            # PluginLoadTimeout lands here as well: the abandoned worker's later registrations are refused
            # by ``ctx``, and whatever it registered before hanging is disposed below.
            owned = [r for r in self._registration_order if r.plugin_key == plugin_key]
            self._dispose_registrations(owned)
            self._forget_registrations(owned)
            loaded.error = _load_error_text(exc)
            loaded.load_failed = True
            if ctx._load_abandoned:
                _HUNG_LOADS.add(module_name)
            loaded.missing_module = missing_module_name(exc)
            # register() may have subscribed before raising; a failed plugin must leave no callable reachable
            # from later event dispatch.
            self._remove_plugin_subscriptions(plugin_key)
            logger.warning("Failed to load plugin '%s': %s", manifest.name, _load_error_text(exc), exc_info=_PLUGINS_DEBUG)
            from hermes_cli.plugins_overrides import warn_if_override

            warn_if_override(manifest)  # a user copy of a bundled plugin: the remedy, on every attempt path
        # The failure path swept this plugin's whole ledger (not just the registration_start slice), so
        # discovery-time pre-registrations are gone too.
        # There is no live tool left to credit — attribution and the registry agree at zero. Only the
        # success path pops _predeclared_tools, so drop the entry here rather than let the bookkeeping
        # outlive the load attempt (#78050).
        if not loaded.enabled:
            self._predeclared_tools.pop(plugin_key, None)
            # A failed setup() costs a kept package nothing, and a library without register() stays importable.
            # So does one whose earlier activation may still run a call: it finds its own code under the name.
            if pinned is not None and not kept and loaded.load_failed and not (running and not ctx._load_abandoned):
                _evict_modules(module_name)
        self._plugins[plugin_key] = loaded

    @staticmethod
    def _is_manifest_only_language_pack(manifest: PluginManifest) -> bool:
        """A ``provides_locales`` plugin with no ``__init__.py`` is complete without Python — like a
        manifest-only desktop plugin, it loads from its declared files alone."""
        return bool(manifest.provides_locales and manifest.path
                    and not (Path(manifest.path) / "__init__.py").is_file())

    def _register_declared_locales(self, manifest: PluginManifest, ctx) -> None:
        """``provides_locales`` -> ``ctx.register_locale_dir(<plugin>/locales)``; a declared id with no file
        is a warning (the pack promised a language it does not ship), never a load failure."""
        if not manifest.provides_locales or not manifest.path:
            return
        locales_dir = Path(manifest.path) / "locales"
        handles = ctx.register_locale_dir(locales_dir, metadata=manifest.locale_metadata)
        registered = {handle.key.split(".", 1)[0] for handle in handles}
        for lang_id in manifest.provides_locales:
            if lang_id not in registered:
                logger.warning("Plugin '%s' declares provides_locales %r but %s has no %s.yaml",
                               manifest.name, lang_id, locales_dir, lang_id)

    def _runs_in_plugin_host(self, manifest: PluginManifest) -> bool:
        """``plugins.isolation: host`` sends every non-bundled Python plugin to the profile's host."""
        from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
        return manifest.source != "bundled" and isolation_mode() == ISOLATION_HOST

    def _plugin_host(self) -> Any:
        """This manager's plugin host (one process per profile home), created on first use. Creation
        is atomic, so concurrent first callers share one host (which starts its process once); a
        failed creation stores nothing, and the next caller tries again."""
        host = getattr(self, "_plugin_host_instance", None)
        if host is None:
            from hermes_cli.plugin_host import PluginHost
            with _PLUGIN_HOST_CREATE_LOCK:
                host = getattr(self, "_plugin_host_instance", None)
                if host is None:
                    host = self._plugin_host_instance = PluginHost(self)
        return host

    def _running_plugin_host(self) -> Any:
        """This manager's plugin host when its process is running, else None (never creates one)."""
        host = getattr(self, "_plugin_host_instance", None)
        return host if host is not None and host.alive else None

    def _track_tool_override_policy(self, manifest: PluginManifest, module_name: str) -> None:
        """Install the plugin's tool-override policy in tools.registry as a ledger-owned lease."""
        from hermes_cli.plugins import PluginContext
        from tools.registry import registry as _registry
        scope = self.scope_key
        with replacement_coordinator.transaction():
            previous_policy = _registry.snapshot_plugin_override_policy(module_name, scope=scope)
            current_policy = _registry.register_plugin_override_policy(
                module_name, PluginContext(manifest, self)._tool_override_allowed(""), scope=scope,
            )
            policy_lease = replacement_coordinator.acquire(
                ("tool_override_policy", scope, module_name), current=current_policy,
                previous=previous_policy,
                restore=lambda replacement: _registry.restore_plugin_override_policy(
                    module_name, current_policy, replacement, scope=scope,
                ),
            )
            self._track_registration(manifest, "tool_override_policy", module_name, policy_lease.dispose)

    def _attribute_registrations(
        self, loaded: LoadedPlugin, plugin_key: str, registration_start: int
    ) -> None:
        """Fill ``loaded.*_registered`` from the ledger slice this plugin's register() produced."""
        registrations = [
            r for r in self._registration_order[registration_start:]
            if r.plugin_key == plugin_key and r.active
        ]

        def _keys(kind: str) -> list[str]:
            return [r.key for r in registrations if r.kind == kind]

        # Discovery-time tools predate registration_start; credit them back or `hermes plugins list`
        # under-reports once the deferred adapter materializes.
        predeclared = [t for t in self._predeclared_tools.pop(plugin_key, []) if t in self._plugin_tool_names]
        loaded.tools_registered = predeclared + [k for k in _keys("tool") if k not in predeclared]
        loaded.hooks_registered = _keys("hook")
        loaded.middleware_registered = _keys("middleware")
        loaded.commands_registered = _keys("command")
        logger.debug(
            "  registered: %d tool(s), %d hook(s), %d middleware, %d slash command(s), %d CLI command(s)",
            len(loaded.tools_registered), len(loaded.hooks_registered),
            len(loaded.middleware_registered), len(loaded.commands_registered),
            sum(1 for c in list(self._cli_commands) if c in _keys("cli_command")),
        )

    def _load_portable_plugin(self, manifest: PluginManifest, loaded: LoadedPlugin) -> None:
        """Load validated portable components without importing Python code."""
        from hermes_cli.plugins import PluginContext
        lookup_key = manifest_key(manifest)
        try:
            from hermes_cli.agent_plugins import load_agent_plugin
            package = load_agent_plugin(
                Path(manifest.path), get_hermes_home() / "plugin-data" / manifest.data_namespace)
            ctx = PluginContext(manifest, self)
            for diagnostic in package.diagnostics:
                logger.warning("Agent Plugin '%s' [%s]: %s", lookup_key, diagnostic.scope, diagnostic.message)
            for skill in package.skills:
                try:
                    ctx.register_skill(skill.name, skill.skill_md, skill.description, skill.frontmatter)
                except Exception as exc:
                    logger.warning("Agent Plugin '%s' skill '%s' skipped: %s", lookup_key, skill.name, exc)
            from hermes_cli.agent_plugins import _clear_liveness, _set_liveness
            from hermes_platform import declaration
            registered: list[str] = []
            try:
                for server_name, config in package.mcp_servers.items():
                    internal_name = portable_mcp_server_name(lookup_key, server_name)
                    if internal_name in self._portable_mcp_servers:
                        logger.warning("Agent Plugin '%s' MCP server '%s' skipped: name already taken by plugin '%s'; rename one server",
                                       lookup_key, internal_name, self._portable_mcp_server_plugins.get(internal_name, "?"))
                        continue
                    self._portable_mcp_servers[internal_name] = dict(config)
                    self._portable_mcp_server_plugins[internal_name] = lookup_key
                    server_decl = package.server_declarations.get(server_name)
                    if server_decl is not None:
                        declaration.register(internal_name, server_decl.declaration)
                        _set_liveness(internal_name, server_decl.liveness)
                    registered.append(internal_name)
                for internal_name in registered:
                    def release(name: str = internal_name) -> None:
                        self._portable_mcp_servers.pop(name, None)
                        self._portable_mcp_server_plugins.pop(name, None)
                        declaration.unregister(name)
                        _clear_liveness(name)

                    self._track_registration(manifest, "portable_mcp", internal_name, release)
                loaded.enabled = True
            except BaseException:
                for internal_name in registered:
                    self._portable_mcp_servers.pop(internal_name, None)
                    self._portable_mcp_server_plugins.pop(internal_name, None)
                    declaration.unregister(internal_name)
                    _clear_liveness(internal_name)
                raise
        except (Exception, SystemExit) as exc:
            loaded.error = _load_error_text(exc)
            logger.warning("Agent Plugin '%s' disabled: %s", lookup_key, loaded.error)
        self._plugins[lookup_key] = loaded

    def _directory_module_name(self, manifest: PluginManifest) -> str:
        """Profile-safe import namespace for a directory plugin: the bare ``hermes_plugins.<slug>`` for the
        first scope that claims it, a ``__home_<digest>`` suffix for any other scope."""
        slug = manifest_key(manifest).replace("/", "__").replace("-", "_")
        bare_name = f"{_NS_PARENT}.{slug}"
        with _MODULE_NAMESPACE_LOCK:
            if _BARE_MODULE_SCOPE.setdefault(bare_name, self.scope_key) == self.scope_key:
                return bare_name
            return f"{bare_name}{_home_module_suffix(self.scope_key)}"

    def _policy_module_name(self, manifest: PluginManifest) -> str:
        """Return the module prefix whose callbacks inherit plugin policy."""
        if manifest.source == "entrypoint" and manifest.path:
            module_name = str(manifest.path).partition(":")[0].strip()
            if module_name:
                return module_name
        return self._directory_module_name(manifest)

    @staticmethod
    def _managed_package(manifest: PluginManifest, record: Any) -> tuple[Path, tuple[int, str]] | None:
        if (manifest.source == "user" and manifest.kind == "standalone" and manifest.path
                and (version := publication_id(record)) is not None
                and Path(manifest.path) == Path(get_hermes_home()) / "plugins" / manifest.name):
            return Path(manifest.path), version
        return None

    def _stage_managed_sources(self, staged: dict[str, tuple[dict[str, bytes], bool] | None], winners: dict[str, PluginManifest],
                               index: dict, disabled: set[str], enabled: set[str] | None) -> None:
        keys = frozenset(winners)
        for key, manifest in winners.items():
            package = self._managed_package(manifest, index.get(key))
            if (package is None or manifest.portable or self._is_manifest_only_language_pack(manifest)
                    or gate_manifest(manifest, disabled, enabled, keys).action != "load"
                    or hermes_fit_error(manifest) or self._runs_in_plugin_host(manifest)):
                continue
            # A teardown callback can change the directory before activation. Only the
            # publication index invalidates the batch.
            staged[key] = installed_sources(*package)

    def _pinned_package(self, manifest: PluginManifest) -> tuple[Path, tuple[int, str], dict[str, bytes], bool] | None:
        """``(directory, version, sources, still as published)`` of a package an install receipt covers, else None."""
        key = manifest_key(manifest)
        package = self._managed_package(manifest, (self._publication_index or {}).get(key))
        if package is None:
            return None
        pinned = self._staged_sources[key] if key in self._staged_sources else installed_sources(*package)
        return None if pinned is None else (*package, *pinned)

    @staticmethod
    def _settle_unloaded_packages(base_name: str, current: str) -> None:
        """Every unloaded SDK package but *current* was replaced: it goes once its last handler does."""
        for name in tuple(_EarlierName.loaded.get(_stable_name(base_name), ())):
            module = sys.modules.get(name)
            archive = vars(module).get("__plugin_archive__") if module is not None else None
            if module is None or not isinstance(archive, _FrozenPackage) or not archive.unloaded:
                continue
            archive.unloaded = False
            if name != current:
                retire_package(module, [handler for ref in archive.handlers if (handler := ref()) is not None])

    def _initial_package(self, manifest: PluginManifest, name: str, loaded: LoadedPlugin,
                         pinned: tuple[Path, tuple[int, str], dict[str, bytes], bool] | None,
                         kept: bool = False) -> types.ModuleType:
        if pinned is None:
            return self._load_directory_module(manifest, module_name=name)
        directory, version, sources, attested = pinned
        loaded.publication = version if attested else None
        module = _import_frozen(directory, name, sources, again=not kept)
        archive = vars(module).get("__plugin_archive__")
        if isinstance(archive, _FrozenPackage) and archive.version is None:
            from hermes_cli.plugin_sdk import _declaration
            from providers.plugin_reload import tree_fingerprint

            archive.version = version
            if _declaration(module) is not None:
                archive.fingerprint = tree_fingerprint(directory)
        return module

    def _load_directory_module(
        self, manifest: PluginManifest, *, module_name: Optional[str] = None,
    ) -> types.ModuleType:
        """Import a directory plugin as ``hermes_plugins.<slug>`` (slug from ``manifest.key`` so
        ``image_gen/openai`` cannot collide with ``tts/openai``)."""
        if manifest.path is None:
            raise ValueError("A directory plugin requires a path")
        return load_package(Path(manifest.path), module_name or self._directory_module_name(manifest))

    def _load_entrypoint_module(self, manifest: PluginManifest) -> types.ModuleType | Callable[..., Any]:
        """Load a pip-installed plugin via its entry-point reference: the module for a bare ``module`` target,
        the referenced attribute (normally ``register``) for the ``module:function`` form."""
        for ep in _select_entry_point_group(importlib.metadata.entry_points(), ENTRY_POINTS_GROUP):
            if ep.name == manifest.name:
                return ep.load()
        raise ImportError(f"Entry point '{manifest.name}' not found in group '{ENTRY_POINTS_GROUP}'")
