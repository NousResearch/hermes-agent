"""Where the user config layer lives: the ``ConfigBackend`` seam (config-config design §4.1, D10/D11).

Every read and write of a profile's user ``config.yaml`` goes through the backend returned by
:func:`get_config_backend` (``scripts/check_config_yaml_readers.py`` and
``scripts/check_config_yaml_writers.py`` reject direct file access elsewhere). The key per call is
the hermes home (profile): one multiplexed process serves N profiles, and every config cache
already keys on the config path, so a backend keeps per-home state.

:class:`FileBackend` (the default) is today's behaviour byte for byte:
the version is the ``file_signature`` stat tuple, reads are ``open`` + ``fast_safe_load`` and raise
exactly what those raise (``FileNotFoundError`` for an absent file, ``OSError``, YAML errors), and
writes are the ruamel round-trip writers in ``utils``. Callers keep their own error handling, so a
backend whose layer always exists simply never takes the "no file" branches. Every other kind
(``HERMES_CONFIG_BACKEND=<kind>``, e.g. ``remote``) is the package ``plugins/config_backends/<kind>/``,
whose ``get_backend()`` returns the instance; this module names no backend beyond that.

The managed scope (``/etc/hermes``) is NOT a backend concern: it stays an overlay applied on top of
whatever user layer the backend returns.
"""
from __future__ import annotations

import contextlib
import contextvars
import importlib
import os
import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Union, runtime_checkable

from hermes_cli import config_backend_selection

CONFIG_FILENAME = "config.yaml"
BACKEND_ENV = "HERMES_CONFIG_BACKEND"

PathLike = Union[str, "os.PathLike[str]"]


@dataclass(frozen=True)
class UserLayer:
    """One read of a profile's user layer."""
    doc: Any                    # the parsed root as written (None for an empty document)
    version: tuple[Any, ...]    # the cache signature this doc was read at (etag for a remote backend)
    locks: Mapping[str, str] = field(default_factory=dict)   # dotted prefix -> level that locks it
    provenance: str = ""        # where the doc came from, for diagnostics


@dataclass(frozen=True)
class Changes:
    """A write to one profile's user layer.

    ``document`` replaces the whole user-layer document (``atomic_config_write``: the file backend
    merges it onto the on-disk document, comment-preserving); ``set`` / ``unset`` are dotted keys
    applied atomically (``atomic_roundtrip_yaml_patch`` on the file backend: ``None`` in ``set``
    writes an explicit YAML ``null``; keys in ``unset`` are deleted). A backend applies ``document`` first.
    """
    document: Optional[dict] = None
    set: Mapping[str, Any] = field(default_factory=dict)
    unset: tuple[str, ...] = ()
    extra_content_on_create: Optional[str] = None


@runtime_checkable
class ConfigBackend(Protocol):
    name: str

    def read_user_doc(self, home: Path) -> Any:
        """The parsed user layer as written (None for an empty document); version checks are separate."""
        ...

    def read_user_doc_readonly(self, home: Path) -> Any:
        """``read_user_doc(home)`` re-read only when ``version`` changes; never mutate it."""
        ...

    def version(self, home: Path) -> tuple[Any, ...]:
        """Cheap change signature; changes whenever the user layer does."""
        ...

    def cache_version(self, home: Path, version: tuple[Any, ...]) -> tuple[Any, ...]:
        """``version`` (just taken) plus whatever a cache needs to tell apart writes it cannot see."""
        ...

    def published_version(self, home: Path) -> Optional[tuple[Any, ...]]:
        """The rotation-comparable version without initializing anything: bounded on a local
        backend, and a cold remote raises ConfigBackendUnavailable instead of booting, so a
        foreground read can defer the boot to its background warm."""
        ...

    def exists(self, home: Path) -> bool: ...

    def probe_readable(self, home: Path) -> None:
        """Raise ``OSError`` while the user layer cannot be read; no parse."""
        ...

    def write_changes(self, home: Path, changes: Changes) -> None: ...

    def locked(self, home: Path, dotted: str) -> Optional[str]:
        """The level that locks ``dotted`` (prefix-aware), or None."""
        ...

    def supports_file_tooling(self) -> bool:
        """Whether tools that copy/edit/back up the config FILE (profile clone, backup/restore,
        ``config edit``, last-known-good backups, ``migrate_config`` write-back) may run."""
        ...

    def honors_managed_config(self) -> bool:
        """Whether the managed ``/etc/hermes/config.yaml`` overlay applies (D18: not in remote mode)."""
        ...

    def boot(self, home: Path) -> None:
        """Called once per ``load_hermes_dotenv`` after the ``.env`` loads and before the first
        config read (design §4.4): a backend that fetches config does it here, failing closed."""
        ...

    def protected_env_names(self) -> frozenset:
        """Env names no external secret source may supply (the plane credential, D32)."""
        ...

    def deployment_env_names(self) -> frozenset:
        """Non-secret env names that select and address this backend (see :func:`deployment_env_names`)."""
        ...

    def bootstrap_env_names(self) -> frozenset:
        """Env names published from the launch home's and the managed ``.env`` before the first
        config read (design §4.4 steps 1-2): what this backend needs to select, address and
        authenticate itself before any config exists."""
        ...

    def preserve_read_base(self) -> contextlib.AbstractContextManager:
        """A context in which a read does not become the base a later document save is diffed
        against (see :func:`keeping_read_base`)."""
        ...

    def doctor_warnings(self, home: Path) -> tuple:
        """``(warning, hint, issue)`` triples ``hermes doctor`` reports after a successful read."""
        ...

    def apply_in_memory(self, home: Path, doc: dict) -> None:
        """Replace the user layer in memory only (in-memory migration, D12). Only called for a
        backend without file tooling; nothing is sent or written."""
        ...

    def describe(self, home: Path) -> str:
        """One line naming where the user layer comes from and its state (status line, doctor)."""
        ...

    def destination(self, home: Path) -> str:
        """Where a write lands, for a user-facing "saved in ..." line (no state, no network)."""
        ...


class ConfigBackendUnavailable(SystemExit):
    """The selected backend cannot serve config. A ``SystemExit`` on purpose: many config readers
    fail open with ``except Exception`` → defaults, and serving defaults instead of the selected
    backend's config is exactly the silent failure this must not become. ``reentered``: the read came
    from the first load of that same config, on its thread."""

    reentered = False


class ConfigWriteError(RuntimeError):
    """A config write the backend refused or could not complete; nothing was changed. ``code`` is
    a machine code (the plane's ``error`` for a remote refusal)."""

    def __init__(self, message: str, *, code: str = "config_write_failed") -> None:
        super().__init__(message)
        self.code = code


class ConfigVersionConflictError(ConfigWriteError):
    """Optimistic concurrency refusal: config changed since the caller's ``expected_version``."""

    def __init__(self, message: str = "Configuration was modified since last read. Reload and retry.") -> None:
        super().__init__(message, code="config_version_conflict")


class ConfigLockedError(ConfigWriteError):
    """The write touches a path locked by an upper level (D7, D10)."""

    def __init__(self, path: str, locked_by: str, message: Optional[str] = None) -> None:
        super().__init__(message or f"{path} is locked by the {locked_by} level", code="config_key_locked")
        self.path = path
        self.locked_by = locked_by


class ConfigValueError(ConfigWriteError):
    """A value the backend cannot store (a YAML-only type, a secret literal); nothing was sent."""

    def __init__(self, message: str, *, code: str = "config_value_invalid") -> None:
        super().__init__(message, code=code)


def user_config_ignored() -> bool:
    """``--ignore-user-config`` / ``HERMES_IGNORE_USER_CONFIG=1``."""
    return os.environ.get("HERMES_IGNORE_USER_CONFIG") == "1"


class ConfigIgnoredError(ConfigWriteError):
    """A config write while :func:`user_config_ignored`."""

    def __init__(self) -> None:
        super().__init__("config.yaml is ignored in this run (--ignore-user-config, --safe-mode): "
                         "start Hermes without it to change settings", code="config_ignored")


def refuse_ignored_write() -> None:
    if user_config_ignored():
        raise ConfigIgnoredError()


def file_mode_manager(path: Path) -> str | None:
    """Use the config destination, not the launcher, for cross-profile writes."""
    from hermes_cli.profile_env import is_process_home
    from hermes_constants import get_hermes_home, get_managed_system
    # A backup or staging directory is not itself a profile home.
    home = path.parent if path.name == CONFIG_FILENAME else get_hermes_home()
    return get_managed_system(home, use_process_env=is_process_home(home))


def nixos_manages_config_mode(path: Path) -> bool:
    return path.name == CONFIG_FILENAME and file_mode_manager(path) == "nixos"


def finish_interactive_config_save(path: Path) -> None:
    """Keep interactive saves owner-only except where NixOS manages the file mode.

    The YAML writer already preserves existing permissions. A final chmod by
    another group member would lock the service out of its next settings merge.
    """
    if not nixos_manages_config_mode(path):
        with contextlib.suppress(OSError, NotImplementedError):
            os.chmod(path, 0o600)


def keeps_other_access(path: Path, *, in_containers: bool = False) -> bool:
    """Whether :func:`drop_other_access` leaves *path* alone."""
    from hermes_constants import _container_or_chmod_skipped
    skipped = os.environ.get("HERMES_SKIP_CHMOD") if in_containers else _container_or_chmod_skipped()
    return file_mode_manager(path) is not None or bool(skipped)


def drop_other_access(path: Path, *, in_containers: bool = False) -> None:
    """Strip world bits from a just-written config file (#59726).

    The round-trip writers carry the file's existing mode across the atomic replace, so a
    config.yaml that was ever world-readable/writable stayed that way through every writer except
    ``save_config``. Writers that bypass ``FileBackend.write_path`` (migrations, restores,
    clones) call this after their own write. Only the "other" bits go: group bits and setgid stay for shared-group homes.
    Managed installs and containers keep their deliberate modes, as in ``config._secure_file``.
    ``in_containers`` narrows there too, unless ``HERMES_SKIP_CHMOD`` is set: for a copy Hermes made
    itself, which no mount or other service user needs world access to.
    """
    if keeps_other_access(path, in_containers=in_containers):
        return
    try:
        mode = path.stat().st_mode & 0o7777
        if mode & 0o007:
            os.chmod(path, mode & ~0o007)
    except (OSError, NotImplementedError):
        pass


_WRITE_LOCK_HOLDERS: dict[str, threading.local] = {}
_WRITE_LOCK_GUARD = threading.Lock()


@contextlib.contextmanager
def path_write_lock(target_path: Path, label: str = "environment"):
    """Serialize a local read-modify-write. Order: CONFIG_MUTATION_LOCK → _CONFIG_LOCK → config → env.

    Each canonical lock file has its own reentrancy tracker: a nested save may target another profile.
    """
    from hermes_cli.auth import _file_lock
    from hermes_cli.auth_store_paths import _resolved_key, store_lock_path
    from pm.filesystem import lock_matches_path

    for _ in range(3):
        lock_path = store_lock_path(target_path, append_suffix=True)
        key = _resolved_key(lock_path)
        with _WRITE_LOCK_GUARD:
            holder = _WRITE_LOCK_HOLDERS.setdefault(key, threading.local())
        message = f"Timed out waiting for the {label} file lock ({target_path})"
        with _file_lock(lock_path, holder, 15.0, message) as handle:
            # Publication can replace a symlink, or a directory swap can replace
            # the lock file without changing its canonical path.
            current = store_lock_path(target_path, append_suffix=True)
            if _resolved_key(current) == key and (handle is None or lock_matches_path(handle.fileno(), current)):
                yield
                return
    raise OSError(f"The {label} lock path kept changing ({target_path})")


class FileBackend:
    """The user layer is ``<home>/config.yaml`` on local disk."""

    name = "file"

    # Path-level primitives: the file backend's whole behaviour, also used for explicit files
    # that are not a home's config.yaml (see ``_route``).
    @staticmethod
    def version_path(path: Path) -> tuple[int, int, int, int]:
        st = path.stat()  # before the import: a missing file must not need the utils stack (PM runtime)
        from utils import file_signature
        return file_signature(st)

    @staticmethod
    def read_path(path: Path) -> Any:
        from utils import fast_safe_load
        with open(path, encoding="utf-8-sig") as f:
            return fast_safe_load(f)

    @staticmethod
    def read_path_readonly(path: Path) -> Any:
        from utils import load_yaml_file_readonly
        return load_yaml_file_readonly(path)

    @staticmethod
    def write_path(path: Path, changes: Changes) -> None:
        import utils
        from utils.files import atomic_roundtrip_yaml_patch
        if changes.document is not None:
            utils.atomic_roundtrip_yaml_save(
                path, changes.document, extra_content_on_create=changes.extra_content_on_create
            )
        if changes.set or changes.unset:
            # Single non-null set or single unset routes through atomic_roundtrip_yaml_update so
            # existing hooks/mocks on that symbol stay effective; multi-key batches and explicit
            # YAML-null sets apply in ONE atomic round-trip load + replace.
            if len(changes.set) == 1 and not changes.unset:
                ((key, value),) = changes.set.items()
                if value is not None:
                    utils.atomic_roundtrip_yaml_update(path, key, value)
                else:
                    atomic_roundtrip_yaml_patch(path, set_keys=changes.set)
            elif len(changes.unset) == 1 and not changes.set:
                utils.atomic_roundtrip_yaml_update(path, changes.unset[0], None)
            else:
                atomic_roundtrip_yaml_patch(
                    path, set_keys=changes.set, unset_keys=changes.unset
                )
        drop_other_access(path)

    def config_path(self, home: Path) -> Path:
        return Path(home) / CONFIG_FILENAME

    def read_user_doc(self, home: Path) -> Any:
        return self.read_path(self.config_path(home))

    def read_user_doc_readonly(self, home: Path) -> Any:
        return self.read_path_readonly(self.config_path(home))

    def version(self, home: Path) -> tuple[int, int, int, int]:
        return self.version_path(self.config_path(home))

    def cache_version(self, home: Path, version: tuple[Any, ...]) -> tuple[Any, ...]:
        # utils.file_cache_version's rule. ``version`` is config_version's opaque token, so the
        # racy test takes the file's own signature. A worker whose config is a frozen snapshot
        # never opens its profile's config.yaml, so its key stays stat-only.
        from agent.safe_worker_policy import worker_config_snapshot
        from utils import racy_content_digest
        if worker_config_snapshot() is not None:
            return (*version, "")
        return (*version, racy_content_digest(self.config_path(home), self.version(home)))

    def published_version(self, home: Path) -> Optional[tuple[Any, ...]]:
        """``cache_version`` — already bounded here: one stat plus its conditional racy content
        digest (the bytes are read only while the signature is still racily fresh), never a
        network read. An absent config answers None, the same token
        :func:`config_cache_version_or_none` stores, so rotation compares like with like."""
        try:
            return self.cache_version(home, self.version(home))
        except OSError:
            return None

    def exists(self, home: Path) -> bool:
        return self.config_path(home).exists()

    def probe_readable(self, home: Path) -> None:
        path = self.config_path(home)
        with open(path, "rb") as f:
            f.read(1)

    def write_changes(self, home: Path, changes: Changes) -> None:
        path = self.config_path(home)
        if changes.document is None and not changes.set and not path.exists():
            return  # deleting an absent key must not create a home or lock file
        with path_write_lock(path, "config") if path.name == CONFIG_FILENAME else contextlib.nullcontext():
            self.write_path(path, changes)

    def locked(self, home: Path, dotted: str) -> Optional[str]:
        return None  # a local file has no levels; the managed scope is a separate overlay

    def supports_file_tooling(self) -> bool:
        return True

    def honors_managed_config(self) -> bool:
        return True

    def boot(self, home: Path) -> None:
        return None

    def protected_env_names(self) -> frozenset:
        return frozenset()

    def deployment_env_names(self) -> frozenset:
        return frozenset()

    def bootstrap_env_names(self) -> frozenset:
        return frozenset()

    def preserve_read_base(self) -> contextlib.AbstractContextManager:
        return contextlib.nullcontext()

    def doctor_warnings(self, home: Path) -> tuple:
        return ()

    def apply_in_memory(self, home: Path, doc: dict) -> None:
        raise NotImplementedError("the file backend persists migrations to config.yaml")

    def describe(self, home: Path) -> str:
        return str(self.config_path(home))

    def destination(self, home: Path) -> str:
        return str(self.config_path(home))


_FILE_BACKEND = FileBackend()
# Held across a config.yaml load -> mutate -> save span by writers on worker threads. ``config._CONFIG_LOCK``
# covers each call only, and every on-loop reader takes it, so holding THAT across a span would stall
# the event loop. Re-entrant because nested writers take it again.
CONFIG_MUTATION_LOCK = threading.RLock()
# Reentrant: publishing the deployment can import modules whose import-time config read selects
# the backend again on the SAME thread (``_BOOTSTRAP_OWNER``); every other thread waits for it.
_BOOTSTRAP_LOCK = threading.RLock()
_BOOTSTRAPPED = False
_BOOTSTRAP_OWNER: Optional[int] = None


def _bootstrap_names(kind: str) -> frozenset:
    """The env names backend *kind* (as the ``.env`` layers select it) needs before the first read;
    none for a kind this build lacks (selection refuses it afterwards)."""
    try:
        return _backend_for(kind).bootstrap_env_names()
    except ConfigBackendUnavailable:
        return frozenset()


def _ensure_bootstrap_env() -> None:
    """Once per process, before the first selection: the deployment that selects, addresses and
    authenticates the backend comes from the process env, the launch home's ``.env`` and the
    managed ``.env`` (design §4.4 steps 1-2, D26/D32) — also when the first config read comes before
    ``load_hermes_dotenv`` (``hermes_cli.config`` reads config at import time)."""
    if not _BOOTSTRAPPED:
        _bootstrap(None, None, once=True)


def bootstrap_deployment(home: Optional[PathLike] = None, project_env: Optional[PathLike] = None, *,
                         home_elsewhere: Optional[bool] = None) -> None:
    """Publish the deployment from an explicit dotenv load's layers (``load_hermes_dotenv``: its
    home and project ``.env``) before that load's first config read. Runs even when the
    once-per-process bootstrap already ran: an earlier one did not know this load's project file.
    *home_elsewhere* is that load's answer to whether a plugin runs the home's profile elsewhere
    (its ``.env`` is then no layer); None lets the bootstrap ask."""
    _bootstrap(Path(home) if home is not None else None,
               Path(project_env) if project_env is not None else None, once=False, home_elsewhere=home_elsewhere)


def _bootstrap(home: Optional[Path], project_env: Optional[Path], *, once: bool,
               home_elsewhere: Optional[bool] = None) -> None:
    global _BOOTSTRAPPED, _BOOTSTRAP_OWNER
    with _BOOTSTRAP_LOCK:  # another thread's bootstrap in progress: wait for it to publish
        if (once and _BOOTSTRAPPED) or _BOOTSTRAP_OWNER == threading.get_ident():
            return  # done, or this thread's own bootstrap re-entering (import-time config read)
        _BOOTSTRAP_OWNER = threading.get_ident()
        try:
            from hermes_cli.env_loader import apply_config_bootstrap_env
            # names resolved only for the kind the .env layers select
            apply_config_bootstrap_env(_bootstrap_names, home, project_env, home_elsewhere=home_elsewhere)
        except ImportError:  # no usable python-dotenv (a bare installer interpreter): no .env loads either
            pass
        finally:
            # Complete only once the deployment is published: a concurrent first reader that saw
            # the flag earlier would select (and read) the file backend of a remote deployment.
            _BOOTSTRAP_OWNER = None
            _BOOTSTRAPPED = True


def get_config_backend() -> ConfigBackend:
    """The backend selected by ``HERMES_CONFIG_BACKEND`` (default ``file``).

    Read from the environment on every call, before any config read, so no config value can
    select it (D11). Raises :class:`ConfigBackendUnavailable` for a backend this build lacks.
    """
    return _backend_for(config_backend_selection.selected_backend_name())


# A kind is one package name under plugins/config_backends/: never a dotted or relative path.
_KIND_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_BACKENDS_PACKAGE = "plugins.config_backends"


def _backend_for(kind: str) -> ConfigBackend:
    """``file``, or the instance ``plugins.config_backends.<kind>.get_backend()`` returns. The
    package is imported directly, never through the general plugin loader (which reads config, D11)."""
    if kind == "file":
        return _FILE_BACKEND
    unknown = f"{BACKEND_ENV}={kind!r} is not a config backend this build provides (expected 'file' or 'remote')."
    if not _KIND_RE.fullmatch(kind):
        raise ConfigBackendUnavailable(unknown)
    name = f"{_BACKENDS_PACKAGE}.{kind}"
    try:
        # Not a sys.modules lookup: another thread's first config read may still be running the
        # backend's body, which defines get_backend; import_module waits for that import.
        module = importlib.import_module(name)
    except ImportError as exc:
        if exc.name != name and not name.startswith(f"{exc.name}."):
            raise  # the backend exists but is broken: show that, not "unknown"
        raise ConfigBackendUnavailable(unknown) from exc
    get_backend = getattr(module, "get_backend", None)
    if not callable(get_backend):
        raise ConfigBackendUnavailable(unknown)
    return get_backend()


class _ExplicitFile(FileBackend):
    """A config file that is not a home's user layer (a test fixture, an import source): the file
    backend's behaviour on that exact path, whichever backend is selected."""

    def __init__(self, path: Path):
        self._path = path

    def config_path(self, home: Path) -> Path:
        return self._path


def _route(config_path: PathLike) -> tuple[ConfigBackend, Path]:
    """``(backend, home)`` serving a config path through the one ``ConfigBackend`` surface.

    ``<home>/config.yaml`` is that home's user layer and goes to the selected backend. Any other
    file name is an explicit file, served by the file backend on that path.
    """
    path = Path(config_path)
    if path.name == CONFIG_FILENAME:
        return get_config_backend(), path.parent
    return _ExplicitFile(path), path.parent


def local_file_layer(config_path: PathLike) -> tuple[ConfigBackend, Path]:
    """``(backend, home)`` for the LOCAL file at *config_path*, whichever backend is selected.

    Only for callers that must see the bytes on disk: PM's dependency runtime publishes plugin
    selections to the local file and compare-and-swaps those bytes, uninstall's ownership
    check asks whether this directory holds a Hermes config, and a root service command reads
    another account's home without that account's credentials. None of them carries the remote
    backend's client nor the plane credential. Everything else goes through :func:`_route`."""
    path = Path(config_path)
    return _ExplicitFile(path), path.parent


def read_config_doc(config_path: PathLike) -> Any:
    """Parsed root of a config file (None when empty); raises like ``open`` + ``fast_safe_load``."""
    backend, home = _route(config_path)
    return backend.read_user_doc(home)


def read_config_doc_readonly(config_path: PathLike) -> Any:
    """Signature-cached :func:`read_config_doc`; the result is shared — never mutate it."""
    backend, home = _route(config_path)
    return backend.read_user_doc_readonly(home)


def config_version(config_path: PathLike) -> tuple[Any, ...]:
    """Cache signature of a config file; raises ``FileNotFoundError`` / ``OSError`` like ``stat``."""
    backend, home = _route(config_path)
    return backend.version(home)


def config_cache_version(config_path: PathLike) -> tuple[Any, ...]:
    """Signature for a cache of a config file's parse: :func:`config_version` can stay equal across a
    same-tick same-size rewrite, which would pin the older parse for the process lifetime."""
    version = config_version(config_path)  # the one stat; its errors (and test seams) stay config_version's
    backend, home = _route(config_path)
    return backend.cache_version(home, version)


def config_cache_version_or_none(config_path: PathLike) -> Optional[tuple[Any, ...]]:
    """:func:`config_cache_version`, or None when the config is absent or cannot be read."""
    try:
        return config_cache_version(config_path)
    except OSError:
        return None


def config_published_version_or_none(config_path: PathLike) -> Optional[tuple[Any, ...]]:
    """The rotation-comparable version without initializing anything: the file backend answers
    from its stat signature and conditional digest, the remote backend from its already-published
    profile state. ``None`` means an absent config; ConfigBackendUnavailable means the version is
    unknown (a cold remote state, or a backend without the seam) and the caller should defer the
    boot to its background warm instead of a foreground read."""
    backend, home = _route(config_path)
    published = getattr(backend, "published_version", None)
    if published is None:
        raise ConfigBackendUnavailable("the selected config backend provides no published-version seam")
    return published(home)


def config_version_or_none(config_path: PathLike) -> Optional[tuple[Any, ...]]:
    """:func:`config_version`, or None when the config is absent or cannot be stat'ed."""
    try:
        return config_version(config_path)
    except OSError:
        return None


def versioned_cache_entry(
    cache: Mapping[str, tuple[Any, ...]],
    path_key: str,
    cache_key: Optional[tuple[Any, ...]],
) -> Optional[tuple[Any, ...]]:
    """Payload tail after ``cache_key`` when ``cache[path_key]`` starts with ``cache_key``, else ``None``."""
    if cache_key is None:
        return None
    cached = cache.get(path_key)
    n = len(cache_key)
    if cached is None or cached[:n] != cache_key:
        return None
    return cached[n:]


def versioned_cache_value(
    cache: Mapping[str, tuple[Any, ...]],
    path_key: str,
    cache_key: Optional[tuple[Any, ...]],
) -> Any:
    """First payload item after ``cache_key`` when ``cache[path_key]`` starts with ``cache_key``, else ``None``."""
    payload = versioned_cache_entry(cache, path_key, cache_key)
    return payload[0] if payload is not None else None


def version_token(version: Optional[tuple[Any, ...]]) -> float:
    """A number that changes with a backend ``version`` (0 = no config), for clients that only
    compare successive values: the file backend's version leads with ``st_mtime_ns``, kept as seconds.
    Any other int-led version is scaled the same way, which is fine: only changes are compared."""
    if not version:
        return 0
    if isinstance(version[0], int):
        return version[0] / 1_000_000_000
    import zlib
    return float(zlib.crc32(repr(version).encode("utf-8")) or 1)


def probe_config_readable(config_path: PathLike) -> None:
    """Raise ``OSError`` while a config file cannot be read; no parse."""
    backend, home = _route(config_path)
    backend.probe_readable(home)


def config_exists(config_path: PathLike) -> bool:
    backend, home = _route(config_path)
    return backend.exists(home)


# Bumped by every write through this module: state prepared from a config before a write is stale
# after it (``agent.prepared_scopes``). Bumped even when the write raises: it may have half-landed.
_WRITE_GENERATION = 0
_WRITE_GENERATION_LOCK = threading.Lock()


def config_write_generation() -> int:
    """How many config writes this process has made through this module."""
    return _WRITE_GENERATION


def _write(config_path: PathLike, changes: Changes) -> None:
    global _WRITE_GENERATION
    refuse_ignored_write()
    backend, home = _route(config_path)
    try:
        backend.write_changes(home, changes)
    finally:
        with _WRITE_GENERATION_LOCK:
            _WRITE_GENERATION += 1


def write_config_document(config_path: PathLike, document: dict, *, extra_content_on_create: Optional[str] = None) -> None:
    """Replace a config file's document (comment-preserving merge for the file backend)."""
    _write(config_path, Changes(document=document, extra_content_on_create=extra_content_on_create))


def create_config_if_absent(config_path: PathLike, document: dict) -> bool:
    """Create a local *config_path* with *document* only if absent; return whether created."""
    global _WRITE_GENERATION
    refuse_ignored_write()
    backend, _home = _route(config_path)
    if not backend.supports_file_tooling():
        raise ConfigWriteError(
            f"exclusive config creation is not supported by the {backend.name!r} backend",
            code="config_exclusive_create_unsupported",
        )
    from utils.files import atomic_roundtrip_yaml_create_exclusive

    target = Path(config_path)
    created = atomic_roundtrip_yaml_create_exclusive(target, document)
    if created:
        drop_other_access(target)
        with _WRITE_GENERATION_LOCK:
            _WRITE_GENERATION += 1
    return created


def config_destination(config_path: PathLike) -> str:
    """Where a write to *config_path* lands, for "✓ Set ... in <here>" lines: the file path for
    the file backend and explicit files, the backend's own name for the user layer otherwise."""
    backend, home = _route(config_path)
    return backend.destination(home)


def write_config_key(config_path: PathLike, key_path: str, value: Any) -> None:
    """Set one dotted key (``None`` removes it) — ``atomic_roundtrip_yaml_update`` semantics."""
    write_config_keys(config_path, {key_path: value})


def write_config_keys(config_path: PathLike, updates: Mapping[str, Any]) -> None:
    """Set several related dotted keys (``None`` removes one) as ONE write.

    A remote backend sends them as one CAS PATCH, so a refusal of any of them (a lock, a value
    check) changes none of them: a grouped edit such as a model switch (default + provider + ...)
    never lands half-applied. The file backend applies them key by key, as before."""
    _refuse_redacted_sets(config_path, {k: v for k, v in updates.items() if v is not None})
    _write(config_path, Changes(set={k: v for k, v in updates.items() if v is not None},
                                unset=tuple(k for k, v in updates.items() if v is None)))


def _refuse_redacted_sets(config_path: PathLike, sets: Mapping[str, Any]) -> None:
    """A keyed write never stores a redacted display mask as a credential (#42727): the same
    check the document writer (``hermes_cli.config._write_config_state``) runs."""
    from hermes_cli.config_credential_values import refuse_redacted_config_sets

    def read_old() -> Any:  # a guard read: never the read base a Remote Config edit diffs against
        try:
            return keeping_read_base(lambda: read_config_doc(config_path)) or {}
        except FileNotFoundError:
            return {}

    refuse_redacted_config_sets(sets, read_old)


def keeping_read_base(read):
    """Run ``read()`` (a pre-write guard read) without making it the read a later document save
    is diffed against: the caller's document came from ITS earlier read (Remote Config). A
    context that never read keeps the guard read. No-op for the file backend."""
    with get_config_backend().preserve_read_base():
        return read()


# Dotted prefixes a document save in this context must write whole: a lock on a changed key under
# one refuses the save (ConfigLockedError) instead of being silently omitted from it.
_REFUSE_LOCKED_OMISSIONS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "config_refuse_locked_omissions", default=())


@contextlib.contextmanager
def refusing_locked_omissions(*prefixes: str):
    """Within the block, a document save that changes a key under one of *prefixes* (dotted, e.g.
    ``"model"``) and finds it locked raises :class:`ConfigLockedError` and sends nothing, instead
    of dropping the locked key and landing the rest (Remote Config bulk-save rule). Checked against
    the locks the save itself sees, so a lock published after an earlier preflight still refuses;
    a CAS retry re-checks every key it sends. No-op for the file backend (no locks)."""
    token = _REFUSE_LOCKED_OMISSIONS.set(_REFUSE_LOCKED_OMISSIONS.get() + tuple(prefixes))
    try:
        yield
    finally:
        _REFUSE_LOCKED_OMISSIONS.reset(token)


def refused_locked_omission_prefixes() -> tuple[str, ...]:
    return _REFUSE_LOCKED_OMISSIONS.get()


# Dotted keys a document save in this context stores at the user layer even when the value equals
# what an upper level already supplies (an explicit `config set`): the file backend always writes
# them, and a backend with levels must not drop them as "no change".
_PINNED_KEYS: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar("config_pinned_keys", default=())


@contextlib.contextmanager
def pinning_keys(*keys: str):
    """Within the block, a document save stores *keys* (dotted) at the user layer even when
    unchanged from the inherited value. No-op for the file backend (it writes the whole file)."""
    token = _PINNED_KEYS.set(_PINNED_KEYS.get() + tuple(keys))
    try:
        yield
    finally:
        _PINNED_KEYS.reset(token)


def pinned_keys() -> tuple[str, ...]:
    return _PINNED_KEYS.get()


def write_changes(config_path: PathLike, changes: Changes) -> None:
    """One :class:`Changes` write. Unlike :func:`write_config_keys`, a ``None`` in ``set`` stores
    an explicit null (Remote Config: "no value", masking an inherited scalar); the file backend
    writes it as YAML null."""
    _refuse_redacted_sets(config_path, changes.set)
    _write(config_path, changes)


def deployment_env_names() -> frozenset:
    """The selected backend's deployment env names (which backend, which plane, which instance).

    The deployment is a property of the instance, not of a profile, but it usually arrives in the
    launch profile's ``.env``, which a child acting for ANOTHER profile drops as launch residue
    (``strip_launch_profile_env``). Such a child re-reads only its own profile's ``.env`` and would
    silently select the file backend, so these names are never residue. Credentials are not part
    of it: the child resolves its own, and fails closed without them."""
    return get_config_backend().deployment_env_names()


def supports_file_tooling() -> bool:
    """Gate for tools that copy, edit or back up the config FILE itself (§4.3, §4.7)."""
    return get_config_backend().supports_file_tooling()


def require_file_tooling(what: str) -> None:
    """Refuse *what* (a file-copy tool) with a clear message when the backend has no config file."""
    if not supports_file_tooling():
        raise ConfigBackendUnavailable(
            f"{what} copies the local config.yaml, and the {get_config_backend().name!r} config "
            "backend has none. It is not available with this backend.")
