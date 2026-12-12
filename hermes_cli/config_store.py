"""Single layered read/write API for a Hermes profile's ``config.yaml`` (#151791 Steps 5 & 6).

Replaces the scattered top-level read functions (``load_config``, ``load_config_readonly``,
``read_raw_config``, ``read_raw_config_readonly``, ``load_user_config_effective``,
``load_user_config_raw_last_good``, ``require_readable_config_before_write``, and
``read_user_config_raw``) and ad-hoc key-level ``load_config → mutate → save_config`` writes
with one per-home :class:`ConfigStore`.

Existing top-level functions remain as thin compatibility facades delegating here so callers
across the codebase keep working unchanged while new code (and post-move cleanups) target
``ConfigStore`` directly.
"""

from __future__ import annotations

import copy
import logging
from collections.abc import Iterable, Mapping
from contextlib import nullcontext
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any, Callable, Optional

from hermes_cli.config_backend import PathLike

logger = logging.getLogger(__name__)


class ConfigLayer(str, Enum):
    """Which projection of ``config.yaml`` to read."""

    RAW = "raw"
    """User ``config.yaml`` as written: no defaults, no ``${VAR}`` expansion, no managed overlay."""

    EFFECTIVE = "effective"
    """User ``config.yaml`` → ``${VAR}`` expansion → managed overlay → model-key canonicalization (no defaults)."""

    MERGED = "merged"
    """``DEFAULT_CONFIG`` ← user ``config.yaml`` → ``${VAR}`` expansion → managed overlay → canonicalized."""


class OnReadError(str, Enum):
    """How :meth:`ConfigStore.read` reacts to an unreadable, unparseable, or non-mapping file."""

    RECOVER = "recover"
    """Serve last-known-good (in-process → ``backups/config/*.good.*`` → defaults or ``{}``)."""

    RAISE = "raise"
    """Fail closed: raise on unreadable, unparseable, or non-mapping ``config.yaml``."""

    EMPTY = "empty"
    """Return ``{}`` / ``FailedConfigRead`` on missing or unparseable raw files (legacy ``read_raw_config``)."""


def _merge_user_config_into(
    target_path: Path, path_key: str, config: dict[str, Any], write_backup: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from hermes_cli import config as _config
    from hermes_cli.config_backend import read_config_doc
    from hermes_cli.config_read_errors import _CONFIG_PARSE_FAILURES, section_mapping
    from hermes_cli.moa_config import apply_user_moa_presets

    loaded_doc = read_config_doc(target_path)
    if loaded_doc is not None and not isinstance(loaded_doc, dict):
        raise TypeError(f"top-level YAML must be a mapping, got {type(loaded_doc).__name__}")
    user_config = loaded_doc or {}
    _CONFIG_PARSE_FAILURES.pop(path_key, None)
    if "agent" in user_config or "max_turns" in user_config:  # non-mapping `agent:` -> defaults (#144067)
        agent_user = user_config["agent"] = section_mapping(user_config, "agent")
        if "max_turns" in user_config and agent_user.get("max_turns") is None:
            agent_user["max_turns"] = user_config["max_turns"]
        user_config.pop("max_turns", None)
    config = _config._deep_merge(config, user_config)
    apply_user_moa_presets(config, user_config)
    if write_backup:
        from hermes_cli.config_backups import backup_config
        backup_config(target_path, "good")
    return config, user_config


def _evict_caches(path_key: Optional[str]) -> None:
    """Evict *path_key* (or all entries when ``None``) from every in-process config cache."""
    from hermes_cli import config as _config
    from hermes_cli import config_effective, config_read_errors, config_strict_read, managed_scope

    caches: tuple[dict[str, Any], ...] = (
        _config._RAW_CONFIG_CACHE,
        _config._LOAD_CONFIG_CACHE,
        _config._LAST_EXPANDED_CONFIG_BY_PATH,
        config_effective._EFFECTIVE_CACHE,
        config_effective._LAST_GOOD_USER_RAW,
        config_effective._RAW_RECOVERED,
        config_strict_read._STRICT_READ_CACHE,
        config_read_errors._CONFIG_PARSE_FAILURES,
    )
    with _config._CONFIG_LOCK:
        if path_key is None:
            for cache in caches:
                cache.clear()
        else:
            ignored_key = f"{path_key}\0ignored"
            for cache in caches:
                cache.pop(path_key, None)
            _config._LOAD_CONFIG_CACHE.pop(ignored_key, None)
            _config._LAST_EXPANDED_CONFIG_BY_PATH.pop(ignored_key, None)
    if path_key is None:
        managed_scope.invalidate_managed_cache()


def _bind_scope_if_available(home: Path):
    """Bind *home*'s profile scope (``hydrate_secrets=False``) so ``${VAR}`` expands against *home*'s
    own ``.env`` rather than the caller's profile secret scope. Falls back to a no-op context only in
    minimal install-time environments where the ``agent`` package is not shipped."""
    try:
        from agent.runtime_scope import bind_profile_scope
    except ModuleNotFoundError as exc:
        if exc.name != "agent" and not "agent".startswith(f"{exc.name}."):
            raise
        return nullcontext()
    return bind_profile_scope(home, hydrate_secrets=False)


def _refuse_worker_cross_profile(home: Path) -> None:
    """Refuse cross-profile config access when a managed worker is bound to a different home."""
    from hermes_constants import hermes_home_key

    if hermes_home_key(home) != hermes_home_key():
        raise PermissionError(f"a managed worker cannot access config for another profile: {home}")


def _validate_patch_keys(
    sets: dict[str, Any], unsets: tuple[str, ...],
) -> None:
    """Validate dotted key paths and forbid setting and unsetting the same key in one batch."""
    from hermes_cli import config as _config
    from hermes_cli.config_backend import ConfigValueError

    for key in (*sets, *unsets):
        if not isinstance(key, str) or key != key.strip() or not key.strip():
            raise ConfigValueError(f"Invalid config key: {key!r} (empty or surrounding whitespace).")
        if "" in _config._split_key_path(key):
            raise ConfigValueError(
                f"Invalid config key: {key!r} — contains an empty path segment "
                "(leading, trailing, or doubled '.')."
            )
    overlap = sorted(set(sets).intersection(unsets))
    if overlap:
        raise ConfigValueError(
            f"Cannot both set and unset the same config key(s) in one patch: {', '.join(overlap)}"
        )


def _check_write_locks(
    home: Path,
    sets: Mapping[str, Any],
    unsets: tuple[str, ...],
) -> None:
    """Refuse whole-batch writes if the install is managed or any key is managed/locked."""
    from hermes_cli import config as _config
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import ConfigLockedError, get_config_backend

    if _config.is_managed():
        raise ConfigLockedError(
            "*",
            "managed",
            "Cannot modify configuration: this Hermes installation is managed by your administrator.",
        )
    backend = get_config_backend()
    for action, keys in (("set", sets.keys()), ("unset", unsets)):
        for key in keys:
            if managed_scope.is_key_managed(key):
                raise ConfigLockedError(
                    key,
                    "managed",
                    f"Cannot {action} '{key}': it is managed by your administrator "
                    f"({_config._managed_source('config.yaml')}) and cannot be changed. "
                    "Contact your administrator to modify it.",
                )
            level = backend.locked(home, key)
            if level:
                raise ConfigLockedError(
                    key,
                    level,
                    f"Cannot {action} '{key}': it is locked by the {level} level of Remote Config "
                    "and cannot be changed from this agent.",
                )


def _metrics_snapshot(target_path: Path) -> Optional[dict[str, Any]]:
    """Best-effort raw snapshot for ``shared_metrics_disabled``; returns ``None`` when disabled."""
    try:
        from hermes_cli.observability import shared_metrics_disabled as smd

        if smd._process_surface is None or smd._hermes_write.get():
            return None
        from hermes_cli.observability.relay_shared_metrics import enabled

        if not enabled():
            return None
        from hermes_cli import config as _config

        return _config.read_user_config_raw(target_path)
    except Exception:
        logger.debug("Config snapshot for feature-disabled skipped", exc_info=True)
        return None


class ConfigStore:
    """Layered read surface for one profile home's ``config.yaml``.

    - :meth:`active` follows the process/context active profile dynamically (honouring
      ``HERMES_HOME`` overrides, ``--ignore-user-config``, and safe-worker frozen snapshots).
    - :meth:`for_home` / :meth:`for_path` bind a specific profile home or file path; expanded
      layers (``EFFECTIVE`` / ``MERGED``) bind that home's profile scope so ``${VAR}`` references
      resolve against the target profile's own ``.env`` rather than the caller's secrets.
    - :meth:`root` targets the root home (``get_default_hermes_root()``), enforcing the
      root-scope secret isolation and managed-worker guard of ``load_root_config()``.
    """

    __slots__ = ("_explicit_path", "_is_root")

    def __init__(
        self,
        home: Optional[PathLike] = None,
        *,
        config_path: Optional[PathLike] = None,
        _is_root: bool = False,
    ) -> None:
        if home is not None and config_path is not None:
            raise ValueError("pass either home or config_path, not both")
        if _is_root and (home is not None or config_path is not None):
            raise ValueError("ConfigStore.root() cannot be combined with explicit home/config_path")
        if config_path is not None:
            self._explicit_path: Optional[Path] = Path(config_path)
        elif home is not None:
            self._explicit_path = Path(home) / "config.yaml"
        else:
            self._explicit_path = None
        self._is_root = _is_root

    @classmethod
    def active(cls) -> ConfigStore:
        """The store bound dynamically to the active profile home."""
        return _ACTIVE_STORE

    @classmethod
    def for_home(cls, home: PathLike) -> ConfigStore:
        """A store bound to ``Path(home) / 'config.yaml'``."""
        return cls(home=home)

    @classmethod
    def for_path(cls, config_path: PathLike) -> ConfigStore:
        """A store bound to an explicit ``config.yaml`` path."""
        return cls(config_path=config_path)

    @classmethod
    def root(cls) -> ConfigStore:
        """The store bound to the root home (``get_default_hermes_root()``)."""
        return _ROOT_STORE

    @property
    def config_path(self) -> Path:
        """Resolved ``config.yaml`` path for this store."""
        if self._explicit_path is not None:
            return self._explicit_path
        if self._is_root:
            from hermes_constants import get_default_hermes_root

            return get_default_hermes_root() / "config.yaml"
        from hermes_cli.config import get_config_path

        return get_config_path()

    @property
    def home(self) -> Path:
        """Profile home directory that owns :attr:`config_path`."""
        return self.config_path.parent

    def exists(self) -> bool:
        """Whether this store's user ``config.yaml`` currently exists in the active backend."""
        from hermes_cli.config_backend import config_exists

        return config_exists(self.config_path)

    def version(self) -> tuple[Any, ...]:
        """Backend cache version for :attr:`config_path` (raises ``FileNotFoundError`` / ``OSError``)."""
        from hermes_cli.config_backend import config_cache_version

        return config_cache_version(self.config_path)

    def version_or_none(self) -> Optional[tuple[Any, ...]]:
        """Backend cache version for :attr:`config_path`, or ``None`` if absent/unreadable."""
        from hermes_cli.config_backend import config_cache_version_or_none

        return config_cache_version_or_none(self.config_path)

    def read(
        self,
        layer: ConfigLayer | str = ConfigLayer.MERGED,
        *,
        on_error: OnReadError | str = OnReadError.RECOVER,
        readonly: bool = False,
        backup: bool = True,
    ) -> dict[str, Any]:
        """Read ``config.yaml`` at *layer* under *on_error* policy.

        When *readonly* is ``True``, the returned mapping may alias an in-process cache entry
        (never mutate it); when ``False``, callers receive an isolated copy.
        """
        resolved_layer = ConfigLayer(layer)
        resolved_error = OnReadError(on_error)
        handler = _READ_HANDLERS.get((resolved_layer, resolved_error))
        if handler is None:
            raise ValueError(
                f"{resolved_layer.name} does not support OnReadError.{resolved_error.name}"
            )
        if self._is_root:
            return self._run_root(
                lambda: handler(_ACTIVE_STORE, readonly=readonly, backup=backup, allow_backup=backup),
            )
        if self._explicit_path is not None:
            return self._run_explicit(
                resolved_layer,
                resolved_error,
                handler,
                readonly=readonly,
                backup=backup,
            )
        return handler(self, readonly=readonly, backup=backup, allow_backup=backup)

    def read_unbuffered(self) -> dict[str, Any]:
        """Uncached raw user ``config.yaml`` as written (for write-back round-trips)."""
        from hermes_cli import config as _config

        if self._is_root:
            return self._run_root(self._read_unbuffered_inner)
        if self._explicit_path is not None:
            if _config._worker_config_snapshot() is not None:
                _refuse_worker_cross_profile(self.home)
            return _config.read_user_config_raw(self._explicit_path)
        return self._read_unbuffered_inner()

    def _read_unbuffered_inner(self) -> dict[str, Any]:
        from hermes_cli import config as _config

        snapshot = _config._worker_config_snapshot()
        if snapshot is not None:
            return copy.deepcopy(snapshot)
        return _config.read_user_config_raw()

    def set_key(self, key: str, value: Any, *, allow_managed: bool = False) -> None:
        """Set one dotted key in ``config.yaml`` (comment-preserving, atomic).

        Explicit ``value=None`` stores YAML ``null`` (use :meth:`unset_key` to remove a key).
        """
        self.patch_keys(set_keys={key: value}, allow_managed=allow_managed)

    def unset_key(self, key: str, *, allow_managed: bool = False) -> None:
        """Remove one dotted key from ``config.yaml`` (comment-preserving, atomic)."""
        self.patch_keys(unset_keys=(key,), allow_managed=allow_managed)

    def patch_keys(
        self,
        *,
        set_keys: Optional[Mapping[str, Any]] = None,
        unset_keys: Iterable[str] = (),
        allow_managed: bool = False,
    ) -> None:
        """Apply a batch of dotted-key sets and unsets as ONE atomic write (#151791 Step 6).

        Validates every key and checks managed/backend locks up front so a refusal changes
        nothing, verifies the file on disk is readable/parseable before modifying it, serializes
        concurrent writers under ``CONFIG_MUTATION_LOCK``, and evicts every in-process cache.
        """
        sets = dict(set_keys) if set_keys else {}
        unsets = tuple(unset_keys)
        if not sets and not unsets:
            return
        _validate_patch_keys(sets, unsets)

        from hermes_cli import config as _config
        from hermes_cli.config_backend import (
            CONFIG_MUTATION_LOCK, Changes, keeping_read_base, refuse_ignored_write,
            supports_file_tooling, write_changes,
        )
        from hermes_cli.config_effective import RootConfigUnavailable
        from hermes_cli.config_strict_read import require_readable_strict_config
        from hermes_constants import get_default_hermes_root, hermes_home_key, mkdir_under_hermes_home

        if self._is_root:
            root = get_default_hermes_root()
            if _config._worker_config_snapshot() is not None and hermes_home_key() != hermes_home_key(root):
                raise RootConfigUnavailable(
                    "a managed worker serving a named profile cannot write the root config"
                )
        elif self._explicit_path is not None and _config._worker_config_snapshot() is not None:
            _refuse_worker_cross_profile(self.home)

        refuse_ignored_write()

        target_path = self.config_path
        target_home = self.home
        same_home = hermes_home_key(target_home) == hermes_home_key()
        before_metrics: Optional[dict[str, Any]] = None
        after_metrics: Optional[dict[str, Any]] = None

        with CONFIG_MUTATION_LOCK:
            if not allow_managed:
                _check_write_locks(target_home, sets, unsets)
            if supports_file_tooling():
                keeping_read_base(lambda: require_readable_strict_config(target_path))
                if sets:
                    mkdir_under_hermes_home(target_path.parent)
            if same_home:
                before_metrics = _metrics_snapshot(target_path)
            try:
                write_changes(target_path, Changes(set=sets, unset=unsets))
            finally:
                self.invalidate()
            if before_metrics is not None:
                after_metrics = _metrics_snapshot(target_path)

        if before_metrics is not None and after_metrics is not None:
            from hermes_cli.observability.shared_metrics_disabled import record_config_saved
            record_config_saved(before_metrics, after_metrics)

    def invalidate(self) -> None:
        """Evict this store's path from every in-process config cache."""
        _evict_caches(str(self.config_path))

    @classmethod
    def clear_all_caches(cls) -> None:
        """Clear every in-process config cache across all homes (including managed scope)."""
        _evict_caches(None)

    def _run_root(self, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        from hermes_cli import config as _config
        from hermes_cli.config_effective import RootConfigUnavailable
        from hermes_constants import get_default_hermes_root, hermes_home_key

        root = get_default_hermes_root()
        if _config._worker_config_snapshot() is not None:
            if hermes_home_key() != hermes_home_key(root):
                raise RootConfigUnavailable(
                    "a managed worker serving a named profile cannot read the root config"
                )
            # Binding the root scope would read its live .env and config.yaml (secrets, terminal
            # policy) that the worker is detached from; the snapshot read needs neither.
            return fn()
        with _bind_scope_if_available(root):
            return fn()

    def _run_explicit(
        self,
        layer: ConfigLayer,
        on_error: OnReadError,
        handler: _ReadHandler,
        *,
        readonly: bool,
        backup: bool,
    ) -> dict[str, Any]:
        from hermes_cli import config as _config
        from hermes_constants import hermes_home_key

        assert self._explicit_path is not None
        # Explicit-path RAW + RAISE is the pre-write strict disk guard (used by worker 3-way save
        # rebase, omitted-path checks, and staged config.yaml.* copies): never substitute a snapshot.
        if layer is ConfigLayer.RAW and on_error is OnReadError.RAISE:
            return handler(self, readonly=readonly, backup=backup, allow_backup=False)

        if _config._worker_config_snapshot() is not None:
            _refuse_worker_cross_profile(self.home)
            return handler(_ACTIVE_STORE, readonly=readonly, backup=backup, allow_backup=backup)

        same_as_active = (
            hermes_home_key(self.home) == hermes_home_key()
            and self._explicit_path.name == _config.get_config_path().name
        )
        allow_backup = backup and same_as_active
        if layer in (ConfigLayer.EFFECTIVE, ConfigLayer.MERGED) and not same_as_active:
            with _bind_scope_if_available(self.home):
                return handler(self, readonly=readonly, backup=backup, allow_backup=allow_backup)
        return handler(self, readonly=readonly, backup=backup, allow_backup=allow_backup)

    def _read_merged(
        self, *, fail_closed: bool, readonly: bool, backup: bool, allow_backup: bool,
    ) -> dict[str, Any]:
        from hermes_cli import config as _config

        return _config._load_config_impl(
            want_deepcopy=not readonly,
            config_path=self._explicit_path,
            backup=backup,
            allow_backup=allow_backup,
            fail_closed=fail_closed,
        )

    def _read_effective(
        self, *, fail_closed: bool, readonly: bool, backup: bool, allow_backup: bool,
    ) -> dict[str, Any]:
        from hermes_cli.config_effective import load_user_config_effective

        return load_user_config_effective(
            config_path=self._explicit_path,
            fail_closed=fail_closed,
            backup=backup,
            allow_backup=allow_backup,
        )

    def _read_raw_empty(self, *, readonly: bool, backup: bool, allow_backup: bool) -> dict[str, Any]:
        from hermes_cli import config as _config

        return _config._read_raw_config_impl(
            want_deepcopy=not readonly,
            config_path=self._explicit_path,
        )

    def _read_raw_recover(self, *, readonly: bool, backup: bool, allow_backup: bool) -> dict[str, Any]:
        from hermes_cli.config_effective import load_user_config_raw_last_good

        return load_user_config_raw_last_good(
            config_path=self._explicit_path,
            want_deepcopy=not readonly,
        )

    def _read_raw_raise(self, *, readonly: bool, backup: bool, allow_backup: bool) -> dict[str, Any]:
        from hermes_cli import config as _config
        from hermes_cli.config_strict_read import require_readable_strict_config

        if self._explicit_path is None:
            snapshot = _config._worker_config_snapshot()
            if snapshot is not None:
                return snapshot if readonly else copy.deepcopy(snapshot)
            return require_readable_strict_config(_config.get_config_path())
        return require_readable_strict_config(self._explicit_path)


_ReadHandler = Callable[..., dict[str, Any]]
_READ_HANDLERS: dict[tuple[ConfigLayer, OnReadError], _ReadHandler] = {
    (ConfigLayer.MERGED, OnReadError.RECOVER): partial(ConfigStore._read_merged, fail_closed=False),
    (ConfigLayer.MERGED, OnReadError.RAISE): partial(ConfigStore._read_merged, fail_closed=True),
    (ConfigLayer.EFFECTIVE, OnReadError.RECOVER): partial(ConfigStore._read_effective, fail_closed=False),
    (ConfigLayer.EFFECTIVE, OnReadError.RAISE): partial(ConfigStore._read_effective, fail_closed=True),
    (ConfigLayer.RAW, OnReadError.EMPTY): ConfigStore._read_raw_empty,
    (ConfigLayer.RAW, OnReadError.RECOVER): ConfigStore._read_raw_recover,
    (ConfigLayer.RAW, OnReadError.RAISE): ConfigStore._read_raw_raise,
}

_ACTIVE_STORE = ConfigStore()
_ROOT_STORE = ConfigStore(_is_root=True)
