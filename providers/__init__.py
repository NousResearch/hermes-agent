"""Provider module registry.

Provider profiles can live in three places:

1. Bundled plugins: ``plugins/model-providers/<name>/`` (shipped with hermes-agent)
2. User plugins: ``$HERMES_HOME/plugins/model-providers/<name>/``
3. Pip-installed plugins: distributions exposing a ``hermes_agent.plugins``
   entry point (``module:func`` callable or a self-registering ``module``)

Each plugin directory contains:
  - ``__init__.py`` — calls ``register_provider(profile)`` at import
  - ``plugin.yaml`` — manifest (name, kind: model-provider, version, description)

Discovery is lazy: the first call to ``get_provider_profile()`` or
``list_providers()`` imports the bundled and pip-installed plugins once per
process; the ``$HERMES_HOME`` plugins of the profile home bound at lookup time
load into that home's own layer, so one process serving several profiles
(multiplex gateway, Desktop ``serve``) resolves each profile's installs. User
plugins override bundled plugins on name collision, so third parties can
monkey-patch or replace any built-in profile without editing the repo.

For backward compatibility, ``providers/*.py`` files (other than ``base.py``
and ``__init__.py``) are still discovered via ``pkgutil.iter_modules``.
This lets out-of-tree users drop a single-file profile into an editable
install without the plugin dir structure. New profiles should prefer the
plugin layout.

Usage::

    from providers import get_provider_profile
    profile = get_provider_profile("nvidia")   # ProviderProfile or None
    profile = get_provider_profile("kimi")     # checks name + aliases
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import logging
import os
import re
import sys
import threading
import time
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from hermes_cli.plugin_sdk import publish_profiles
from hermes_cli.plugins import get_bundled_plugins_dir
from home_retirement import on_retire
from providers.base import ProviderProfile
from providers.model import ApiEndpoint, ExternalProcess, ModelProvider

logger = logging.getLogger(__name__)

# Process-wide layer: bundled plugins, pip entry points, legacy ``providers/<name>.py``.
_REGISTRY: dict[str, ProviderProfile] = {}
_ALIASES: dict[str, str] = {}
# Where the CURRENT registration of each name came from: "bundled" / "user" (a
# ``$HERMES_HOME`` plugin dir) / "runtime" (entry point, legacy module, direct call).
_SOURCES: dict[str, str] = {}
_current_source: str | None = None
_BUNDLED: dict[str, ProviderProfile] = {}
_BUNDLED_FOLDERS: dict[str, str] = {}  # bundled profile name -> the folder of the package that registered it
_PROVIDER_LIST_CACHE: list[ProviderProfile] | None = None
# Bumped by every registration (process-wide or per-home layer): memos over the registry key on it.
_REGISTRY_GENERATION = 0
_discovered = False
_discovering = False  # process-wide discovery (``_discover_providers``) is running, on any thread
_discovery_thread: int | None = None
_DISCOVERY_DONE = threading.Event()
_DISCOVERY_DONE.set()
_DISCOVERY_LOCK = threading.Lock()
_DISCOVERY_WAIT_S = 30.0
# .depth: home scans running on THIS thread (a plugin's import can re-enter one). Thread-local because
# scans overlap across threads: a shared saved-and-restored flag left True by the last scan to leave.
_SCANNING_HOME = threading.local()
_PLUGIN_DIR_STAMP_TTL_SECONDS = 1.0
# Widest directory mtime granularity in use (FAT rounds to 2 s, HFS+ to 1 s; a kernel without
# fine-grained timestamps stamps every change within one ~4 ms clock tick alike).
_PLUGIN_DIR_MTIME_TICK_NS = 2_000_000_000


# ``plugins.disabled`` and ``plugins.enabled`` (None when unset), as the general plugin loader reads them.
_PluginLists = tuple[frozenset[str], frozenset[str] | None]


@dataclass
class _HomeLayer:
    """The ``$HERMES_HOME/plugins`` providers of ONE profile home.

    One process serves many profiles (multiplex gateway, Desktop ``serve``) and each profile installs
    its own plugins, so user plugins are keyed by the home bound at lookup time instead of the home
    that happened to be bound at first discovery — that made a plugin installed in a secondary
    profile ``Unknown provider`` in Desktop while the same profile worked in a terminal (#88143).
    ``stamps`` are the plugin dirs' mtimes: a directory added by ``hermes plugins install`` while the
    process runs changes them, and the next lookup imports it without a restart.
    """
    registry: dict[str, ProviderProfile] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    stamps: tuple = ()
    # A config-only disable or re-enable changes no plugin directory stamp: the plugin lists the last scan read.
    gates: _PluginLists | None = None
    config_stamp: tuple[int, int, int] | None = None
    stamp_checked_at: float | None = None
    # name -> when its miss last forced a stamp check (see ``_miss_recheck_due``)
    misses: dict[str, float] = field(default_factory=dict)
    # plugin dir name -> the error its import raised (``plugin_load_error``), until an import succeeds
    errors: dict[str, str] = field(default_factory=dict)
    # module names of plugins whose profiles this layer already holds as plugin-host proxies: the
    # hosted path's ``sys.modules`` check, so a rescan never re-imports, re-warns or swaps proxies
    hosted: set[str] = field(default_factory=set)
    # plugin module base name -> (tree fingerprint, versioned module name it was imported under), and
    # profile name -> the base name of the plugin whose registration is live: what
    # ``providers.plugin_reload`` compares and swaps when a plugin is updated (#153300)
    trees: dict[str, tuple[str, str]] = field(default_factory=dict)
    owner: dict[str, str] = field(default_factory=dict)
    publications: dict[str, _HomeLayer] = field(default_factory=dict)
    # versioned module name -> every provider name and alias that tree registered when it was loaded, also once a
    # folder of the same label replaced it (``user_provider_package``)
    published_names: dict[str, frozenset[str]] = field(default_factory=dict)
    # plugin module base name -> the package directory last loaded under it: a scan that no longer loads it
    # (removed, disabled, recalled, or its parent plugin is off) disposes of it
    packages: dict[str, Path] = field(default_factory=dict)
    # plugin module base name -> its package directory, for the packages the last scan found without their
    # ``__init__.py``: rebuilt by every scan, reported as load errors on top of ``errors``
    incomplete: dict[str, Path] = field(default_factory=dict)


_HOME_LAYERS: dict[str, _HomeLayer] = {}
_HOME_LAYERS_LOCK = threading.RLock()
# Shared lock synchronizing process-wide registry tables, home-layer mutations,
# aliases, generation counter, and list cache snapshots (``providers.plugin_reload``
# also locks via ``_HOME_LAYERS_LOCK``).
_REGISTRY_LOCK = _HOME_LAYERS_LOCK
# Serializes mirror updates against ``hermes_cli.auth.PROVIDER_REGISTRY`` without
# ever holding ``_REGISTRY_LOCK`` across cross-module sync callbacks.
_AUTH_MIRROR_LOCK = threading.RLock()
# Tracks every alias ever registered under a provider name so historical aliases
# from replaced registrations are cleaned from the auth mirror on unregister.
_OWNED_MIRROR_ALIASES: dict[str, set[str]] = {}
# The layer a ``$HERMES_HOME`` plugin import registers into. A ContextVar, not a module global:
# two turn threads scanning two profile homes at once must not cross-register. Never a lock held
# across the import itself — a thread mid-``import hermes_cli.auth`` (whose import calls
# ``list_providers()``) would block on it while the scanning thread waits on that module's import lock.
_REGISTRATION_TARGET: ContextVar[_HomeLayer | None] = ContextVar("_provider_registration_target", default=None)
# Set by :func:`bundled_profiles`: registrations made in this context are collected, nothing else.
_COLLECT: ContextVar[list | None] = ContextVar("_provider_collect", default=None)
_BUNDLED_IMPORT: ContextVar[bool] = ContextVar("_provider_bundled_import", default=False)

# Repo-root ``plugins/model-providers/`` — populated at discovery time.
_BUNDLED_PLUGINS_DIR = get_bundled_plugins_dir() / "model-providers"


def _sync_auth_registry() -> None:
    """Mirror profiles into the ``hermes_cli`` snapshots (auth registry, picker catalog) that are loaded.

    ``hermes_cli.auth`` takes its own snapshot of ``list_providers()`` when it is imported. If a
    plugin's imports pull that module in while :func:`_discover_providers` is still running, the
    snapshot is partial and later plugins never reach the auth registry ("Unknown provider",
    #102123). Calling back into auth once discovery is complete closes that window. Looked up via
    ``sys.modules`` on purpose: this layer must never import ``hermes_cli`` (that would run auth's
    top-level code mid-scan and risk a circular import). Never raises: registration must not fail
    because of the auth mirror.
    """
    auth_sync = getattr(sys.modules.get("hermes_cli.auth"), "sync_plugin_provider_registry", None)
    if auth_sync is not None:
        try:
            auth_sync()
        except Exception as exc:  # pragma: no cover — never break discovery
            logger.debug("hermes_cli.auth sync skipped: %s", exc, exc_info=True)
    with _AUTH_MIRROR_LOCK:
        for module, attr in (
            ("hermes_cli.models_catalog_static", "sync_plugin_provider_catalog"),
            ("hermes_cli.config_provider_env", "sync_registered_providers"),
        ):
            sync = getattr(sys.modules.get(module), attr, None)
            if sync is None:
                continue
            try:
                sync()
            except Exception as exc:  # pragma: no cover — never break discovery
                logger.debug("%s sync skipped: %s", module, exc)


def _auth_mirror_snapshot() -> tuple[int, list[ProviderProfile], _HomeLayer | None, bool]:
    """Ensure discovery and bound-home refresh, then snapshot ``(gen, profiles, layer, from_registry)``."""
    global _PROVIDER_LIST_CACHE
    if list_providers is not _DEFAULT_LIST_PROVIDERS:
        profiles = list_providers()
        layer = _bound_home_layer_no_refresh()
        with _REGISTRY_LOCK:
            return _REGISTRY_GENERATION, profiles, layer, False
    if not _discovered:
        _discover_providers()
    layer = _home_layer()
    with _REGISTRY_LOCK:
        if _PROVIDER_LIST_CACHE is None:
            seen: set[int] = set()
            cache: list[ProviderProfile] = []
            for profile in _REGISTRY.values():
                if id(profile) not in seen:
                    seen.add(id(profile))
                    cache.append(profile)
            _PROVIDER_LIST_CACHE = cache
        result = [p for p in _PROVIDER_LIST_CACHE if p.name not in layer.registry]
        result.extend({id(p): p for p in layer.registry.values()}.values())
        return _REGISTRY_GENERATION, result, layer, True


def _bound_home_layer_no_refresh() -> _HomeLayer | None:
    """Return the existing ``_HomeLayer`` for the bound home without filesystem stats."""
    try:
        from hermes_constants import get_hermes_home, hermes_home_key

        key = hermes_home_key(Path(get_hermes_home()))
    except (ImportError, OSError, ValueError):
        key = ""
    with _REGISTRY_LOCK:
        return _HOME_LAYERS.get(key)


def _auth_mirror_profile_state_locked(
    pp: ProviderProfile,
    *,
    expected_gen: int | None,
    layer: _HomeLayer | None,
    require_registered: bool = True,
) -> tuple[bool, bool, str | None]:
    """Validate snapshot generation and *pp* identity while holding ``_REGISTRY_LOCK``.

    Returns ``(is_current, is_home_profile, source)``.
    """
    if expected_gen is not None and _REGISTRY_GENERATION != expected_gen:
        return False, False, None
    home_pp = layer.registry.get(pp.name) if layer is not None else None
    shared_pp = _REGISTRY.get(pp.name)
    if home_pp is pp:
        return True, True, "user"
    if home_pp is None and shared_pp is pp:
        return True, False, _SOURCES.get(pp.name)
    if not require_registered and home_pp is None and shared_pp is None:
        return True, False, None
    return False, False, None


def _auth_mirror_resolve_locked(
    name: str,
    layer: _HomeLayer | None,
) -> tuple[ProviderProfile | None, ProviderProfile | None]:
    """Pure in-memory ``(home_profile, shared_profile)`` lookup while holding ``_REGISTRY_LOCK``."""
    shared = _ALIASES.get(name, name)
    home_target = (layer.aliases.get(name) or shared) if layer is not None else shared
    home_pp = layer.registry.get(home_target) if layer is not None else None
    return home_pp, _REGISTRY.get(shared)


def _auth_mirror_user_owns_alias_locked(
    pp: ProviderProfile,
    alias: str,
    layer: _HomeLayer | None,
) -> bool:
    """True when *alias* currently resolves to ``$HERMES_HOME`` profile *pp* (caller holds ``_REGISTRY_LOCK``)."""
    if layer is not None:
        canonical = layer.aliases.get(alias) or _ALIASES.get(alias, alias)
        if canonical in layer.registry:
            return layer.registry[canonical] is pp
    canonical = _ALIASES.get(alias, alias)
    return _REGISTRY.get(canonical) is pp and _SOURCES.get(canonical) == "user"


def _safe_worker() -> bool:
    from agent.safe_worker_policy import safe_worker_enabled
    return safe_worker_enabled()


def register_provider(profile: ProviderProfile) -> None:
    """Register a provider profile by name and aliases.

    Later registrations with the same name replace earlier ones — so user
    plugins under ``$HERMES_HOME/plugins/model-providers/`` can override
    bundled profiles without editing repo code. A registration made while a
    ``$HERMES_HOME`` plugin is being imported lands in that home's layer.
    """
    global _PROVIDER_LIST_CACHE, _REGISTRY_GENERATION
    collect = _COLLECT.get()
    if collect is not None:
        collect.append(profile)
        return
    if _safe_worker() and not _BUNDLED_IMPORT.get():
        return
    layer = _REGISTRATION_TARGET.get()
    with _REGISTRY_LOCK:
        _REGISTRY_GENERATION += 1
        _OWNED_MIRROR_ALIASES.setdefault(profile.name, set()).update(profile.aliases)
        if layer is not None:
            layer.registry[profile.name] = profile
            for alias, target in list(layer.aliases.items()):
                if target == profile.name and alias not in profile.aliases:
                    layer.aliases.pop(alias, None)
            for alias in profile.aliases:
                layer.aliases[alias] = profile.name
        else:
            _REGISTRY[profile.name] = profile
            _SOURCES[profile.name] = _current_source or "runtime"
            if _BUNDLED_IMPORT.get():
                _BUNDLED[profile.name] = profile
            for alias, target in list(_ALIASES.items()):
                if target == profile.name and alias not in profile.aliases:
                    _ALIASES.pop(alias, None)
            for alias in profile.aliases:
                _ALIASES[alias] = profile.name
            _PROVIDER_LIST_CACHE = None
    if _discovered and not _discovery_active():  # post-discovery registration: mirror it immediately
        _sync_auth_registry()


def _live_provider_state_locked(name: str) -> tuple[bool, set[str]]:
    """Return ``(still_registered_anywhere, active_aliases)`` while holding ``_REGISTRY_LOCK``."""
    still_live = name in _REGISTRY
    active_aliases: set[str] = {a for a, target in _ALIASES.items() if target == name}
    if still_live:
        active_aliases.update(_REGISTRY[name].aliases)
    for layer in _HOME_LAYERS.values():
        if name in layer.registry:
            still_live = True
            active_aliases.update(layer.registry[name].aliases)
            active_aliases.update(a for a, target in layer.aliases.items() if target == name)
    return still_live, active_aliases


def _restore_bundled_auth_mirror(
    registry: dict,
    *,
    name: str,
    restored_row: Any,
    restored_bundled: ProviderProfile,
    builtins: frozenset,
    mirrored: Any,
) -> None:
    """Restore a bundled provider's row and only the aliases it still owns."""
    if not (isinstance(mirrored, set) and name in mirrored and name not in builtins):
        return
    registry[name] = restored_row
    for alias in restored_bundled.aliases:
        if alias == name or alias in builtins:
            continue
        if _ALIASES.get(alias, alias) != name:
            continue
        row = dict.get(registry, alias)
        if row is not None and getattr(row, "id", None) != name:
            continue
        registry[alias] = restored_row


def _reconcile_auth_registry_after_unregister(
    name: str,
    *,
    removed_aliases: tuple[str, ...],
    restored_bundled: ProviderProfile | None,
    expected_gen: int,
) -> None:
    """Clean up or restore auth-registry mirror rows after :func:`unregister_provider`.

    Serialized under ``_AUTH_MIRROR_LOCK`` and generation/state aware under
    ``_REGISTRY_LOCK`` so a concurrent re-registration is never wiped by a
    stale unregister cleanup.
    """
    with _AUTH_MIRROR_LOCK:
        auth_mod = sys.modules.get("hermes_cli.auth")
        plugin_auth_mod = sys.modules.get("hermes_cli.auth_plugin_providers")
        if auth_mod is None or plugin_auth_mod is None:
            return
        mirrored = getattr(plugin_auth_mod, "PLUGIN_MIRRORED_PROVIDERS", None)
        builtins = getattr(auth_mod, "BUILTIN_PROVIDER_IDS", frozenset())
        registry = getattr(auth_mod, "PROVIDER_REGISTRY", None)
        if not isinstance(registry, dict):
            return

        restored_row = None
        if restored_bundled is not None:
            build_row = getattr(plugin_auth_mod, "_profile_row", None)
            if callable(build_row):
                restored_row = build_row(restored_bundled)

        with _REGISTRY_LOCK:
            still_live, active_aliases = _live_provider_state_locked(name)
            owned_aliases = set(_OWNED_MIRROR_ALIASES.get(name, ())) | set(removed_aliases)
            if still_live:
                _OWNED_MIRROR_ALIASES[name] = set(active_aliases)
            else:
                _OWNED_MIRROR_ALIASES.pop(name, None)
            gen_changed = _REGISTRY_GENERATION != expected_gen

            if not still_live:
                is_mirrored = isinstance(mirrored, set) and name in mirrored and name not in builtins
                if is_mirrored:
                    dict.pop(registry, name, None)
                    # Remove every non-builtin row/alias still owned by *name* (including
                    # historical aliases from prior replacements), without touching rows
                    # belonging to other providers.
                    for key, row in list(dict.items(registry)):
                        if key in builtins:
                            continue
                        if getattr(row, "id", None) == name:
                            dict.pop(registry, key, None)
                    mirrored.discard(name)
                else:
                    for alias in owned_aliases:
                        if alias == name or alias in builtins:
                            continue
                        row = dict.get(registry, alias)
                        if getattr(row, "id", None) == name:
                            dict.pop(registry, alias, None)
                return

            # Provider is still live (either restored to bundled, present in another
            # home layer, or concurrently re-registered): only remove stale aliases no
            # longer claimed by any live registration for *name*.
            stale_aliases = owned_aliases - active_aliases
            for alias in stale_aliases:
                if alias == name or alias in builtins:
                    continue
                row = dict.get(registry, alias)
                if getattr(row, "id", None) == name:
                    dict.pop(registry, alias, None)

            if restored_bundled is not None and not gen_changed and restored_row is not None:
                _restore_bundled_auth_mirror(
                    registry,
                    name=name,
                    restored_row=restored_row,
                    restored_bundled=restored_bundled,
                    builtins=builtins,
                    mirrored=mirrored,
                )


def _resolve_unregister_home_layer(name: str, expected: ProviderProfile | None) -> _HomeLayer | None:
    """Find the published home layer holding *expected* (or *name*) for retirement.

    Import staging (``_REGISTRATION_TARGET``) is only one candidate: ordinary
    post-import callers run without it, so an identity-qualified retirement
    locates the actual layer that published the exact object (bound home first,
    then other known home layers). ``None`` means the process-wide table.
    """
    target = _REGISTRATION_TARGET.get()
    if target is not None:
        return target
    bound = _bound_home_layer_no_refresh()
    candidates = [bound] if bound is not None else []
    candidates.extend(hl for hl in _HOME_LAYERS.values() if hl is not bound)
    for hl in candidates:
        if expected is not None:
            if hl.registry.get(name) is expected:
                return hl
        elif name in hl.registry:
            return hl
    return None


def unregister_provider(name: str, *, expected: ProviderProfile | None = None) -> bool:
    """Remove a registered provider profile (identity-safe when *expected* is given).

    Refuses to remove a live bundled provider registration. When removing an
    override of a bundled provider, restores the bundled fallback cleanly.
    Resolves a home-local publication from the layer that owns the exact
    object (not only while an import staging target is active).
    Returns ``True`` when the profile was removed, ``False`` otherwise.
    """
    global _PROVIDER_LIST_CACHE, _REGISTRY_GENERATION
    explicit_target = _REGISTRATION_TARGET.get()
    layer = _resolve_unregister_home_layer(name, expected)
    if layer is not None:
        with _REGISTRY_LOCK:
            current = layer.registry.get(name)
            if current is None or (expected is not None and current is not expected):
                if explicit_target is not None:
                    return False
                layer = None
            else:
                del layer.registry[name]
                owner = layer.owner.pop(name, None)
                if owner is not None:
                    publication = layer.publications.get(owner)
                    if publication is not None and publication.registry.get(name) is current:
                        publication.registry.pop(name, None)
                        publication.aliases = {
                            a: t for a, t in publication.aliases.items() if t != name
                        }
                removed_aliases = tuple(a for a, target in list(layer.aliases.items()) if target == name)
                for alias in removed_aliases:
                    layer.aliases.pop(alias, None)
                _REGISTRY_GENERATION += 1
                gen = _REGISTRY_GENERATION
                restored_bundled: ProviderProfile | None = None
    if layer is None:
        with _REGISTRY_LOCK:
            current = _REGISTRY.get(name)
            if current is None or (expected is not None and current is not expected):
                return False
            bundled = _BUNDLED.get(name)
            if (bundled is not None and current is bundled) or _SOURCES.get(name) == "bundled":
                return False
            removed_aliases = tuple(a for a, target in list(_ALIASES.items()) if target == name)
            for alias in removed_aliases:
                _ALIASES.pop(alias, None)
            if bundled is not None:
                _REGISTRY[name] = bundled
                _SOURCES[name] = "bundled"
                for alias in bundled.aliases:
                    owner = _ALIASES.get(alias)
                    if owner is None or owner == name:
                        _ALIASES[alias] = name
                restored_bundled = bundled
            else:
                del _REGISTRY[name]
                _SOURCES.pop(name, None)
                restored_bundled = None
            _PROVIDER_LIST_CACHE = None
            _REGISTRY_GENERATION += 1
            gen = _REGISTRY_GENERATION

    _reconcile_auth_registry_after_unregister(
        name,
        removed_aliases=removed_aliases,
        restored_bundled=restored_bundled,
        expected_gen=gen,
    )
    return True


def bundled_profile(name: str) -> ProviderProfile | None:
    """Return the bundled registration even if a later profile shadows it.

    Called on another thread while discovery runs, it waits up to ``_DISCOVERY_WAIT_S`` for it.
    """
    if not _discovered:
        _discover_providers()
    if (_discovering and _discovery_thread != threading.get_ident()
            and not _DISCOVERY_DONE.wait(_DISCOVERY_WAIT_S)):
        logger.warning("Provider discovery still running after %.0fs; %s resolved without waiting for it",
                       _DISCOVERY_WAIT_S, name)
    with _REGISTRY_LOCK:
        return _BUNDLED.get(name)


def provider_source(name: str) -> str | None:
    """Discovery source of the profile currently registered under *name* (see ``_SOURCES``), or None.

    ``"user"`` is what lets a ``$HERMES_HOME`` plugin re-registering a bundled name win in
    ``hermes_cli.auth.PROVIDER_REGISTRY`` too — a bundled profile never rewrites a built-in row.
    """
    layer = _home_layer()
    with _REGISTRY_LOCK:
        canonical = layer.aliases.get(name) or _ALIASES.get(name, name)
        if canonical in layer.registry:
            return "user"
        return _SOURCES.get(canonical)


def user_provider_package(name: str) -> Path | None:
    """The ``$HERMES_HOME`` package that alone publishes *name* in the bound home, else None.

    None too while anything else Hermes loaded uses *name* as a provider's name or alias, whichever of them is
    live: the saved logins under it may be the other one's. Raises ``PermissionError`` when a folder that shares the
    package's label has code Hermes did not load as it is now: nobody knows whether that publishes *name*."""
    from providers.plugin_reload import tree_fingerprint

    layer = _home_layer()
    with _HOME_LAYERS_LOCK:
        owner = layer.owner.get(name, "")
        package = layer.packages.get(owner)
        contested = name in _REGISTRY or name in _ALIASES or any(
            name in staged.registry or name in staged.aliases
            for base, staged in layer.publications.items() if base != owner)
    if package is None or contested:
        return None
    twin = _same_label_folder(package) if owner == _user_module_name(package.name, _bound_home_layer()[2]) else None
    if twin is None:
        return package
    # One of the two replaced the other's publication, so go by what the twin registered when it was loaded.
    names = layer.published_names.get(f"{owner}_{tree_fingerprint(twin)}")
    if names is None:
        raise PermissionError(
            f"The folder {'/'.join(twin.parts[-2:])} has the same name as this package and its code is not loaded, so "
            f"Hermes cannot tell whether it also publishes {name!r}. Remove that folder, or fix it and restart Hermes")
    return None if name in names else package


def _same_label_folder(package: Path) -> Path | None:
    """The other folder that loads under the label of *package*, a folder of its own in ``plugins/`` or
    ``plugins/model-providers/``. None when Hermes would load no provider code from it."""
    if package.parent.name == "model-providers":
        twin = package.parent.parent / package.name
        return twin if (twin / "__init__.py").exists() and _declares_model_provider_kind(twin) else None
    twin = package.parent / "model-providers" / package.name
    return twin if (twin / "__init__.py").exists() else None


def package_folder(directory: Path, *, companion: bool) -> str:
    """The name saved logins keep for the package in *directory*, a resolved path, so a linked folder counts by its
    target: the folder, or ``<plugin>/<folder>`` for a *companion*, a package inside a plugin."""
    return f"{directory.parent.name}/{directory.name}" if companion else directory.name


def publisher_folder(name: str) -> str | None:
    """The ``package_folder`` of the package whose profile Hermes runs for *name* in the bound home.

    When several packages publish *name*, it is the one that is live. Empty for a publisher without a plugin folder
    (a pip entry point); None when nothing publishes *name*."""
    if not _discovered:
        _discover_providers()
    layer, _, key = _bound_home_layer()
    if not _discovery_active():
        _home_layer()
    canonical = layer.aliases.get(name) or _ALIASES.get(name, name)  # as ``get_provider_profile`` resolves it
    base = layer.owner.get(canonical, "")
    if (package := layer.packages.get(base)) is not None:
        return package_folder(package.resolve(), companion=base != _user_module_name(package.name, key))
    if _SOURCES.get(canonical) == "bundled" and canonical not in layer.registry:
        return _BUNDLED_FOLDERS.get(canonical, "")
    return "" if canonical in layer.registry or canonical in _REGISTRY else None


# ``has_named_custom_provider`` walks the provider registry (``_shadowed_by_builtin`` →
# ``resolve_provider``, which formats an AuthError for unregistered names) and loads config
# on every call — ~2.5 ms per miss (Enough1122's profile on #120901, 40-50x the old miss
# path). This sits on the profile-miss path that ``model_metadata._strip_provider_prefix``
# reaches per model/prefix, so it must not be paid per iteration. Memo per home keyed on
# the config file's ``file_signature`` — the same invalidation signal ``load_config`` uses —
# so an edit re-arms the next lookup, and multiplex homes never borrow each other's answers.
_NAMED_CUSTOM_MEMO: dict[str, dict[str, bool]] = {}
_NAMED_CUSTOM_MEMO_SIG: dict[str, Any] = {}
_NAMED_CUSTOM_MEMO_NO_SIG = object()


def _has_named_custom_provider(name: str, home: Path | None, hkey: str) -> bool:
    """``has_named_custom_provider`` memoized on the home's config cache version."""
    from hermes_cli.config_backend import config_cache_version

    try:
        sig = config_cache_version(home / "config.yaml") if home is not None else None
    except OSError:
        sig = None  # no readable config: nothing configured, stable until one appears
    memo = _NAMED_CUSTOM_MEMO.get(hkey)
    if memo is None or _NAMED_CUSTOM_MEMO_SIG.get(hkey, _NAMED_CUSTOM_MEMO_NO_SIG) != sig:
        memo = {}
        _NAMED_CUSTOM_MEMO[hkey] = memo
        _NAMED_CUSTOM_MEMO_SIG[hkey] = sig
    if name in memo:
        return memo[name]
    from hermes_cli.runtime_provider_custom import has_named_custom_provider

    memo[name] = has_named_custom_provider(name)
    return memo[name]


def get_provider_profile(name: str) -> ProviderProfile | None:
    """Look up a provider profile by name or alias.

    Returns None if the provider has no profile (falls back to generic).
    """
    if not _discovered:
        _discover_providers()
    layer, home, key = _bound_home_layer()
    checked = _refresh_home_layer(layer, home, key)

    def lookup(n: str) -> ProviderProfile | None:
        with _REGISTRY_LOCK:
            canonical = layer.aliases.get(n) or _ALIASES.get(n, n)
            return layer.registry.get(canonical) or _REGISTRY.get(canonical)

    profile = lookup(name)
    # A newly installed provider is normally first requested by its new name, so a miss
    # re-checks the plugin dirs now (unless this call just did) instead of waiting for the
    # periodic check. ``custom:<route>`` misses resolve to the generic profile below and the
    # picker asks for them once per model, so they wait for the periodic check.
    is_custom_route = isinstance(name, str) and name.lower().startswith("custom:")
    if profile is None and not is_custom_route and not checked and _miss_recheck_due(layer, name):
        if _refresh_home_layer(layer, home, key, force=True):
            profile = lookup(name)
    # Named custom routes share the generic wire policy unless a plugin
    # explicitly registered that route. Other names retain exact lookup.
    if profile is None and is_custom_route:
        profile = lookup("custom")
    # Bare named custom providers (not ``custom:<name>``) that are configured in
    # ``providers:`` / ``custom_providers:`` but lack an explicit profile entry
    # also share the generic wire policy. The helper is memoized (see
    # ``_has_named_custom_provider``) so the miss path stays cheap for per-model loops.
    if profile is None and isinstance(name, str) and not is_custom_route and not _safe_worker():
        if _has_named_custom_provider(name, home, key):
            profile = lookup("custom")
    return profile


def _miss_recheck_due(layer: _HomeLayer, name: str) -> bool:
    """Whether a miss for *name* may force a plugin-dir check now: once per name per stamp TTL.

    Registry ids with no profile (``openai-api``, ``xai-oauth`` …) are looked up on every request;
    re-statting for each defeated the TTL. A new name still forces at once, so a just-installed
    provider is found on its first request; a repeat miss waits for the periodic check.
    """
    now = time.monotonic()
    last = layer.misses.get(name)
    if last is not None and now - last < _PLUGIN_DIR_STAMP_TTL_SECONDS:
        return False
    if len(layer.misses) >= 512:
        layer.misses.clear()
    layer.misses[name] = now
    return True


def routed_model_rejects_vision_tool_messages(provider: str, model: str) -> bool:
    """Whether an active route or its aggregator-targeted model rejects image tool parts.

    Routing aggregators such as ``openrouter`` send vendor-prefixed model IDs
    (for example, ``xiaomi/mimo-v2.5``), but their own profile cannot describe
    every routed provider's tool-message compatibility. Preserve the transport
    profile as the default and consult a registered target profile only for
    routing aggregators. Missing or unrecognized identities deliberately fail open.
    """
    provider_name = str(provider or "").strip().lower()
    profile = get_provider_profile(provider_name)
    if profile is not None and profile.supports_vision_tool_messages is False:
        return True
    # Routing aggregators accept a ``vendor/model`` identifier while the request is sent
    # to the aggregator; the target provider can have stricter message-shape support than
    # the aggregator's generic OpenAI-compatible transport profile.
    from hermes_cli.providers import is_routing_aggregator
    if not is_routing_aggregator(provider_name):
        return False

    target_name, separator, _ = str(model or "").strip().partition("/")
    if not separator or not target_name:
        return False
    target_profile = get_provider_profile(target_name.strip().lower())
    return target_profile is not None and target_profile.supports_vision_tool_messages is False


_HOST_PROFILE_MEMO: dict[tuple, tuple[tuple, ProviderProfile | None]] = {}


def registry_generation() -> int:
    """Counter bumped by every provider registration; key memos of profile answers on it."""
    with _REGISTRY_LOCK:
        return _REGISTRY_GENERATION


def bound_registry_key() -> tuple[str, int]:
    """``(bound home key, registry generation)`` after the periodic plugin-dir check.

    Key for per-home memos of profile-derived answers: each profile home has its own plugins, and
    any registration (a plugin installed while the process runs) moves the generation.
    """
    if not _discovered:
        _discover_providers()
    layer, home, key = _bound_home_layer()
    _refresh_home_layer(layer, home, key)
    with _REGISTRY_LOCK:
        return key, _REGISTRY_GENERATION


def _host_claims(host: str, claimed: str) -> bool:
    claimed = str(claimed or "").strip().lower().rstrip(".")
    return bool(claimed) and (host == claimed or host.endswith("." + claimed))


def profile_for_host(url: str, *, metadata: bool = False) -> ProviderProfile | None:
    """The registered profile whose declared ``hostnames`` match *url*'s host (exact or subdomain).

    *metadata* also matches ``metadata_hostnames``. Resolved against the bound home's providers, so a
    ``$HERMES_HOME`` plugin installed after import (or in another profile) is seen; memoized per
    (home, host) until the registry changes, because wire paths ask on every request.
    """
    from utils import base_url_hostname

    host = base_url_hostname(url) if url else ""
    if not host:
        return None
    if not _discovered:
        _discover_providers()
    layer, home, key = _bound_home_layer()
    _refresh_home_layer(layer, home, key)
    with _REGISTRY_LOCK:
        token = (_REGISTRY_GENERATION, id(_REGISTRY), len(_REGISTRY), len(layer.registry))
    memo_key = (key, host, metadata)
    cached = _HOST_PROFILE_MEMO.get(memo_key)
    if cached is not None and cached[0] == token:
        return cached[1]
    found = None
    for profile in list_providers():
        hosts = (*profile.hostnames, *profile.metadata_hostnames) if metadata else profile.hostnames
        if any(_host_claims(host, claimed) for claimed in hosts):
            found = profile
            break
    _HOST_PROFILE_MEMO[memo_key] = (token, found)
    return found


def list_providers() -> list[ProviderProfile]:
    """Return all registered provider profiles (one per canonical name); the bound home's
    ``$HERMES_HOME`` plugins shadow process-wide profiles of the same name."""
    global _PROVIDER_LIST_CACHE
    if not _discovered:
        _discover_providers()
    layer = _home_layer()
    with _REGISTRY_LOCK:
        if _PROVIDER_LIST_CACHE is None:
            # Deduplicate: _REGISTRY has canonical names; _ALIASES points to same objects
            seen: set[int] = set()
            cache: list[ProviderProfile] = []
            for profile in _REGISTRY.values():
                if id(profile) not in seen:
                    seen.add(id(profile))
                    cache.append(profile)
            _PROVIDER_LIST_CACHE = cache
        result = [p for p in _PROVIDER_LIST_CACHE if p.name not in layer.registry]
        result.extend({id(p): p for p in layer.registry.values()}.values())
    return result


_DEFAULT_LIST_PROVIDERS = list_providers


def unlisted_provider_names() -> set[str]:
    """Registered profiles that discovery surfaces (provider pickers, setup lists, the accounts tab)
    must not offer: pre-release ones the user has not opted into.

    Resolution never consults this: an unlisted profile still resolves, authenticates and serves
    turns by name. A raising ``listed()`` counts as unlisted, because a broken gate must never
    advertise a dark launch.
    """
    hidden: set[str] = set()
    for profile in list_providers():
        try:
            if not profile.listed():
                hidden.add(profile.name)
        except Exception:
            logger.debug("provider %s listed() raised; hiding it", profile.name, exc_info=True)
            hidden.add(profile.name)
    return hidden


def bound_profile_resolver():
    """``resolve(name) -> (home plugin profile, process-wide profile)`` for the home bound now.

    *name* may be an alias. For process-wide mirrors read per home (``hermes_cli.auth``'s
    ``PROVIDER_REGISTRY``), so cheap enough per lookup: no discovery, no miss re-scan; only the
    periodic plugin-dir stamp check, skipped mid-scan so a plugin reading the mirror while it imports
    cannot re-enter its own scan.
    """
    layer = _bound_home_layer()[0] if _discovery_active() else _home_layer()

    def resolve(name: str) -> tuple[ProviderProfile | None, ProviderProfile | None]:
        with _REGISTRY_LOCK:
            shared = _ALIASES.get(name, name)
            return layer.registry.get(layer.aliases.get(name) or shared), _REGISTRY.get(shared)
    return resolve


def _home_layer(*, force_stamp_check: bool = False) -> _HomeLayer:
    """The layer for the home bound right now, importing plugin dirs it has not seen yet."""
    layer, home, key = _bound_home_layer()
    _refresh_home_layer(layer, home, key, force=force_stamp_check)
    return layer


def refresh_bound_home() -> None:
    """Re-scan the bound home's plugin dirs now and forget its remembered misses: a plugin was just
    installed or updated there, and the periodic check (or a name's miss back-off) would hide it for up
    to a TTL. The scan runs even when no plugin dir was added: an update changes files inside one."""
    layer, home, key = _bound_home_layer()
    _refresh_home_layer(layer, home, key, force=True, rescan=True)


def _bound_home_layer() -> tuple[_HomeLayer, Path | None, str]:
    try:
        from hermes_constants import get_hermes_home, hermes_home_key

        home = Path(get_hermes_home())
        key = hermes_home_key(home)
    except Exception:
        home, key = None, ""
    with _HOME_LAYERS_LOCK:
        layer = _HOME_LAYERS.get(key)
        if layer is None:
            layer = _HOME_LAYERS[key] = _HomeLayer()
    return layer, home, key


def _refresh_home_layer(layer: _HomeLayer, home: Path | None, key: str, *, force: bool = False,
                        rescan: bool = False) -> bool:
    """Re-stat the layer's plugin dirs when due (or *force*d); True when it stat'ed this call.
    *rescan* scans even when the dir stamps did not move (an update rewrites files inside a plugin).

    Stamps are read before the scan: a plugin that lands mid-scan changes them and the next
    check picks it up. Checking on a short cadence keeps a newly installed plugin discoverable
    without making every model lookup perform two filesystem stats.
    """
    now = time.monotonic()
    from agent.safe_worker_policy import safe_worker_enabled

    # A safe worker loads no ``$HERMES_HOME`` provider plugins.
    if home is None or safe_worker_enabled():
        return False
    config_stamp = _config_stamp(home) if layer.gates is not None else None
    if not (
        force
        or config_stamp != layer.config_stamp
        or layer.stamp_checked_at is None
        or now - layer.stamp_checked_at >= _PLUGIN_DIR_STAMP_TTL_SECONDS
    ):
        return False
    stamps = _plugin_dir_stamps(home)
    layer.config_stamp = config_stamp
    if rescan or stamps != layer.stamps or _plugin_lists_changed(layer):
        if layer.gates is None:
            layer.config_stamp = _config_stamp(home)
        # Judge the stamps' age before scanning: a slow scan must not let a stamp read before it
        # look settled afterwards and get remembered over an install that landed mid-scan.
        settled = _plugin_dir_stamps_settled(stamps)
        layer.gates = None  # populated only for homes with provider plugins
        if os.path.normcase(os.path.realpath(home)) != key:
            return False
        _scan_home_layer(layer, key)
        layer.misses.clear()
        # A stamp still inside its mtime tick may not move for an install landing in that same
        # tick, which would hide the plugin until some later change: keep it unremembered so the
        # next periodic check scans again, until the stamps settle.
        layer.stamps = stamps if settled else ()
        # Publish the completed layer -- stamps AND check time -- before auth
        # sync: it calls list_providers(), which re-enters this function. An
        # unpublished stamp rescanned forever; an unpublished check time
        # re-stats the plugin dirs inside the TTL.
        if layer.gates is None:
            layer.config_stamp = None
        layer.stamp_checked_at = now
        if _discovered and not _discovery_active():
            _sync_auth_registry()
    layer.stamp_checked_at = now
    return True


def _config_stamp(home: Path) -> tuple[int, int, int] | None:
    try:
        info = (home / "config.yaml").stat()
    except OSError:
        return None
    return info.st_ino, info.st_mtime_ns, info.st_size


def _plugin_lists() -> _PluginLists:
    from hermes_cli.plugins import _get_disabled_plugins, _get_enabled_plugins

    enabled = _get_enabled_plugins()
    return frozenset(_get_disabled_plugins()), None if enabled is None else frozenset(enabled)


def _plugin_lists_changed(layer: _HomeLayer) -> bool:
    """Whether the last scan of user providers predates a change to ``plugins.disabled`` or ``plugins.enabled``."""
    return layer.gates is not None and _plugin_lists() != layer.gates


def _plugin_dir_stamps(home: Path) -> tuple:
    """mtimes of ``plugins/`` and ``plugins/model-providers/``: they change when a child is added."""
    def stamp(path: Path):
        try:
            return os.stat(path).st_mtime_ns
        except OSError:
            return None
    return (stamp(home / "plugins"), stamp(home / "plugins" / "model-providers"))


def _plugin_dir_stamps_settled(stamps: tuple) -> bool:
    """Whether every stamp is at least one mtime tick away from now (either side: clock skew)."""
    now = time.time_ns()
    return all(s is None or abs(now - s) >= _PLUGIN_DIR_MTIME_TICK_NS for s in stamps)


def _user_plugins_dir() -> Path | None:
    """Return ``$HERMES_HOME/plugins/model-providers/`` if it exists."""
    try:
        from hermes_constants import get_hermes_home

        d = get_hermes_home() / "plugins" / "model-providers"
        return d if d.is_dir() else None
    except Exception:
        return None


def _installed_plugins_dir() -> Path | None:
    """Return ``$HERMES_HOME/plugins/`` if it exists.

    This is where ``hermes plugins install`` clones a plugin — flat, one
    directory per plugin, NOT under ``model-providers/``. See
    :func:`_discover_installed_provider_plugins`.
    """
    try:
        from hermes_constants import get_hermes_home

        d = get_hermes_home() / "plugins"
        return d if d.is_dir() else None
    except Exception:
        return None


def _manifest_field(plugin_dir: Path, key: str, *, recover: bool = True) -> str | None:
    """Top-level ``key`` of ``plugin_dir``'s manifest, or None. With *recover*, a manifest that is not a
    YAML mapping is line-scanned for it, so a plugin turned off or recalled by name stays recognised."""
    for filename in ("plugin.yaml", "plugin.yml"):
        manifest = plugin_dir / filename
        if not manifest.is_file():
            continue
        try:
            text = manifest.read_text(encoding="utf-8", errors="replace" if recover else "strict")
        except (OSError, UnicodeError):
            return None
        from hermes_yaml import YAMLError
        from pm.plugin_declarations import parsed_manifest
        try:
            data = parsed_manifest(text)
        except YAMLError:
            data = None  # malformed third-party manifest: the line scan below recovers the field
        if isinstance(data, dict):
            value = data.get(key)
            return None if value is None else str(value).strip()
        if not recover:
            return None
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#") or ":" not in stripped:
                continue
            name, _, value = stripped.partition(":")
            if name.strip() == key:
                return value.strip().strip("\"'")
        return None
    return None


def _declares_model_provider_kind(plugin_dir: Path) -> bool:
    """Whether the manifest declares ``kind: model-provider``: only that kind is imported from the flat
    install directory; every other plugin there belongs to ``PluginManager``. A manifest that does not
    parse declares nothing, as in ``pm.plugins_state`` and the plugin list."""
    return _manifest_field(plugin_dir, "kind", recover=False) == "model-provider"


def _scan_home_layer(layer: _HomeLayer, key: str) -> None:
    """Import the bound home's not-yet-imported provider plugins into *layer*.

    ``$HERMES_HOME/plugins/model-providers/<name>/`` first, then plugins cloned flat by
    ``hermes plugins install`` into ``$HERMES_HOME/plugins/<name>/`` that declare
    ``kind: model-provider`` (PluginManager owns every other kind there), and the packages such a plugin
    lists under ``provides_model_providers``. Per-home module names let two profiles carry the same plugin
    without aliasing each other's registrations. A package this scan no longer loads is disposed of.
    """
    token = _REGISTRATION_TARGET.set(layer)
    _SCANNING_HOME.depth = getattr(_SCANNING_HOME, "depth", 0) + 1
    live: dict[str, Path] = {}
    incomplete: dict[str, Path] = {}
    try:
        user_dir = _user_plugins_dir()
        if user_dir is not None:
            for child in sorted(user_dir.iterdir()):
                if child.is_dir() and not child.name.startswith(("_", ".")):
                    _scan_package(layer, child, child.name, key, live, incomplete)
        installed_dir = _installed_plugins_dir()
        if installed_dir is not None:
            for child in sorted(installed_dir.iterdir()):
                if not child.is_dir() or child.name.startswith(("_", ".")) or child.name == "model-providers":
                    continue
                if _declares_model_provider_kind(child):
                    _scan_package(layer, child, child.name, key, live, incomplete)
                    continue
                for companion in _companion_packages(layer, child):
                    _scan_package(layer, companion, f"{child.name}/{companion.name}", key, live, incomplete)
        # A half-written update is no removal: like a failed import, the previous version keeps serving.
        kept = {base for base, path in incomplete.items() if _same_package(layer.packages.get(base), path)}
        for base_name in layer.packages.keys() - live.keys() - kept:
            _dispose_package(layer, base_name)
        layer.incomplete = {base: path for base, path in incomplete.items() if base not in live}
    finally:
        _REGISTRATION_TARGET.reset(token)
        _SCANNING_HOME.depth -= 1


def _scan_package(layer: _HomeLayer, plugin_dir: Path, label: str, home_key: str, live: dict[str, Path],
                  incomplete: dict[str, Path]) -> None:
    """Load one ``$HERMES_HOME`` provider package under its *label* and record it in *live* when it may serve, or in
    *incomplete* when its code is missing. ``plugins/`` and ``plugins/model-providers/`` can both hold the label:
    the directory it was last loaded from is the one whose missing code counts."""
    from providers.plugin_reload import tree_fingerprint

    loaded = _import_plugin_dir(plugin_dir, "user", home_key=home_key, label=label)
    base_name = _user_module_name(label, home_key)
    if loaded:
        live[base_name] = plugin_dir
        # A failed import also counts as loaded: the previous version keeps serving, and stays its own directory's.
        owner, tree = layer.packages.get(base_name), layer.trees.get(base_name)
        if owner is None or tree is None or _same_package(owner, plugin_dir) or tree[0] == tree_fingerprint(plugin_dir):
            layer.packages[base_name] = plugin_dir
    elif loaded is None and (base_name not in incomplete or _same_package(layer.packages.get(base_name), plugin_dir)):
        incomplete[base_name] = plugin_dir


def _same_package(loaded: Path | None, plugin_dir: Path) -> bool:
    """Whether a label's *loaded* directory is *plugin_dir*. The home in front of it is not compared: a linked
    profile's changes when the link is renamed."""
    return loaded is not None and loaded.parts[-2:] == plugin_dir.parts[-2:]


def _companion_packages(layer: _HomeLayer, plugin_dir: Path) -> list[Path]:
    """The ``provides_model_providers`` packages inside an installed plugin, while the general plugin loader
    would load that plugin: they come and go with it, and are never copied elsewhere."""
    from hermes_cli.plugins import gate_manifest, parse_manifest_file

    manifest_file = next((f for f in (plugin_dir / "plugin.yaml", plugin_dir / "plugin.yml") if f.is_file()), None)
    manifest = parse_manifest_file(manifest_file, plugin_dir, "user", "") if manifest_file else None
    if manifest is None or not manifest.provides_model_providers:
        return []
    layer.gates = lists = _plugin_lists()
    disabled, enabled = lists
    if gate_manifest(manifest, set(disabled), None if enabled is None else set(enabled)).action == "placeholder":
        return []
    return [plugin_dir / name for name in manifest.provides_model_providers]


def _dispose_package(layer: _HomeLayer, base_name: str) -> None:
    """Withdraw a package the bound home no longer loads and forget its plugin-host profile extraction, so
    turning it back on imports it again like a cold start does in either isolation mode."""
    from hermes_cli.plugin_host_profiles import forget_hosted_profiles
    from providers.plugin_reload import withdraw

    plugin_dir = layer.packages.pop(base_name, None)
    if plugin_dir is None:  # a concurrent scan of this home disposed of it first
        return
    withdraw(layer, base_name)
    forget_hosted_profiles(plugin_dir)
    if not plugin_dir.exists():
        layer.errors.pop(plugin_dir.name, None)


def _discovery_active() -> bool:
    """Whether registrations now land in a registry still being built: process-wide discovery runs, or
    this thread is inside a home scan. Mirroring into auth or re-checking the home then would read it
    half-built (or re-enter the scan)."""
    return _discovering or getattr(_SCANNING_HOME, "depth", 0) > 0


def _has_manifest(plugin_dir: Path) -> bool:
    return any((plugin_dir / name).is_file() for name in ("plugin.yaml", "plugin.yml"))


def _plugin_disabled(plugin_dir: Path) -> bool:
    """Whether ``plugins.disabled`` names this plugin, so its import-time code never runs (#137671).
    Names mirror ``gate_manifest``: the manifest name, the dir, and ``model-providers/<dir>``."""
    from hermes_cli.plugins import _get_disabled_plugins

    disabled = _get_disabled_plugins()
    layer = _REGISTRATION_TARGET.get()
    if layer is not None:
        layer.gates = _plugin_lists()
    if not disabled:
        return False
    names = {plugin_dir.name, f"model-providers/{plugin_dir.name}", _manifest_field(plugin_dir, "name")}
    return bool(names & disabled)


def _plugin_recalled(plugin_dir: Path) -> bool:
    """Whether the catalog removal list names this plugin, so its import-time code never runs: a plugin
    recalled after it was installed stops loading here as it does in the general loader (``gate_manifest``),
    through the same offline check, which honours an install made with ``--allow-removed``. The refusal is
    the dir's recorded load error (``plugin_load_error``)."""
    from hermes_cli.plugins_cmd_catalog import installed_plugin_removal

    name = _manifest_field(plugin_dir, "name") or plugin_dir.name
    removed = installed_plugin_removal(name, plugin_dir)
    if removed is None:
        return False
    error = f"removed from the Hermes plugin catalog: {removed.reason or 'no reason recorded'}"
    logger.warning("Refusing to load provider plugin '%s' — %s; run `hermes plugins remove`", name, error)
    layer = _REGISTRATION_TARGET.get()
    if layer is not None:
        layer.errors[plugin_dir.name] = error
    return True


def _home_digest(home_key: str) -> str:
    return hashlib.sha1(home_key.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]


@on_retire
def _drop_home_layer(home_key: str) -> None:
    from hermes_cli.plugin_host_profiles import forget_hosted_profiles
    from providers.plugin_reload import forget_home

    with _HOME_LAYERS_LOCK:
        layer = _HOME_LAYERS.pop(home_key, None)
    if layer is not None:
        for plugin_dir in layer.packages.values():
            forget_hosted_profiles(plugin_dir)
        forget_home(_home_digest(home_key))


def _user_module_name(label: str, home_key: str) -> str:
    """*label*: the package directory name, or ``<plugin>/<dir>`` for a package shipped inside a plugin."""
    digest = _home_digest(home_key)
    # The slug is only for reading: ``kit/route``, ``kit__route`` and ``kit-route`` are different packages.
    package = hashlib.sha1(label.encode("utf-8", "surrogatepass"), usedforsecurity=False).hexdigest()[:10]
    return f"_hermes_user_provider_{digest}_{package}_{re.sub(r'[^0-9A-Za-z]+', '_', label)}"


def _import_plugin_dir(plugin_dir: Path, source: str, *, home_key: str = "", label: str = "") -> bool | None:
    """Import a single plugin directory so it self-registers; False when it is gone or its gates keep it out,
    None when it is an installed plugin whose code is missing.

    ``source`` is "bundled" or "user"; it is recorded per registered profile (``_SOURCES``).
    """
    if source != "bundled" and _plugin_disabled(plugin_dir):
        if (layer := _REGISTRATION_TARGET.get()) is not None:
            layer.errors.pop(plugin_dir.name, None)  # disabling is not a failed import
        return False
    incomplete = not (plugin_dir / "__init__.py").exists()
    if incomplete and (source == "bundled" or not _has_manifest(plugin_dir)):
        return False
    if source != "bundled" and _plugin_recalled(plugin_dir):
        return False
    if incomplete:
        return None
    if source == "bundled":
        # A stable import path (``plugins.model_providers.<name>``) so relative imports work.
        _exec_plugin_module(plugin_dir, source, f"plugins.model_providers.{plugin_dir.name.replace('-', '_')}")
        return True
    # User plugins load under a per-home module name so profiles don't alias each other.
    _import_user_plugin_dir(plugin_dir, source, _user_module_name(label or plugin_dir.name, home_key))
    return True


def _import_user_plugin_dir(plugin_dir: Path, source: str, module_name: str) -> None:
    """Import a ``$HERMES_HOME`` plugin: into the layer being scanned through ``providers.plugin_reload``,
    which also swaps in an updated tree whole (#153300); outside a scan (``plugin_dev``) directly."""
    if _REGISTRATION_TARGET.get() is not None:
        from providers.plugin_reload import import_into_layer
        import_into_layer(plugin_dir, source, module_name)
    else:
        _import_user_module(plugin_dir, source, module_name)


def _import_user_module(plugin_dir: Path, source: str, module_name: str,
                        code_dir: Callable[[], Path] | None = None) -> None:
    """*code_dir*: makes the dir in-process code is imported from (a frozen copy of *plugin_dir*), default the
    dir. Called only on the in-process path: the plugin host reads *plugin_dir*."""
    from hermes_cli.config import load_config_readonly
    from hermes_cli.plugin_isolation import ISOLATION_HOST, isolation_mode
    config = load_config_readonly() or {}  # one read decides this load, refusal included
    if isolation_mode(config) == ISOLATION_HOST:  # the plugin's code runs in the plugin host
        _import_hosted_plugin_dir(plugin_dir, source, module_name, config=config)
    else:
        _exec_plugin_module(code_dir() if code_dir else plugin_dir, source, module_name, plugin_dir)


def _import_hosted_plugin_dir(plugin_dir: Path, source: str, module_name: str, *,
                              config: Mapping[str, Any]) -> None:
    """Register a plugin's profiles as plugin-host proxies. A profile that cannot cross the host
    boundary (e.g. it overrides ``create_client``) is refused with a stated reason, recorded as the
    dir's load error, while its hosted siblings keep loading: the same refusal the pip entry-point
    loader gives. The refusal is decided on *config*, the read that chose this path, never on a
    later one. The host is keyed by *plugin_dir*."""
    global _current_source
    from hermes_cli.plugin_host_profiles import load_hosted_profiles
    from hermes_cli.plugin_isolation import in_process_provider_refusal
    layer = _REGISTRATION_TARGET.get()
    if layer is not None and module_name in layer.hosted:
        return  # already imported into this home's layer
    _current_source = source
    try:
        hosted, in_process = load_hosted_profiles(plugin_dir, module_name)
        for profile in hosted:
            register_provider(profile)
    except Exception as exc:  # health: allow BLE001 -- plugin load boundary (moved from _import_plugin_dir): one broken plugin never breaks discovery
        logger.warning("Failed to load user provider plugin %s in the plugin host: %s", plugin_dir.name, exc)
        _note_load_result(plugin_dir, exc)
        return
    finally:
        _current_source = None
    # The plugin's own extraction names these profiles, so that answer may only refuse them.
    refusal = in_process_provider_refusal(plugin_dir.name, in_process, config=config) if in_process else None
    if refusal is not None:
        logger.warning("%s", refusal)
        if layer is not None:
            layer.errors[plugin_dir.name] = refusal
    if layer is not None:
        layer.hosted.add(module_name)


def _exec_plugin_module(plugin_dir: Path, source: str, module_name: str, installed: Path | None = None) -> None:
    global _current_source
    from hermes_cli.plugins_loader import adopt_published_for
    adopt_published_for(plugin_dir)
    if module_name in sys.modules:
        return  # already imported

    _current_source = source
    try:
        spec = importlib.util.spec_from_file_location(
            module_name, plugin_dir / "__init__.py", submodule_search_locations=[str(plugin_dir)]
        )
        if spec is None or spec.loader is None:
            return
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        publish_profiles(module, register_provider, installed=installed)
        _note_load_result(plugin_dir, None)
    except Exception as exc:  # health: allow BLE001 -- plugin import boundary (moved from _import_plugin_dir): one broken plugin never breaks discovery
        logger.warning(
            "Failed to load %s provider plugin %s: %s", source, plugin_dir.name, exc
        )
        sys.modules.pop(module_name, None)
        _note_load_result(plugin_dir, exc)
    finally:
        _current_source = None


def _note_load_result(plugin_dir: Path, exc: BaseException | None) -> None:
    """Record (or clear) a ``$HERMES_HOME`` plugin's import error on the home layer importing it: the
    general plugin manager lists a model-provider dir with no error, so this is the only record of why it
    registered nothing."""
    layer = _REGISTRATION_TARGET.get()
    if layer is None:  # bundled: process-wide, never a home's plugin
        return
    if exc is None:
        layer.errors.pop(plugin_dir.name, None)
    else:
        layer.errors[plugin_dir.name] = f"{type(exc).__name__}: {exc}"


def plugin_load_error(plugin: str) -> str:
    """The error the bound home's provider plugin dir *plugin* raised on its last import, else ``""``."""
    return plugin_load_errors().get(plugin, "")


def plugin_load_errors() -> dict[str, str]:
    """Every bound-home provider plugin dir whose last import raised or whose code is missing, mapped to its error."""
    layer = _home_layer()
    return layer.errors | {path.name: f"incomplete plugin: {path / '__init__.py'} is missing"
                           for path in layer.incomplete.values()}


def _discover_entry_point_providers() -> None:
    """Import pip-installed provider plugins via the ``hermes_agent.plugins``
    entry-point group so they self-register.

    A distribution ships::

        [project.entry-points."hermes_agent.plugins"]
        acme-inference = "acme_hermes_plugin:register"

    The target may be either a **callable** (``module:func`` — invoked with no
    args; typically calls ``register_provider(profile)``) or a **module**
    (``module`` — imported for its module-level ``register_provider`` side
    effect, mirroring the directory-plugin ``__init__.py`` contract).

    Gating and safety:

    * **Opt-in.** Entry-point plugins are subject to the same
      ``plugins.enabled`` allow-list (and ``plugins.disabled`` deny-list) the
      general PluginManager enforces — a pip package is never imported just
      because it is installed. An entry point whose name is not enabled is
      skipped without loading.
    * **Provider targets only.** The ``hermes_agent.plugins`` group is shared
      with general plugins whose target is ``register(ctx)``. Callables that
      require arguments are skipped here (the PluginManager owns them);
      provider registration hooks take no arguments by contract.

    Failures are swallowed per-entry (a broken third-party package must not
    break provider discovery) and logged at warning level. This scan runs
    first, so filesystem plugins (bundled + ``$HERMES_HOME``) keep their
    documented override precedence via last-writer-wins in
    ``register_provider()`` — a pip package cannot hijack a first-party
    provider name.
    """
    try:
        import importlib.metadata as _md
    except Exception:  # pragma: no cover — importlib.metadata always present ≥3.8
        return

    # Same opt-in gate as the general PluginManager: only entry points named
    # in ``plugins.enabled`` load, and ``plugins.disabled`` always wins.
    try:
        from hermes_cli.plugins import _get_disabled_plugins, _get_enabled_plugins

        enabled = _get_enabled_plugins()  # None = nothing enabled yet (opt-in default)
        disabled = _get_disabled_plugins()
    except Exception:  # pragma: no cover — config layer unavailable
        enabled, disabled = None, set()
    if not enabled:
        return

    group = "hermes_agent.plugins"
    try:
        eps = _md.entry_points()
        # Python 3.10+ exposes .select(); older returns a dict-like mapping.
        if hasattr(eps, "select"):
            group_eps = list(eps.select(group=group))
        else:  # pragma: no cover — legacy interpreters
            group_eps = list(eps.get(group, []))  # type: ignore[attr-defined]
    except Exception as exc:
        logger.debug("entry-point provider scan skipped: %s", exc)
        return

    for ep in group_eps:
        if ep.name not in enabled or ep.name in disabled:
            logger.debug(
                "entry-point provider %r skipped: not enabled in config", ep.name
            )
            continue
        from hermes_cli.plugin_isolation import in_process_import_refusal
        refusal = in_process_import_refusal(f"pip-installed model-provider plugin {ep.name!r}")
        if refusal:
            logger.warning("%s", refusal)
            continue
        try:
            loaded = ep.load()
        except Exception as exc:
            logger.warning(
                "Failed to load entry-point provider plugin %r: %s", ep.name, exc
            )
            continue
        # ``module:func`` → callable we invoke; bare ``module`` → import side
        # effect already happened during load(). Only call when it's callable
        # AND zero-arg: general plugins in this shared group expose
        # ``register(ctx)`` (requires an argument) and belong to the
        # PluginManager, not the provider registry.
        if callable(loaded):
            if _requires_arguments(loaded):
                logger.debug(
                    "entry-point %r skipped by provider scan: target requires "
                    "arguments (general plugin owned by PluginManager)",
                    ep.name,
                )
                continue
            try:
                loaded()
            except Exception as exc:
                logger.warning(
                    "Entry-point provider plugin %r raised on invocation: %s",
                    ep.name,
                    exc,
                )


def _requires_arguments(fn) -> bool:
    """True when ``fn`` cannot be called with zero arguments.

    Used to distinguish provider registration hooks (zero-arg by contract)
    from general plugin hooks (``register(ctx)``) sharing the same entry-point
    group. Unintrospectable callables (C extensions) are treated as zero-arg
    and left to the per-entry exception guard.
    """
    import inspect

    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):  # pragma: no cover — builtins/C callables
        return False
    for param in sig.parameters.values():
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ) and param.default is inspect.Parameter.empty:
            return True
    return False


def bundled_profiles() -> list[ProviderProfile]:
    """Every bundled provider profile, one per name (the last registration wins, in discovery
    order), WITHOUT config and without touching the registry: each bundled plugin is executed into
    a private module whose registrations are collected. For descriptive catalogs, which must not
    depend on config or on discovery having run."""
    collected: list[ProviderProfile] = []
    token = _COLLECT.set(collected)
    try:
        for child in _bundled_plugin_dirs():
            init = child / "__init__.py"
            if not init.exists():
                continue
            name = f"_hermes_provider_catalog_{child.name.replace('-', '_')}"
            spec = importlib.util.spec_from_file_location(name, init, submodule_search_locations=[str(child)])
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module  # relative imports inside the plugin
            try:
                spec.loader.exec_module(module)
            except Exception as exc:  # health: allow BLE001 -- one broken plugin never breaks the catalog
                logger.debug("provider catalog skipped %s: %s", child.name, exc)
    finally:
        _COLLECT.reset(token)
    return list({p.name: p for p in collected}.values())


def _discover_providers() -> None:
    """Populate the process-wide registry.

    Order:
      0. Pip-installed plugins (``hermes_agent.plugins`` entry points)
      1. Bundled plugins at ``<repo>/plugins/model-providers/<name>/``
      2. Legacy per-file modules at ``providers/<name>.py`` (back-compat)

    Each step imports its plugins, which call ``register_provider()`` at
    module-level. Later steps win on name collision. ``$HERMES_HOME`` plugins are
    per profile home and load through :func:`_home_layer` at lookup time.
    A safe worker runs step 1 only.
    """
    global _discovered, _discovering, _discovery_thread
    with _DISCOVERY_LOCK:  # one thread runs discovery; the others see it in flight
        if _discovered:
            return
        _DISCOVERY_DONE.clear()
        _discovery_thread = threading.get_ident()
        _discovering = True
        _discovered = True
    try:
        (_discover_bundled_providers if _safe_worker() else _run_discovery_steps)()
    finally:
        _discovering = False
        _discovery_thread = None
        _DISCOVERY_DONE.set()
        # hermes_cli.auth may have been imported by a plugin during discovery and snapshotted a
        # partial profile list — hand it the complete one (no-op unless auth is already loaded).
        _sync_auth_registry()


def _bundled_plugin_dirs() -> list[Path]:
    if not _BUNDLED_PLUGINS_DIR.is_dir():
        return []
    return [child for child in sorted(_BUNDLED_PLUGINS_DIR.iterdir())
            if child.is_dir() and not child.name.startswith(("_", "."))]


def _discover_bundled_providers() -> None:
    token = _BUNDLED_IMPORT.set(True)
    try:
        for child in _bundled_plugin_dirs():
            _import_plugin_dir(child, "bundled")
            _BUNDLED_FOLDERS.update({name: child.name for name in _BUNDLED.keys() - _BUNDLED_FOLDERS.keys()})
    finally:
        _BUNDLED_IMPORT.reset(token)


def _run_discovery_steps() -> None:
    """The discovery passes, in precedence order (see :func:`_discover_providers`)."""
    # 0. Pip-installed plugins — entry points in the ``hermes_agent.plugins``
    #    group (the same group the general PluginManager uses). The manager
    #    records model-provider manifests for introspection but deliberately
    #    does NOT import them — provider lifecycle is owned here — so without
    #    this step a ``pip install``ed provider never calls
    #    ``register_provider()`` and is never selectable.
    #
    #    Discovered FIRST, i.e. lowest precedence: because
    #    ``register_provider()`` is last-writer-wins, running this before the
    #    filesystem steps means a bundled or ``$HERMES_HOME`` profile of the
    #    same name always overrides a pip-installed one. That prevents a
    #    third-party package from silently hijacking a first-party provider
    #    name (e.g. ``openrouter``) while still letting pip packages add
    #    genuinely new providers.
    _discover_entry_point_providers()

    # 1. Bundled plugins — shipped with hermes-agent.
    _discover_bundled_providers()

    # 2. Legacy single-file profiles at providers/<name>.py. Kept for
    #    back-compat — if someone drops a ``providers/foo.py`` into an
    #    editable install, it still works without the plugin layout.
    try:
        import pkgutil

        import providers as _pkg

        for _importer, modname, _ispkg in pkgutil.iter_modules(_pkg.__path__):
            if modname.startswith("_") or modname == "base":
                continue
            try:
                importlib.import_module(f"providers.{modname}")
            except ImportError as exc:
                logger.warning(
                    "Failed to import legacy provider module %s: %s", modname, exc
                )
    except Exception:
        pass

    # (Pip entry-point providers are discovered in step 0, before the
    # filesystem plugins, so first-party profiles always win on name
    # collision — see _discover_entry_point_providers.)
