"""Replace a running tool-only plugin with its newly published version, without touching anything else.

:class:`~hermes_cli.plugins.PluginManager` decides when; this module checks that the candidate keeps the
plugin's tool contract, imports it beside the running version and swaps the registrations in one step.
"""

from __future__ import annotations

import logging
import sys
import threading
import types
import weakref
from collections import deque
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable
from uuid import uuid4

from hermes_cli.plugin_sdk import registration
from hermes_cli.plugins_context import PluginContext
from hermes_cli.plugins_discovery import _get_disabled_plugins, _get_enabled_plugins, gate_manifest, resolve_manifest_winners
from hermes_cli.plugins_ledger import PluginRegistration
from hermes_cli.plugins_loader import (
    _evict_modules, _load_error_text, _plugin_home_scope, hermes_fit_error, imported_by_name, in_plugin_load_worker,
    load_package, missing_python_dependencies, revision_package_name, run_with_load_deadline,
)
from hermes_cli.plugins_manifest import PluginManifest
from hermes_cli.plugins_revision import (
    ReloadFailure, ReloadResult, UnfreezablePluginLayout, publication_versions, reload_revision,
)
from registration_lifecycle import replacement_coordinator
from utils import env_var_enabled

if TYPE_CHECKING:
    from hermes_cli.plugins import LoadedPlugin, PluginManager

logger = logging.getLogger("hermes_cli.plugins")


_RETIRED: deque[str] = deque()  # module names whose cached availability checks are still to be forgotten


def retire_package(module: types.ModuleType, handlers: list) -> None:
    """Release a replaced or unloaded package, but only after the last outstanding registry handler is gone."""
    if not handlers:
        _evict_modules(module.__name__)
        return
    from tools.registry import forget_checks_of

    while _RETIRED:
        forget_checks_of(_RETIRED.popleft())
    name, retired, held = module.__name__, weakref.ref(module), [None] * len(handlers)

    def release():
        # The garbage collector may run this inside any lock this thread holds, so it takes none.
        held.pop()
        if held:
            return
        if retired() is not None and sys.modules.get(name) is retired():
            _evict_modules(name, forget_checks=False)
        _RETIRED.append(name)

    for handler in handlers:
        weakref.finalize(handler, release).atexit = False


class _ToolReloadContext(PluginContext):
    """Collect registrations on the real context without exposing a half-installed tool set."""

    def __init__(self, manifest: PluginManifest, manager: PluginManager, entries: dict):
        super().__init__(manifest, manager)
        self.entries = entries
        self.pending: dict[str, PluginRegistration] = {}
        self.refused = False  # a different tool contract: register() still runs to its end, and nothing is published
        self.cleanups: list[Callable[[], None]] = []
        self.broken = False  # a registration ordinary discovery would fail on too
        self.closed = False
        self.activated = False
        self.settled = threading.Event()  # activated or given up

    def _stage_registration(self, method, *args, **kwargs):
        if self.closed:
            # The plugin's own thread or a handler: from activation on this is an ordinary context. The switch
            # that follows register() waits for no plugin code, so neither does this wait for long.
            if self.settled.wait(30) and self.activated:
                return method(self, *args, **kwargs)
            raise ValueError("This version of the plugin was not activated")
        if method.__name__ != "register_tool":
            if method.__name__ == "on_unload":
                callback = args[0] if args else kwargs["callback"]
                if not callable(callback):
                    self.broken = True
                    raise TypeError("on_unload callback must be callable")
                self.cleanups.append(callback)
            return self._refuse(method.__name__)
        return self._stage_tool(method, *args, **kwargs)

    def _refuse(self, kind: str) -> PluginRegistration:
        """Leave this version to a full load. Raising here would stop register() before it reached the on_unload()
        that stops what it has started, and the full load would then run beside that."""
        self.refused = True
        return PluginRegistration(kind, "", lambda: None, plugin_key=self.plugin_id)

    def clean_up(self) -> None:
        while self.cleanups:
            try:
                self.cleanups.pop()()
            except Exception:
                logger.warning("Plugin %s: an on_unload callback failed", self.plugin_id, exc_info=True)

    def _stage_tool(self, method, name: str, toolset: str, schema: dict, handler: Callable,
                    check_fn: Callable | None = None, requires_env: list | None = None, is_async: bool = False,
                    description: str = "", emoji: str = "", override: bool = False,
                    default_platforms: tuple[str, ...] | list[str] = (), strict_args: bool = False,
                    validate_args: Callable[[dict], None] | None = None) -> PluginRegistration:
        """Takes what ``PluginContext.register_tool`` takes, and publishes it only if the contract is unchanged."""
        # Freeze contract data. A plugin may reuse its lists before publish runs.
        try:
            schema, requires_env = deepcopy(schema), list(requires_env or ())
            platforms = None if default_platforms is None else frozenset(map(str, default_platforms))
            if not callable(handler):
                raise TypeError("Tool handler must be callable")
        except TypeError:
            self.broken = True
            raise
        previous = self.entries.get(name)
        # Dynamic callbacks must keep their identity across imports.
        if (previous is None or name in self.pending or override
                or previous.check_fn is not check_fn or previous.validate_args is not validate_args
                or (previous.toolset, previous.schema, previous.is_async, previous.requires_env, previous.emoji,
                    previous.description, previous.strict_args, previous.default_platforms)
                != (toolset, schema, is_async, requires_env, emoji,
                    description or schema.get("description", ""), strict_args, platforms)):
            return self._refuse("tool")

        def publish():
            actual = method(self, name, toolset, schema, handler, check_fn=check_fn, requires_env=requires_env,
                            is_async=is_async, description=description, emoji=emoji, default_platforms=platforms,
                            strict_args=strict_args, validate_args=validate_args)
            if actual is None:
                raise ValueError("Tool replacement was refused")
            handle.release = actual.dispose
            handle.publish = None

        handle = PluginRegistration("tool", name, lambda: None, plugin_key=self.plugin_id, publish=publish)
        self.pending[name] = handle
        self._staged.append(handle)
        return handle


def can_reload_tools(manager: PluginManager, key: str) -> bool:
    """Memory-only eligibility check. Hosted and mixed registrations need a full activation."""
    from tools.registry import registry

    with manager._discovery_lock:
        old = manager._plugins.get(key)
        if not old or not old.enabled or old.error or old.deferred or old.module is None or old.publication is None:
            return False
        manifest = old.manifest
        if (not old.tools_registered or manifest.source != "user" or manifest.kind != "standalone"
                or manifest.portable or not manifest.path or Path(key).name != key or manifest.name != key
                or manifest.requires_plugins or manifest.python_dependencies or manifest.provides_locales
                or manifest.provides_model_providers):
            return False
        if imported_by_name(old.module.__name__) or any(
                other.enabled and dependency.get("id") == key
                for other in manager._plugins.values() for dependency in other.manifest.requires_plugins):
            return False  # other plugins hold this version's code and have to load again with it
        for name in old.tools_registered:
            entry = registry.snapshot_registration(name, scope=manager.scope_key)
            # Its own callbacks are new objects in every version, so no replacement could match them.
            if entry is not None and any(fn is not None and registry._plugin_owner_of(fn) == old.module.__name__
                                         for fn in (entry.check_fn, entry.validate_args)):
                return False
        # The slot an override holds would pass its replacement without asking for the grant again.
        return all(r.kind in {"tool", "tool_override_policy"} and not r.override
                   for r in manager._ownership_ledger.get(key, ()))


def reload_changed_plugins(manager: PluginManager, keys: set[str], *, automatic: bool = False) -> set[str]:
    """Replace approved directory tool sets, keeping unrelated registrations and active calls."""
    if not keys or not manager._sweep_finished or in_plugin_load_worker() or env_var_enabled("HERMES_SAFE_MODE"):
        return set()

    switched = set()
    notify = set()
    with _plugin_home_scope(manager.owner_home):
        versions = publication_versions(manager.owner_home)
        manifests = resolve_manifest_winners(manager._collect_directory_manifests())
        for key in sorted(keys & versions.keys() & manifests.keys()):
            # Share one attempt per receipt without blocking discovery during imports.
            request = (key, versions[key])
            attempt = Future()
            with manager._discovery_lock:
                active = manager._plugins.get(key)
                if active is None or active.publication == versions[key]:
                    continue
                failure = active.reload_failure
                if automatic and failure is not None and failure.blocks(versions[key]):
                    continue
                pending = manager._reload_requests.setdefault(request, attempt)
                if pending is attempt:
                    # Generation numbers restart on reinstall. Order by admission, not magnitude.
                    active.latest_reload = versions[key]
            if pending is not attempt:
                if pending.result():
                    switched.add(key)
                continue
            result = ReloadResult.REJECTED
            try:
                result = _replace_tool_plugin(manager, key, manifests, versions[key])
                if result is ReloadResult.ACTIVATED:
                    switched.add(key)
                    notify.add(key)
            except (Exception, SystemExit) as exc:
                logger.warning("Plugin %s could not be replaced, keeping its current activation: %s", key,
                               _load_error_text(exc),
                               exc_info=logger.isEnabledFor(logging.DEBUG))
            finally:
                with manager._discovery_lock:
                    if key not in switched and manager._plugins.get(key) is active and active.latest_reload == versions[key]:
                        active.reload_failure = ReloadFailure.record(
                            versions[key], active.reload_failure, result,
                        )
                    manager._reload_requests.pop(request)
                attempt.set_result(key in switched)
    if notify:
        manager._notify_plugins_reloaded(sorted(notify))
    return switched


def _registered_entries(manager: PluginManager, loaded: LoadedPlugin, owned: list[PluginRegistration]) -> dict:
    """The live registry entries of a tool-only plugin, including tools it added after register() returned."""
    from tools.registry import registry

    sdk = bool(vars(loaded.module)["__plugin_archive__"].fingerprint)  # its handlers are Hermes' own wrappers
    entries = {}
    for name in dict.fromkeys([*loaded.tools_registered, *(r.key for r in owned if r.kind == "tool")]):
        entry = registry.snapshot_registration(name, scope=manager.scope_key)
        if entry is not None and (sdk or registry._plugin_owner_of(entry.handler) == loaded.module.__name__):
            entries[name] = entry
    return entries


def _replace_tool_plugin(manager: PluginManager, key: str, manifests: dict, version: tuple[int, str]) -> ReloadResult:
    from hermes_cli.plugins import LoadedPlugin
    from hermes_cli.plugins_cmd import PluginScanBlocked, _scan_plugin_tree
    from pm.store import tree_digest
    from tools.registry import registry

    manifest = manifests[key]
    root = manager.owner_home / "plugins" / key
    with manager._discovery_lock:
        if not manager.can_reload_tools(key):
            return ReloadResult.INELIGIBLE
        old = manager._plugins[key]
        if old.publication == version or old.module is None:
            return ReloadResult.REJECTED
        if replace(old.manifest, version=manifest.version, description=manifest.description) != manifest:
            return ReloadResult.INELIGIBLE
        prior = list(manager._ownership_ledger[key])
        entries = {name: registry.snapshot_registration(name, scope=manager.scope_key)
                   for name in old.tools_registered}
        previous_name = old.module.__name__
        if any(e is None or registry._plugin_owner_of(e.handler) != previous_name for e in entries.values()):
            return ReloadResult.INELIGIBLE
        # A failed register() can leave module globals mutated. Never reuse that module on retry.
        module_name = f"{manager._policy_module_name(manifest)}__attempt_{uuid4().hex}"

    def approved() -> bool:
        return (not root.is_symlink() and root.resolve(strict=True) == manager.owner_home.resolve() / "plugins" / key
                and Path(manifest.path).resolve(strict=True) == root.resolve()
                and not manager._runs_in_plugin_host(manifest) and not hermes_fit_error(manifest)
                and gate_manifest(manifest, _get_disabled_plugins(), _get_enabled_plugins(),
                                  frozenset(manifests)).action == "load"
                and tree_digest(root) == version[1] and publication_versions(manager.owner_home).get(key) == version)

    # Retry only I/O that failed before executing candidate code. Even an
    # OSError from import/register may follow an irreversible side effect.
    try:
        if not approved() or missing_python_dependencies(manifest):
            return ReloadResult.INELIGIBLE  # a full load adopts the published environment, or names what is missing
        revision = reload_revision(root)
        _scan_plugin_tree(root, key, force=False)
    except (PluginScanBlocked, UnfreezablePluginLayout):
        # The install already settled the scan (--force, a reviewed pin), and a link or native code needs
        # the ordinary importer. Never run either unasked, but a requested activation takes the same full
        # discovery as a restart.
        return ReloadResult.INELIGIBLE
    except OSError:
        return ReloadResult.UNREADABLE
    ctx = _ToolReloadContext(manifest, manager, entries)
    # Bind the plugin's permission and profile before any of its code runs, as a full load does. Code that
    # calls the tool registry directly would otherwise register for every profile, over built-in tools.
    package_name = revision_package_name(root, module_name, revision)
    staged_policy = registry.register_plugin_override_policy(
        package_name, ctx._tool_override_allowed(""), scope=manager.scope_key)

    def prepare():
        module = load_package(root, module_name, category=True, expected_revision=revision)
        try:
            if not callable(getattr(module, "register", None)) and registration(module) is not None:
                ctx.refused = True  # an SDK Plugin() owns services that only a full activation sets up
                raise ValueError("Hot replacement requires a register() function")
            try:
                module.register(ctx)
            finally:
                ctx.clean_up()
            return module
        except BaseException:
            _evict_modules(module.__name__)
            raise
        finally:
            ctx.closed = True
            if ctx._load_abandoned:
                _evict_modules(module.__name__)

    try:
        try:
            candidate = run_with_load_deadline(key, ctx, prepare)
        except BaseException:
            ctx.settled.set()
            raise
        finally:
            # Publishing takes its own lease. Code still running after this has no permission, and the
            # registry keeps knowing which plugin and profile it belongs to.
            registry.restore_plugin_override_policy(package_name, staged_policy, None, scope=manager.scope_key)
    except UnfreezablePluginLayout:  # raised before any of the candidate's code ran
        return ReloadResult.INELIGIBLE
    except Exception:
        if ctx.refused and not ctx.broken:
            return ReloadResult.INELIGIBLE
        raise
    loaded = LoadedPlugin(manifest=manifest, module=candidate, enabled=True, publication=version)
    try:
        if ctx.broken or not all(r.active for r in ctx.pending.values()):
            raise ValueError("register() left an invalid or withdrawn tool registration")
        if ctx.refused or ctx.pending.keys() != entries.keys() or not approved():
            return ReloadResult.INELIGIBLE
        if _publish_tool_replacement(manager, key, old, loaded, ctx, prior):
            return ReloadResult.ACTIVATED
        return ReloadResult.INELIGIBLE  # the running registrations changed meanwhile
    finally:
        ctx.settled.set()
        if manager._plugins.get(key) is not loaded:
            _evict_modules(candidate.__name__)


def _publish_tool_replacement(manager: PluginManager, key: str, old: LoadedPlugin, loaded: LoadedPlugin,
                              ctx: _ToolReloadContext, prior: list[PluginRegistration]) -> bool:
    from tools.registry import registry

    # Use the registrars' lock order. No import, register() or plugin teardown runs inside this
    # section: the old ledger consists solely of policy and scoped tool leases.
    with manager._discovery_lock:
        if (old.module is None or loaded.module is None or manager._plugins.get(key) is not old
                or any(not r.active for r in prior)
                or len(manager._ownership_ledger[key]) != len(prior)):
            return False
        retired = {**_registered_entries(manager, old, prior), **ctx.entries}
        start = len(manager._registration_order)
        # Consult profile permissions before taking the tools lock. The candidate has its own
        # module namespace, so its policy cannot change how the previous handlers are treated.
        manager._track_tool_override_policy(loaded.manifest, loaded.module.__name__)
        with replacement_coordinator.transaction(), registry._lock:
            try:
                if any(registry.snapshot_registration(n, scope=manager.scope_key) is not e
                       for n, e in ctx.entries.items()):
                    raise RuntimeError("The active tool changed while staging its replacement")
                manager._publish_staged_registrations(ctx)
                manager._attribute_registrations(loaded, key, start)
            except BaseException:
                manager._dispose_registrations([r for r in manager._registration_order[start:] if r.plugin_key == key])
                raise
            manager._plugins[key] = loaded
            ctx.activated = True
            vars(loaded.module)["__plugin_archive__"].version = loaded.publication
            manager._dispose_registrations(prior)
            # Plugins may keep the returned handles in module globals. A disposed handle
            # no longer needs its bound lease, which would pin the old registry handler.
            for registration in prior:
                registration.release = lambda: None
            retire_package(old.module, [entry.handler for entry in retired.values()])
            retired.clear()
            ctx.entries.clear()
            ctx.pending.clear()
    return True
