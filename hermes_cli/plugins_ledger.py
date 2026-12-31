"""Registration ownership ledger and unload: every plugin registration is recorded with its inverse so force
reload / targeted unload unwind registries in reverse order. Mixed into :class:`hermes_cli.plugins.PluginManager`.
"""

from __future__ import annotations

import contextvars
import logging
import threading
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Set, Union

from registration_lifecycle import replacement_coordinator
from hermes_cli.plugins_loader import _plugin_home_scope
from hermes_cli.plugins_manifest import PluginManifest, manifest_key

if TYPE_CHECKING:  # pragma: no cover
    from hermes_cli.plugins import LoadedPlugin

logger = logging.getLogger("hermes_cli.plugins")
# Active PluginContext during registrar/policy tracking so each handle is tied to the exact load
# attempt that created it (not just plugin_key).
_ACTIVE_LOAD_CTX: contextvars.ContextVar[Any] = contextvars.ContextVar("hermes_active_load_ctx", default=None)


def _hook_source_of(name: str, module: Any) -> Optional[tuple]:
    """(plugin name, resolved ``__file__``) identity shared by the general and memory loaders."""
    source = getattr(module, "__file__", None)
    return (name, str(Path(source).resolve())) if source else None


def _loaded_hook_source(loaded: LoadedPlugin) -> tuple[str, str] | None:
    manifest = loaded.manifest
    if loaded.module is None and manifest.source in {"user", "project"} and manifest.path:
        return manifest.name, str((Path(manifest.path) / "__init__.py").resolve())
    return _hook_source_of(manifest.name, loaded.module)


@dataclass
class PluginRegistration:
    """One host-owned registration plus its inverse, so force reload unwinds registries in reverse order
    (including restoring the entry an override replaced)."""

    kind: str
    key: str
    release: Callable[[], None]
    plugin_key: str = ""
    # Process-global host infrastructure (e.g. dashboard-auth providers): kept out of ``_registration_order``
    # so unload-all cannot dispose it, but still disposed by a *targeted* unload and evicted on force
    # re-discovery when the plugin no longer re-registers it.
    # See #91701.
    persistent: bool = False
    # A ``transform_llm_output`` registration that must see the reply before the user does
    # (``register_hook(..., hold_stream=True)``; read by ``PluginDispatchMixin.holds_stream``).
    hold_stream: bool = False
    # Staged change applied only once the plugin's load succeeded (``_publish_staged_registrations``); a failed
    # or timed-out load disposes the handle first, so the change is never applied.
    publish: Optional[Callable[[], Any]] = None
    _disposed: bool = field(default=False, init=False, repr=False)
    _on_dispose: Optional[Callable[[PluginRegistration], None]] = field(default=None, init=False, repr=False)

    @property
    def active(self) -> bool:
        """Whether this handle still owns an active registration."""
        return not self._disposed

    def dispose(self) -> None:
        """Release this registration once; repeated disposal is harmless."""
        if self._disposed:
            return
        self._disposed = True
        try:
            self.release()
        finally:
            if self._on_dispose is not None:
                self._on_dispose(self)


class PluginLedgerMixin:
    scope_key: str
    _hooks: dict[str, list[Callable]]
    _hook_owners: dict[tuple[str, int], str]
    _unload_generation: int
    _registration_lock: threading.RLock
    _inflight_loads: dict[str, set[Any]]
    _plugin_unload_gen: dict[str, int]
    _platform_auto_rearm: dict[str, tuple[int, float]]
    _plugin_loaded_listeners: list[Callable]
    _plugins_reloaded_listeners: list[Callable]
    _stop_event_worker: Callable[[], None]

    def _track_registration(
        self, manifest: PluginManifest, kind: str, key: str, release: Callable[[], None], *,
        persistent: bool = False,
    ) -> PluginRegistration:
        """Record one registration under its canonical plugin key. ``persistent`` ones (process-global host
        infrastructure) stay in the ownership ledger for attribution but NOT in ``_registration_order``, so a
        routine unload cannot dispose them; the handle still releases on explicit ``dispose()``.

        See #91701.
        """
        registration = PluginRegistration(
            kind=kind, key=key, release=release, plugin_key=manifest_key(manifest), persistent=persistent)
        registration._on_dispose = lambda disposed: self._forget_registrations([disposed])
        with self._registration_lock:
            self._ownership_ledger.setdefault(registration.plugin_key, []).append(registration)
            if not persistent:
                self._registration_order.append(registration)
            active_ctx = _ACTIVE_LOAD_CTX.get()
            if active_ctx is not None:
                owned = getattr(active_ctx, "_owned_handles", None)
                if isinstance(owned, list):
                    owned.append(registration)
        return registration

    def _track_scoped_registration(
        self, manifest: PluginManifest, kind: str, name: str, registry: Any, current: Any,
        previous: Any, *, finalize: Optional[Callable[[], None]] = None,
    ) -> PluginRegistration:
        """Lease one ``(kind, scope, name)`` slot of a scope-keyed process-global registry. Unload calls
        ``registry.restore_registration(name, current, replacement, scope=...)`` — identity-conditional, so a
        later generation is never removed by an earlier owner."""
        scope = self.scope_key
        lease = replacement_coordinator.acquire(
            (kind, scope, name), current=current, previous=previous,
            restore=lambda replacement: registry.restore_registration(name, current, replacement, scope=scope),
            finalize=finalize,
        )
        return self._track_registration(manifest, kind, name, lease.dispose)

    def _track_context_reference(
        self, manifest: PluginManifest, provider: Any, register: Callable[..., Any],
    ) -> PluginRegistration:
        """Claim ``provider.prefix`` in the process-wide context-reference table and record the claim. The table
        keeps the provider when the plugin unloads, so the same plugin on the same manager loading again (a
        reload) holds the prefix with no live claim: its new provider is staged and published on load success.
        A live claim (a second registration in the same load), another plugin or another manager is refused."""
        prefix, plugin_key = provider.prefix.lower().strip(), manifest_key(manifest)
        reclaim = not any(r.active and r.kind == "context_reference" and r.key == prefix
                          for r in self._ownership_ledger.get(plugin_key, ()))
        publish = register(provider, owner=(plugin_key, weakref.ref(self)), reclaim=reclaim)
        registration = self._track_registration(manifest, "context_reference", prefix, lambda: None)
        registration.publish = publish
        return registration

    @staticmethod
    def _publish_staged_registrations(ctx: Any) -> None:
        """Apply the staged changes of a plugin load that succeeded: only the ones this load's ``ctx`` made.
        Neither an offset into ``_registration_order`` (an earlier registration disposed mid-load shortens it)
        nor the plugin's whole ledger (a timed-out load's worker can stage into it late) is safe."""
        for registration in ctx._staged:
            if registration.active and registration.publish is not None:
                registration.publish()
        ctx._staged.clear()  # a provider that keeps its ctx must not keep the provider it replaced

    def _active_persistent(self) -> list[PluginRegistration]:
        """Live persistent registrations across every plugin in the ownership ledger."""
        return [r for owned in self._ownership_ledger.values() for r in owned if r.persistent and r.active]

    def _evict_stale_persistent_registrations(self) -> None:
        """After re-discovery, dispose parked persistent handles whose plugin did not re-register the same
        ``(kind, key)``. Re-registered ones are dropped WITHOUT disposing — the same object re-registered would
        pass the identity check and evict the live entry.

        Persistent registrations (process-global host infrastructure such as dashboard-auth providers)
        survive an unload-all by design (#91701); ``_unload_scoped`` parks their handles in
        ``_persistent_carryover``. After a re-discovery pass, three cases exist for each parked handle:
        """
        if not self._persistent_carryover:
            return
        parked, self._persistent_carryover = self._persistent_carryover, []
        current = {(r.kind, r.key) for r in self._active_persistent()}
        stale = [r for r in parked if r.active and (r.kind, r.key) not in current]
        for registration in stale:
            logger.info(
                "Evicting persistent registration %s/%s: plugin '%s' no "
                "longer supplies it after re-discovery", registration.kind, registration.key, registration.plugin_key,
            )
        self._dispose_registrations(stale)

    @staticmethod
    def _remove_identity(values: list, target: Any) -> bool:
        """Remove the last exact object match from a registration list."""
        index = next((i for i in range(len(values) - 1, -1, -1) if values[i] is target), None)
        if index is None:
            return False
        del values[index]
        return True

    def _remove_callback(self, mapping: dict[str, list[Callable]], key: str, callback: Callable) -> None:
        callbacks = mapping.get(key)
        if callbacks is None:
            return
        self._remove_identity(callbacks, callback)
        if not callbacks:
            mapping.pop(key, None)
        if mapping is self._hooks and not any(cb is callback for cb in callbacks):
            self._hook_owners.pop((key, id(callback)), None)

    def _restore_mapping(self, mapping: dict[str, Any], key: str, current: Any, previous: Optional[Any]) -> bool:
        """Restore a manager-local mapping only when *current* is still present."""
        if mapping.get(key) is not current:
            return False
        if previous is None:
            mapping.pop(key, None)
        else:
            mapping[key] = previous
        return True

    def _restore_value(self, attribute: str, current: Any, previous: Any) -> bool:
        """Restore a manager-local value only when *current* is still active."""
        if getattr(self, attribute) is not current:
            return False
        setattr(self, attribute, previous)
        return True

    def _remove_name_if_unowned(self, kind: str, names: set[str], name: str) -> None:
        """Drop *name* from the manager-local name set once no active ledger entry owns it."""
        if not any(r.active and r.kind == kind and r.key == name for r in self._registration_order):
            names.discard(name)

    def _remove_tool_name_if_unowned(self, name: str) -> None:
        self._remove_name_if_unowned("tool", self._plugin_tool_names, name)

    def _remove_platform_name_if_unowned(self, name: str) -> None:
        self._remove_name_if_unowned("platform", self._plugin_platform_names, name)

    def _forget_registrations(self, registrations: list[PluginRegistration]) -> None:
        if not registrations:
            return
        ids = {id(r) for r in registrations}
        with self._registration_lock:
            self._registration_order = [r for r in self._registration_order if id(r) not in ids]
            for ledger in (self._ownership_ledger, self._memory_hook_registrations):
                for plugin_key, owned in list(ledger.items()):
                    remaining = [r for r in owned if id(r) not in ids]
                    if remaining:
                        ledger[plugin_key] = remaining
                    else:
                        ledger.pop(plugin_key, None)

    # -- dual-kind hook ownership -------------------------------------------------------------
    # A plugin dir loaded by general discovery AND as the configured memory provider calls
    # ``register()`` twice against the same manager. General discovery owns the hook group; the
    # memory loader's hooks are a fallback group keyed by (name, resolved source path) that is
    # dropped once the same source loads through discovery. Groups, not callbacks, are replaced:
    # one register() may deliberately create several closures for one hook.

    def _drop_fallback_hooks(self, hook_source: Optional[tuple]) -> None:
        if hook_source is not None:
            for handle in self._memory_hook_registrations.pop(hook_source, []):
                handle.dispose()

    def _register_fallback_hook(self, context: Any, hook_source: Optional[tuple], hook_name: str,
                                callback: Callable, *, hold_stream: bool = False) -> PluginRegistration:
        """Register ``callback`` unless the same source is already live through general discovery, in
        which case return an inert handle so the provider keeps its disposable-handle contract."""
        if hook_source is None:
            return context.register_hook(hook_name, callback, hold_stream=hold_stream)
        owned = any(loaded.enabled and _loaded_hook_source(loaded) == hook_source
                    for loaded in list(self._plugins.values()))
        handle = (context._track("hook", hook_name, lambda: None) if owned
                  else context.register_hook(hook_name, callback, hold_stream=hold_stream))
        self._memory_hook_registrations.setdefault(hook_source, []).append(handle)
        return handle

    def _dispose_registrations(self, registrations: list[PluginRegistration]) -> None:
        """Dispose registrations in reverse acquisition order, best effort."""
        from hermes_cli.plugins import _PLUGINS_DEBUG
        for registration in reversed(registrations):
            try:
                registration.dispose()
            except Exception as exc:  # pragma: no cover - defensive cleanup
                logger.warning(
                    "Failed to unload plugin registration %s/%s: %s", registration.plugin_key,
                    registration.key, exc, exc_info=_PLUGINS_DEBUG,
                )

    @staticmethod
    def _resolve_plugin_key(plugin: str | PluginManifest | LoadedPlugin) -> str:
        from hermes_cli.plugins import LoadedPlugin
        if isinstance(plugin, LoadedPlugin):
            return manifest_key(plugin.manifest)
        return manifest_key(plugin) if isinstance(plugin, PluginManifest) else str(plugin)

    def unload(self, plugin: str | PluginManifest | LoadedPlugin | None = None) -> bool:
        """Unload registrations while excluding discovery/deferred loading. Unloading stops plugin work, so it still
        runs once no profile name leads to the directory (``owner_home`` refuses then), under the directory."""
        with self._discovery_lock, _plugin_home_scope(self._name_leading_here() or self.home_path):
            return self._unload_scoped(plugin)

    def finalize(self) -> None:
        """The profile is gone: unload everything, then end what an unload keeps for the next load (listeners, the
        live hosts, the event and stream workers, the plugin host process)."""
        from agent.plugin_stream_hooks import stop_dispatchers_of
        callbacks = [callback for hooks in list(self._hooks.values()) for callback in list(hooks)]
        self.unload()
        self._plugin_loaded_listeners.clear()
        self._plugins_reloaded_listeners.clear()
        self._gateway_message_injector = self._tui_message_injector = None
        self._stop_event_worker()
        stop_dispatchers_of(callbacks)
        host = getattr(self, "_plugin_host_instance", None)
        if host is not None and host.pid is not None:
            host.shutdown()

    def _unload_scoped(self, plugin: str | PluginManifest | LoadedPlugin | None = None) -> bool:
        """Unload one plugin (or all when ``plugin=None``, as force rediscovery does). Every ledger registration
        — including on_unload callbacks and supervised tasks — is disposed in reverse acquisition order with
        identity-conditional inverses. Returns ``True`` when anything was found."""
        unload_all = plugin is None
        with self._registration_lock:
            if unload_all:
                self._unload_generation += 1
                target_keys = set(self._ownership_ledger) | set(self._plugins) | set(self._inflight_loads)
            else:
                target_keys = self._unload_target_keys(self._resolve_plugin_key(plugin))
                # Bump per-plugin unload epoch atomically BEFORE releasing _registration_lock so a
                # deferred loader that already passed its pre-load check cannot enter or commit after
                # targeted unload started (even while unload is busy in _dispose_registrations).
                for key in target_keys:
                    self._plugin_unload_gen[key] = self._plugin_unload_gen.get(key, 0) + 1
            inflight_ctxs = [
                ctx for key in target_keys for ctx in list(self._inflight_loads.get(key, ()))
            ]
        # Fence any in-flight deferred load for target_keys without waiting on a potentially hung
        # registrar body: flipping _load_abandoned/_cancelled_by_unload immediately causes late
        # registrars to skip or unwind on return (#175013).
        on_abandons: list[Callable[[], None]] = []
        for inflight_ctx in inflight_ctxs:
            inflight_ctx._cancelled_by_unload = True
            inflight_ctx._load_abandoned = True
            if inflight_ctx._on_abandon is not None:
                on_abandons.append(inflight_ctx._on_abandon)
        with self._registration_lock:
            if unload_all:
                registrations = list(self._registration_order)
            else:
                registrations = [r for r in self._registration_order if r.plugin_key in target_keys]
                # Persistent registrations are absent from _registration_order (unload-all keeps them), but a
                # *targeted* unload is the disable/uninstall path: a disabled auth plugin's provider must NOT stay
                # live process-wide.
                # See #91701.
                registrations.extend(
                    r for key in target_keys for r in self._ownership_ledger.get(key, []) if r.persistent and r.active
                )
        for callback in on_abandons:
            callback()
        found = bool(target_keys or registrations)
        self._dispose_registrations(registrations)
        self._forget_registrations(registrations)
        if unload_all:
            self._reset_after_unload_all(registrations)
        else:
            unloaded_platforms: set[str] = set()
            with self._registration_lock:
                for key in target_keys:
                    loaded = self._plugins.pop(key, None)
                    self._platform_auto_rearm.pop(key, None)
                    if loaded is not None and loaded.manifest.kind == "platform":
                        name = loaded.manifest.name or ""
                        unloaded_platforms.add(
                            name[: -len("-platform")] if name.endswith("-platform")
                            else (Path(loaded.manifest.path).name if loaded.manifest.path else name)
                        )
            if unloaded_platforms:
                from gateway.platform_registry import platform_registry
                platform_registry.forget_failed_loads(self.scope_key, names=unloaded_platforms)
            self._drop_stopped_hosted_objects()
        return found

    def _drop_stopped_hosted_objects(self) -> None:
        if (host := getattr(self, "_plugin_host_instance", None)) is not None:
            host.drop_stopped()

    def _unload_target_keys(self, requested: str) -> set[str]:
        """Resolve a targeted-unload request to canonical plugin keys (exact key, else by name)."""
        if requested in self._ownership_ledger or requested in self._plugins or requested in self._inflight_loads:
            return {requested}
        return {key for key, loaded in self._plugins.items() if loaded.manifest.name == requested}

    def _reset_after_unload_all(self, registrations: list[PluginRegistration]) -> None:
        """Sweep pre-ledger global state and clear every manager-local container."""
        # Handles are authoritative for global registries; names present in the manager-local sets without a
        # ledger entry (pre-ledger or manually set state) are swept here so they do not survive a force reload
        # as zombies.
        from gateway.platform_registry import platform_registry
        for platform_name in tuple(self._plugin_platform_names):
            platform_registry.unregister(platform_name)
        platform_registry.forget_failed_loads(self.scope_key)
        # Ledger-owned tool names are excluded: their handles already restored the previous entry, and blanket
        # deregistration would remove what the ledger just restored.
        ledger_tool_names = {r.key for r in registrations if r.kind == "tool"}
        preledger_tools = tuple(n for n in list(self._plugin_tool_names) if n not in ledger_tool_names)
        if preledger_tools:
            try:
                from tools.registry import registry as tool_registry
            except Exception as exc:  # pragma: no cover - defensive
                logger.debug("unload: tools.registry unavailable: %s", exc)
            else:
                for tool_name in preledger_tools:
                    try:
                        tool_registry.deregister(tool_name)
                    except Exception as exc:
                        logger.debug("unload: tool deregister %s failed: %s", tool_name, exc)
        # Persistent registrations survive unload-all but must not be orphaned by the ledger clear: carry them
        # over so force re-discovery can evict the ones whose plugin does not come back.
        carryover_ids = {id(r) for r in self._persistent_carryover}
        self._persistent_carryover.extend(r for r in self._active_persistent() if id(r) not in carryover_ids)
        with self._registration_lock:
            for container in (
                self._ownership_ledger, self._plugins, self._hooks, self._hook_owners, self._middleware,
                self._plugin_tool_names, self._plugin_platform_names, self._cli_commands,
                self._plugin_commands, self._plugin_skills, self._automation_blueprints, self._portable_mcp_servers,
                self._portable_mcp_server_plugins, self._aux_tasks, self._system_prompt_sections, self._approval_transports,
                self._slack_action_handlers, self._predeclared_modules, self._predeclared_tools,
                self._platform_handler_factories, self._platform_auto_rearm,
            ):
                container.clear()
            self._context_engine = None
        with self._hook_timeout_lock:
            self._hook_running_callbacks.clear()
            self._hook_abandoned.clear()
            self._hook_timeout_suppressed_until.clear()
        self._hook_failures_reported.clear()
        self._discovered = self._sweep_finished = False
