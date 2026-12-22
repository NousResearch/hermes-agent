"""The `Services` behind a plugin's dashboard routes, bound to the profile a request acts for.

A route is mounted once and answers for several profiles, and may hand its services to work that outlives the
request. So `Services` here come from an `_Activation`: one plugin directory in one profile's plugin manager.
Every call enters that profile's home and secrets itself, whichever thread or request it runs on, and is refused
once that activation is gone. Nothing here loads a plugin: a package that has no Python activation (a portable
`plugin.json`) or is not loaded yet gets its own `PluginContext`, admitted by the loader's own gate.
"""

import logging
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import wraps
from inspect import iscoroutinefunction
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from .adapters import DISPOSED_ERROR
from .services import bind_services

if TYPE_CHECKING:
    from hermes_cli.plugins import LoadedPlugin, PluginManager
    from hermes_cli.plugins_manifest import PluginManifest
    from hermes_sdk import Services

logger = logging.getLogger(__name__)

# Loaded by their own category discovery, so the plugin manager records only a placeholder for them.
_CATEGORY_KINDS = frozenset({"exclusive", "model-provider"})
_LOAD_ONLY = frozenset({"subscribe", "on_unload", "spawn_task"})


class DashboardHost(Protocol):
    """What `DashboardServices` asks of the process its route runs in."""

    def services(self) -> "Services": ...

    def reconcile_platforms(self, *, wait: bool) -> None: ...


@contextmanager
def _profile_state(home: Path) -> Iterator[None]:
    """Bind *home* with its own secrets and terminal settings, replacing whatever the caller had bound."""
    from agent.runtime_scope import bind_state, scope_for_profile

    with bind_state(scope_for_profile(home), hydrate_secrets=False, defer_terminal=True):
        yield


def _with_declared_env(manifest: "PluginManifest") -> "PluginManifest":
    """A `plugin.json` has no `requires_env`: its `config_schema` secrets name the variables it may use."""
    if not manifest.portable:
        return manifest
    from hermes_cli.plugins_context import _BLOCKED_SECRET_ENV_VARS
    from hermes_cli.plugins_manifest import manifest_key
    from hermes_cli.plugins_settings.fields import _field_type, secret_env_name

    required: list[str | dict[str, Any]] = []
    optional: list[str | dict[str, Any]] = []
    for key, spec in manifest.config_schema.items():
        if _field_type(spec) != "secret":
            continue
        env = secret_env_name(manifest_key(manifest), key, spec)
        if env.upper() not in _BLOCKED_SECRET_ENV_VARS:
            (required if spec.get("required") is True else optional).append(env)
    return replace(manifest, requires_env=required, optional_env=optional)


def _manifest_at(root: Path) -> "PluginManifest | None":
    from hermes_cli.plugins import get_bundled_plugins_dir
    from hermes_cli.plugins_manifest import parse_manifest_file, portable_plugin_manifest
    from pm.plugin_declarations import native_manifest_file

    bundled = get_bundled_plugins_dir().resolve()
    source = "bundled" if root.is_relative_to(bundled) else "user"
    prefix = root.parent.name if source == "bundled" and root.parent != bundled else ""
    try:
        native = native_manifest_file(root)
        if native is not None:
            return parse_manifest_file(native, root, source, prefix)
        return portable_plugin_manifest(root, source, prefix) if (root / "plugin.json").is_file() else None
    except (OSError, RuntimeError, ValueError):
        logger.warning("Cannot read the plugin manifest in %s", root, exc_info=True)
        return None


def _admitted(manager: "PluginManager", manifest: "PluginManifest") -> bool:
    """Whether the bound profile's config lets *manifest* load, by the loader's own gate."""
    from hermes_cli.plugin_identity import keyed_identity, plugin_listed
    from hermes_cli.plugins_discovery import _get_disabled_plugins, _get_enabled_plugins, gate_manifest
    from hermes_cli.plugins_loader import hermes_fit_error
    from hermes_cli.plugins_manifest import manifest_key

    disabled, enabled, keys = _get_disabled_plugins(), _get_enabled_plugins(), frozenset(manager._plugins.copy())
    if hermes_fit_error(manifest):
        return False
    if manifest.kind in _CATEGORY_KINDS:
        names = keyed_identity(manifest_key(manifest), manifest.name, keys)
        return not plugin_listed(names, disabled) and (
            manifest.source == "bundled" or plugin_listed(names, enabled))
    return gate_manifest(manifest, disabled, enabled, keys).action != "placeholder"


def _loaded_at(manager: "PluginManager", root: Path) -> "LoadedPlugin | None":
    return next((p for p in manager._plugins.copy().values()
                 if p.manifest.path and p.manifest.source != "entrypoint"
                 and Path(p.manifest.path).resolve() == root), None)


def _follows(loaded: "LoadedPlugin") -> bool:
    """Whether *loaded* is a real load, one whose end is the end of the plugin's services."""
    return not loaded.deferred and loaded.manifest.kind not in _CATEGORY_KINDS


@dataclass(eq=False)
class _Activation:
    """One plugin directory, active in one profile until the next forced reload or until the profile's lists
    stop admitting it. *loaded* is None while the manager holds no load of it to follow."""

    manager: "PluginManager"
    root: Path
    manifest: "PluginManifest"
    loaded: "LoadedPlugin | None"
    generation: int

    @classmethod
    def resolve(cls, manager: "PluginManager", root: Path, plugin_id: str) -> "_Activation":
        """Raises `RuntimeError` unless the plugin at *root* is active in *manager*'s profile."""
        root = root.resolve()
        generation = manager._unload_generation  # before the lookup: a reload meanwhile ends this activation
        with _profile_state(manager.owner_home):
            loaded = _loaded_at(manager, root)
            manifest = loaded.manifest if loaded is not None else _manifest_at(root)
            if manifest is not None:
                followed = loaded if loaded is not None and _follows(loaded) else None
                activation = cls(manager, root, manifest, followed, generation)
                if activation._active():
                    return activation
        raise RuntimeError(f"Plugin {plugin_id!r} is not active in this profile")

    def same_as(self, other: "_Activation") -> bool:
        self._adopt_first_load()
        return (self.generation == other.generation and self.loaded is other.loaded
                and self.manifest == other.manifest)

    def _adopt_first_load(self) -> "LoadedPlugin | None":
        """Follow the load the first discovery made of a plugin bound before it. Returns what the manager holds."""
        if self.loaded is not None:
            return self.loaded
        now = _loaded_at(self.manager, self.root)
        if now is not None and _follows(now):
            self.loaded = now
        return now

    def _active(self) -> bool:
        """Call inside the profile's state. The lists count for a loaded plugin too: disabling it writes them
        and leaves the load in place until the next reload."""
        now = self._adopt_first_load()
        if self.generation != self.manager._unload_generation:
            return False
        if self.loaded is not None:
            if not self.loaded.enabled or not any(p is self.loaded for p in self.manager._plugins.copy().values()):
                return False
        elif now is not None and not now.enabled and now.manifest.kind not in _CATEGORY_KINDS:
            return False
        return _admitted(self.manager, self.manifest)

    @contextmanager
    def entered(self) -> Iterator[None]:
        with _profile_state(self.manager.owner_home):
            if not self._active():
                raise RuntimeError(DISPOSED_ERROR)
            yield

    def context(self) -> "_ScopedContext":
        from hermes_cli.plugins_context import PluginContext

        return _ScopedContext(PluginContext(_with_declared_env(self.manifest), self.manager), self.entered)

    def reconcile_platforms(self, *, wait: bool) -> None:
        """Have the gateway serving this profile apply this plugin's platform changes; no gateway, no-op."""
        from hermes_cli.gateway import _current_profile_name
        from hermes_cli.gateway_platform_live import reconcile_running_plugin_platforms
        from hermes_cli.plugins_manifest import manifest_key

        def ask() -> None:
            with self.entered():
                profile, home = _current_profile_name() or "default", self.manager.owner_home
                answer = reconcile_running_plugin_platforms(profile, home, manifest_key(self.manifest))
            if answer is None:
                logger.debug("No gateway answered a platform reconcile for %s", self.manifest.name)
            elif answer.get("error"):
                logger.warning("Platform reconcile for plugin %s: %s", self.manifest.name, answer["error"])

        if wait:
            ask()
        else:
            from agent.memory_provider import spawn_context_thread

            spawn_context_thread(ask, name="plugin-platform-reconcile").start()


_State = Callable[[], Any]


def _scoped_call(call: Callable[..., Any], state: _State) -> Callable[..., Any]:
    if iscoroutinefunction(call):
        @wraps(call)
        async def awaited(*args: object, **kwargs: object) -> object:
            with state():
                return await call(*args, **kwargs)

        return awaited

    @wraps(call)
    def run(*args: object, **kwargs: object) -> object:
        with state():
            return call(*args, **kwargs)

    return run


class _ScopedFacade:
    """A context facade whose every read and call runs inside *state*."""

    def __init__(self, target: object, state: _State) -> None:
        self._target, self._state = target, state

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        with self._state():
            value = getattr(self._target, name)
        return _scoped_call(value, self._state) if callable(value) else value


class _ScopedContext(_ScopedFacade):
    """A `PluginContext` for `bind_services`. A request is not a load, so it registers nothing."""

    def __getattr__(self, name: str) -> Any:
        from hermes_cli.plugin_isolation import HOST_REMOTE_FACADES

        if name.startswith("register_") or name in _LOAD_ONLY:
            raise AttributeError(name)
        if name in HOST_REMOTE_FACADES:
            with self._state():
                return _ScopedFacade(getattr(self._target, name), self._state)
        return super().__getattr__(name)


class LocalDashboard:
    """`DashboardHost` for a router running in the Hermes process."""

    def __init__(self, plugin_id: str, dashboard_dir: Path) -> None:
        self._plugin_id, self._root = plugin_id, Path(dashboard_dir).parent

    def _activation(self) -> _Activation:
        from agent.secret_scope import current_secret_scope
        from hermes_cli.plugins import get_plugin_manager

        # The mount binds both the home and the secrets. Without them the home would read as the launch profile's.
        if current_secret_scope() is None:
            raise RuntimeError("Read dashboard services inside a request, then pass them to background work")
        return _Activation.resolve(get_plugin_manager(), self._root, self._plugin_id)

    def services(self) -> "Services":
        return bind_services(self._activation().context())  # ty: ignore[invalid-argument-type] -- the same surface, by proxy

    def reconcile_platforms(self, *, wait: bool) -> None:
        self._activation().reconcile_platforms(wait=wait)


class HostedDashboards:
    """The Hermes side of `services` for routers running in one profile's plugin host.

    A secondary profile's routes always run there, also when its plugins load in-process, and a portable package
    is never loaded there at all. So the host does not look for its own load of the plugin: it asks here, and
    calls the returned context by a key of its own.
    """

    PREFIX = "dashboard:"

    def __init__(self, manager: "PluginManager", contexts: dict[str, Any], loads: dict[str, int]) -> None:
        self._manager, self._contexts, self._loads = manager, contexts, loads
        self._lock = threading.Lock()
        self._ids = count(1)
        self._served: set[tuple[str, str]] = set()
        self._bound: dict[Path, tuple[str, _Activation]] = {}

    def serve(self, plugin: str, dashboard_dir: str) -> None:
        """Record a router Hermes sent the host, the only kind it may ask services for."""
        self._served.add((plugin, dashboard_dir))

    def handle(self, params: dict[str, Any]) -> dict[str, Any] | None:
        plugin, directory = str(params.get("plugin")), str(params.get("dashboard_dir"))
        if (plugin, directory) not in self._served:
            raise PermissionError(f"Plugin {plugin!r} serves no dashboard from that directory")
        activation = _Activation.resolve(self._manager, Path(directory).parent, plugin)
        if params.get("op") == "reconcile_platforms":
            return activation.reconcile_platforms(wait=params.get("wait") is True)
        return self._bind(activation)

    def _bind(self, activation: _Activation) -> dict[str, Any]:
        from hermes_cli.plugins import PluginContext

        with self._lock:
            key, bound = self._bound.get(activation.root, ("", None))
            if bound is None or not bound.same_as(activation):
                self._contexts.pop(key, None)  # its holders are refused from now on, as after any reload
                self._loads.pop(key, None)
                load = next(self._ids)
                key = f"{self.PREFIX}{load}:{activation.manifest.name}"
                self._loads[key], self._contexts[key] = load, activation.context()
                self._bound[activation.root] = key, activation
            ctx, load = self._contexts[key], self._loads[key]
        return {
            "plugin_key": key, "load": load, "plugin_id": ctx.plugin_id, "profile_name": ctx.profile_name,
            "manifest": {"name": activation.manifest.name, "path": str(activation.root)},
            "ctx_methods": sorted(n for n in dir(PluginContext) if not n.startswith(("_", "register_"))),
        }
